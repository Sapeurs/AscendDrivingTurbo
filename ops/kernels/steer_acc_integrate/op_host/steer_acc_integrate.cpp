/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingSteerAccIntegrate 算子 Host 侧实现：
 *   将「(steer, acc) 序列 -> 自行车运动学 12 段积分 -> waypoints」折叠为单核算子，
 *   消除原 sa_predict_npu 每次调用 ~400-480 次 aten 派发。
 *
 * 输入：steer_acc [B, seg, 2] FLOAT、gt_ts [B, N] FLOAT、init_state [B, 4] FLOAT、
 *       gt_loc(可选) [B, N, 2] FLOAT
 * 输出：pred_traj [B, N, 2] FLOAT、v_batch [B, N] FLOAT、ts_mask [B, N] FLOAT
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <register/op_def.h>

#include "steer_acc_integrate_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t OPT_GT_LOC_INDEX = 3;
constexpr uint32_t STEER_ACC_CHANNELS = 2;
constexpr uint32_t INIT_STATE_LEN = 4;
constexpr uint32_t PRED_TRAJ_LAST_DIM = 2;
constexpr uint32_t MIN_ELEMS_PER_CORE = 4;
constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FLOAT_BYTES = 4;
constexpr uint32_t MIN_BUFFER_BYTES = 32;
constexpr uint32_t STATE_PLANES = 7; // sx, sy, sh, sv, rau, safe_inv_acc, a_accl
// 与 kernel 侧 LANE / WORK_LANES 保持一致：N 维按一个 vector repeat（64 fp32）分块
constexpr uint32_t KERNEL_LANE = 64;
constexpr uint32_t KERNEL_WORK_LANES = 34;
} // namespace

namespace optiling {
static ge::graphStatus TilingForSteerAccIntegrate(gert::TilingContext *context) {
    CHECK_NULLPTR(context);

    auto steerAccTensor = context->GetInputTensor(0);
    auto tsTensor = context->GetInputTensor(1);
    auto initStateTensor = context->GetInputTensor(2);
    if (steerAccTensor == nullptr || tsTensor == nullptr || initStateTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (steerAccTensor->GetDataType() != ge::DT_FLOAT || tsTensor->GetDataType() != ge::DT_FLOAT ||
        initStateTensor->GetDataType() != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }

    auto saShape = steerAccTensor->GetStorageShape();
    auto tsShape = tsTensor->GetStorageShape();
    auto initShape = initStateTensor->GetStorageShape();
    if (saShape.GetDimNum() != 3 || tsShape.GetDimNum() != 2 || initShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    uint32_t batch = static_cast<uint32_t>(tsShape.GetDim(0));
    uint32_t seqLen = static_cast<uint32_t>(tsShape.GetDim(1));
    uint32_t seg = static_cast<uint32_t>(saShape.GetDim(1));
    if (static_cast<uint32_t>(saShape.GetDim(0)) != batch ||
        static_cast<uint32_t>(saShape.GetDim(2)) != STEER_ACC_CHANNELS ||
        static_cast<uint32_t>(initShape.GetDim(0)) != batch ||
        static_cast<uint32_t>(initShape.GetDim(1)) != INIT_STATE_LEN) {
        return ge::GRAPH_FAILED;
    }

    // seg==0 时无段可积分；若仍有 N>0 的输出点，kernel 会提前返回并留下未初始化输出，故直接拒绝。
    if (seg == 0u) {
        return ge::GRAPH_FAILED;
    }
    // DataCopyPad 的 blockLen 为 uint16（字节），pred 搬出长度为 2*cnt*4=8*cnt，故 seqLen 上限 65535/8=8191。
    constexpr uint32_t MAX_SEQ_LEN = 65535u / (PRED_TRAJ_LAST_DIM * FLOAT_BYTES);
    if (seqLen > MAX_SEQ_LEN) {
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *gtLocTensor = context->GetOptionalInputTensor(OPT_GT_LOC_INDEX);
    bool hasGtLoc = (gtLocTensor != nullptr);
    if (hasGtLoc) {
        auto gtLocShape = gtLocTensor->GetStorageShape();
        if (gtLocShape.GetDimNum() != 3 || static_cast<uint32_t>(gtLocShape.GetDim(0)) != batch ||
            static_cast<uint32_t>(gtLocShape.GetDim(1)) != seqLen ||
            static_cast<uint32_t>(gtLocShape.GetDim(2)) != PRED_TRAJ_LAST_DIM) {
            return ge::GRAPH_FAILED;
        }
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0 && batch > 0 && seqLen > 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalElems = batch * seqLen;
    uint32_t usedCoreNum = 1;
    uint32_t elemsPerCore = 0;
    uint32_t tailCore = 0;
    if (totalElems > 0) {
        // P0（核数收敛 + 状态表去重）：按 batch 粒度分配核，每个 batch 恰好由一个核处理。
        // 旧实现按 MIN_ELEMS_PER_CORE 均分 totalElems，导致 batch=4、seqLen=60 时起 60 核
        // 处理 240 个时间点（4 点/核），同一 batch 被 15 个核重复 ComputeStateTable；
        // 改为每核整 batch 后降为 60核→4核，状态表重复 15x→1x。
        // kernel 的 partition 是元素序 + seqLen 映射 firstBatch/lastBatch，无需改动；
        // 这里保证 elemsPerCore 是 seqLen 整数倍且 tailCore=0，即每个核内各 cover 整 batch。
        usedCoreNum = std::min(coreNum, batch);
        if (usedCoreNum == 0) {
            usedCoreNum = 1;
        }
        if (batch % usedCoreNum == 0) {
            // batch 能被核数整除（车辆轨迹 batch 通常 << 核数，恒命中）：整 batch 对齐
            elemsPerCore = (batch / usedCoreNum) * seqLen;
            tailCore = 0;
        } else {
            // 退化分支（batch > 核数且不能整除）：回退到旧元素均分，保证全覆盖正确，
            // 代价是保留少量跨核状态表重复（该分支仅为防御，主场景不触发）。
            usedCoreNum = std::min(coreNum, totalElems / MIN_ELEMS_PER_CORE);
            if (usedCoreNum == 0) {
                usedCoreNum = 1;
            }
            usedCoreNum = std::min(usedCoreNum, totalElems);
            elemsPerCore = totalElems / usedCoreNum;
            tailCore = totalElems % usedCoreNum;
        }
    }

    // UB 预算（与 kernel Init 的 InitBuffer 列表逐项对应）：
    //   状态表 [STATE_PLANES][segPad] + ts + work + predCat + predOut + interIdx + off + int (+gt_loc 两张)
    uint32_t segPad = (seg + 7u) & ~7u;
    uint32_t laneBytes = KERNEL_LANE * FLOAT_BYTES;
    uint32_t stateBytes = AlignUp(STATE_PLANES * segPad * FLOAT_BYTES, UB_BLOCK_BYTES);
    uint32_t ubNeed = stateBytes + laneBytes * (1u + KERNEL_WORK_LANES + 2u + 2u + 2u + 1u + 1u);
    if (hasGtLoc) {
        ubNeed += laneBytes * 4u;
    }
    if (ubNeed < MIN_BUFFER_BYTES) {
        ubNeed = MIN_BUFFER_BYTES;
    }
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize != 0 && static_cast<uint64_t>(ubNeed) > ubSize) {
        return ge::GRAPH_FAILED;
    }

    SteerAccIntegrateTilingData tiling;
    tiling.set_batch(batch);
    tiling.set_seqLen(seqLen);
    tiling.set_seg(seg);
    tiling.set_totalElems(totalElems);
    tiling.set_elemsPerCore(elemsPerCore);
    tiling.set_tailCore(tailCore);
    tiling.set_hasGtLoc(hasGtLoc ? 1u : 0u);
    ADD_TILING_DATA(context, tiling);

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForSteerAccIntegrate(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto tsShape = context->GetInputShape(1);
    if (tsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tsShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t batch = tsShape->GetDim(0);
    int64_t seqLen = tsShape->GetDim(1);

    auto predShape = context->GetOutputShape(0);
    auto vShape = context->GetOutputShape(1);
    auto maskShape = context->GetOutputShape(2);
    if (predShape == nullptr || vShape == nullptr || maskShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    predShape->SetDimNum(3);
    predShape->SetDim(0, batch);
    predShape->SetDim(1, seqLen);
    predShape->SetDim(2, static_cast<int64_t>(PRED_TRAJ_LAST_DIM));

    vShape->SetDimNum(2);
    vShape->SetDim(0, batch);
    vShape->SetDim(1, seqLen);

    maskShape->SetDimNum(2);
    maskShape->SetDim(0, batch);
    maskShape->SetDim(1, seqLen);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSteerAccIntegrate(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingSteerAccIntegrate : public OpDef {
  public:
    explicit AdDrivingSteerAccIntegrate(const char *name) : OpDef(name) {
        this->Input("steer_acc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("gt_ts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("init_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("gt_loc")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("pred_traj")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("v_batch")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("ts_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_steer_acc_integrate");

        this->AICore().SetTiling(optiling::TilingForSteerAccIntegrate);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingSteerAccIntegrate)
    .InferShape(InferShapeForSteerAccIntegrate)
    .InferDataType(InferDataTypeForSteerAccIntegrate);

OP_ADD(AdDrivingSteerAccIntegrate);
} // namespace ops
