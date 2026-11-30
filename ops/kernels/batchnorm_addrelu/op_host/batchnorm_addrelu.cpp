/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingBatchnormAddrelu（BatchNorm 训练态 + Add + ReLU）融合算子 Host 侧：
 * OpDef 注册、Tiling、Shape/Dtype 推导。
 *
 * 数学语义（C 为 dim 1，m = N*H*W）：
 *     mu[c]   = (1/m) * Σ x[n,c,h,w]
 *     var[c]  = (1/m) * Σ (x - mu)^2                      # 有偏方差，用于归一化
 *     rstd[c] = 1 / sqrt(var[c] + eps)
 *     out     = relu((x - mu) * rstd * gamma + beta + identity)
 *     running_mean' = (1 - momentum) * running_mean + momentum * mu
 *     running_var'  = (1 - momentum) * running_var  + momentum * var * m/(m-1)
 *     save_mean = mu, save_rstd = rstd
 *
 * 说明：训练态专用；running_mean / running_var 为 in-out，返回更新后的值由 Python 层写回 module buffer。
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "batchnorm_addrelu_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t FLOAT_SIZE = 4;
constexpr uint32_t OUTPUT_NUM = 5;
constexpr uint32_t MIN_DIM_NUM = 2;
constexpr uint32_t UB_RESERVED_BYTES = 40 * 1024;

// kernel 侧常驻 tile 数（以 tile 为单位的 UB 预算）：
//   阶段 B 峰值 = inX(2) + inId(2) + out(2) + scale(1) + beta(1) + mu(1) = 9
//   阶段 A 峰值 = inX(2) + refMat(1) + accSum(1) + accSq(1) + tmp(1) + reduceTmp(1) = 7
// 取 12 作为 host 侧反算 hwTile 的预算（含 TPipe/对齐余量），kernel 实际分配 11 个 tile。
constexpr uint32_t TILE_BUFFER_COUNT = 12;
constexpr uint32_t TILE_ALIGN = 8;           // 32B / sizeof(float)
constexpr uint32_t MIN_HW_TILE = 1;
constexpr uint32_t TILING_KEY_DEFAULT = 0;

// 通道分组：每核 cp 个通道再拆成 cg 个一组，2D 拷贝的 blockLen = hwTile*4B 随 cg 反算，
// 放大每通道 DMA burst；统计与应用仍只在核内进行，不需要 workspace / 跨核归约 / SyncAll。
// cg 上限 4：更大的 burst 收益饱和，反而缩小 hwTile；C<=256（maxCp<=4）时等价于不分组。
// 小 shape 由固定开销主导，不分组，避免成倍放大统计收尾的同步/标量开销。
constexpr uint32_t CG_DEFAULT = 4;
constexpr int64_t SMALL_ELEMS = 5000000;     // <5M 元素视为小 shape

constexpr uint32_t ATTR_IDX_EPS = 0;
constexpr uint32_t ATTR_IDX_MOMENTUM = 1;

constexpr uint32_t IDX_X = 0;
constexpr uint32_t IDX_GAMMA = 1;
constexpr uint32_t IDX_BETA = 2;
constexpr uint32_t IDX_RUNNING_MEAN = 3;
constexpr uint32_t IDX_RUNNING_VAR = 4;
constexpr uint32_t IDX_IDENTITY = 5;
} // namespace

namespace optiling {
static ge::graphStatus TilingForBatchnormAddrelu(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto xTensor = context->GetInputTensor(IDX_X);
    if (xTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto storageShape = xTensor->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());
    if (dimNum < static_cast<int64_t>(MIN_DIM_NUM)) {
        return ge::GRAPH_FAILED;
    }

    int64_t aDim = storageShape.GetDim(0);
    int64_t cDim = storageShape.GetDim(1);
    int64_t bDim = 1;
    for (int64_t i = MIN_DIM_NUM; i < dimNum; ++i) {
        bDim *= storageShape.GetDim(i);
    }
    int64_t totalM = aDim * bDim;

    // 契约：identity 与 x 同形
    auto identityTensor = context->GetInputTensor(IDX_IDENTITY);
    CHECK_NULLPTR(identityTensor);
    const auto &identityStorage = identityTensor->GetStorageShape();
    if (identityStorage.GetDimNum() != static_cast<size_t>(dimNum)) {
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < dimNum; ++i) {
        if (identityStorage.GetDim(i) != storageShape.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    const float *epsPtr = attrs->GetAttrPointer<float>(ATTR_IDX_EPS);
    const float *momentumPtr = attrs->GetAttrPointer<float>(ATTR_IDX_MOMENTUM);
    CHECK_NULLPTR(epsPtr);
    CHECK_NULLPTR(momentumPtr);
    float eps = *epsPtr;
    float momentum = *momentumPtr;
    if (!(eps > 0.0f)) {
        return ge::GRAPH_FAILED;
    }
    if (!(momentum >= 0.0f && momentum <= 1.0f)) {
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t availBytes = static_cast<uint32_t>(ubSize) > UB_RESERVED_BYTES ?
                              static_cast<uint32_t>(ubSize) - UB_RESERVED_BYTES :
                              UB_RESERVED_BYTES;
    uint32_t tileElems = availBytes / (TILE_BUFFER_COUNT * FLOAT_SIZE);

    // 按通道连续切分：每核 cpBase / cpBase+1 个通道，通道内不做跨核拆分
    int64_t blocks = std::max<int64_t>(1, std::min<int64_t>(static_cast<int64_t>(coreNum),
                                                           std::max<int64_t>(cDim, 1)));
    int64_t cpBase = (cDim > 0) ? cDim / blocks : 0;
    int64_t cpTail = (cDim > 0) ? cDim % blocks : 0;
    int64_t maxCp = cpBase + ((cpTail > 0) ? 1 : 0);

    // 通道分组大小 cg：大 shape 放大 burst，小 shape 不分组
    int64_t totalElems = totalM * cDim;
    int64_t cg = maxCp;
    if (totalElems >= SMALL_ELEMS) {
        cg = std::min<int64_t>(static_cast<int64_t>(CG_DEFAULT), maxCp);
    }
    cg = std::max<int64_t>(cg, 1);
    // 防御：极端 bDim 下 hwTile 可能小于 8（alignedCols 固定 8），此时 cg*8 不能超过 tile 预算
    cg = std::min<int64_t>(cg, std::max<int64_t>(1, static_cast<int64_t>(tileElems) /
                                                    static_cast<int64_t>(TILE_ALIGN)));

    // HW 方向单 tile 长度：保证 cg * hwTile 不超过单 tile 预算
    int64_t hwTile = MIN_HW_TILE;
    if (bDim > 0) {
        int64_t byBudget = static_cast<int64_t>(tileElems) / cg;
        byBudget = std::max<int64_t>(byBudget, static_cast<int64_t>(MIN_HW_TILE));
        hwTile = std::min<int64_t>(byBudget, bDim);
        if (hwTile >= static_cast<int64_t>(TILE_ALIGN)) {
            hwTile = hwTile / TILE_ALIGN * TILE_ALIGN;
        }
    }
    int64_t alignedCols = (hwTile + static_cast<int64_t>(TILE_ALIGN) - 1) /
                          static_cast<int64_t>(TILE_ALIGN) * static_cast<int64_t>(TILE_ALIGN);
    int64_t hwLoop = (bDim > 0) ? (bDim + hwTile - 1) / hwTile : 0;

    BatchnormAddreluTilingData tiling;
    tiling.set_aDim(aDim);
    tiling.set_bDim(bDim);
    tiling.set_cDim(cDim);
    tiling.set_totalM(totalM);
    tiling.set_cpBase(cpBase);
    tiling.set_cpTail(cpTail);
    tiling.set_usedCores(blocks);
    tiling.set_hwTile(hwTile);
    tiling.set_alignedCols(alignedCols);
    tiling.set_hwLoop(hwLoop);
    tiling.set_cg(cg);
    tiling.set_eps(eps);
    tiling.set_momentum(momentum);
    ADD_TILING_DATA(context, tiling);

    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(TILING_KEY_DEFAULT);

    // 本算子无跨核归约，不需要用户 workspace（只保留框架公共 workspace）
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForBatchnormAddrelu(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto xShape = context->GetInputShape(IDX_X);
    auto gammaShape = context->GetInputShape(IDX_GAMMA);
    if (xShape == nullptr || gammaShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outShape = *xShape;
    for (uint32_t i = 1; i < OUTPUT_NUM; ++i) {
        auto statShape = context->GetOutputShape(static_cast<int64_t>(i));
        if (statShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *statShape = *gammaShape;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForBatchnormAddrelu(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const auto xDtype = context->GetInputDataType(IDX_X);
    const auto paramDtype = context->GetInputDataType(IDX_GAMMA);
    context->SetOutputDataType(0, xDtype);
    for (uint32_t i = 1; i < OUTPUT_NUM; ++i) {
        context->SetOutputDataType(static_cast<int64_t>(i), paramDtype);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingBatchnormAddrelu : public OpDef {
  public:
    explicit AdDrivingBatchnormAddrelu(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("identity")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("running_mean_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("running_var_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("save_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("save_rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 与 PyTorch BatchNorm 对齐的运行时属性
        this->Attr("epsilon").AttrType(REQUIRED).Float();
        this->Attr("momentum").AttrType(REQUIRED).Float();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_batchnorm_addrelu");

        this->AICore().SetTiling(optiling::TilingForBatchnormAddrelu);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};
IMPL_OP_INFERSHAPE(AdDrivingBatchnormAddrelu)
    .InferShape(InferShapeForBatchnormAddrelu)
    .InferDataType(InferDataTypeForBatchnormAddrelu);

OP_ADD(AdDrivingBatchnormAddrelu);
} // namespace ops
