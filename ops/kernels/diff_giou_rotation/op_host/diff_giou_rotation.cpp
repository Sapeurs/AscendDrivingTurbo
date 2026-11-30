/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingDiffGiouRotation host side: tiling / shape / dtype inference / op registration.
 *
 * 语义（与 mmcv.ops.diff_iou_rotated + rotate_iou_loss.py::diff_giou_rotation 等价）:
 *   pred   : (..., 7)  FP32, 布局 x, y, z, l, w, h, yaw
 *   target : (..., 7)  FP32, 布局 y, x, z, l, w, h, yaw（gt_swap_xy=1 时 2D 取列 [1,0,3,4,6]）
 *   giou   : (...)     FP32, loss = 1 - giou
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <register/op_def.h>

#include "diff_giou_rotation_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t BOX_DIM = 7;
constexpr uint32_t UB_RESERVED_BYTES = 64 * 1024;
constexpr uint32_t MIN_BUFFER_BYTES = 32;
constexpr uint32_t TILE_ALIGN_PAIRS = 8;
// DataCopy blockLen is uint16_t: 7 * 4 * tilePairs must stay below 65535.
constexpr uint32_t MAX_TILE_PAIRS = 2340;
// Per pair UB cost: pred(7*4*2) + target(7*4*2) + out(4*2) + scalar(3*2*4)
constexpr uint32_t BYTES_PER_PAIR = 144;
constexpr int64_t MODE_3D = 0;
constexpr int64_t MODE_BEV = 1;
constexpr uint32_t ATTR_MODE_INDEX = 0;
constexpr uint32_t ATTR_EPS_INDEX = 1;
constexpr uint32_t ATTR_GT_SWAP_XY_INDEX = 2;
} // namespace

namespace optiling {
static ge::graphStatus TilingForDiffGiouRotation(gert::TilingContext *context) {
    CHECK_NULLPTR(context);

    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t *modePtr = attrs->GetAttrPointer<int64_t>(ATTR_MODE_INDEX);
    const float *epsPtr = attrs->GetAttrPointer<float>(ATTR_EPS_INDEX);
    const int64_t *swapPtr = attrs->GetAttrPointer<int64_t>(ATTR_GT_SWAP_XY_INDEX);
    int64_t mode = (modePtr != nullptr) ? *modePtr : MODE_3D;
    float eps = (epsPtr != nullptr) ? *epsPtr : 1e-6f;
    int64_t swapXy = (swapPtr != nullptr) ? *swapPtr : 1;
    if (mode != MODE_3D && mode != MODE_BEV) {
        return ge::GRAPH_FAILED;
    }
    if (eps <= 0.0f) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *predShape = context->GetInputShape(0);
    const gert::StorageShape *targetShape = context->GetInputShape(1);
    CHECK_NULLPTR(predShape);
    CHECK_NULLPTR(targetShape);
    auto predDesc = context->GetInputDesc(0);
    CHECK_NULLPTR(predDesc);
    const ge::DataType dtype = predDesc->GetDataType();
    if (dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }

    const auto &predStorage = predShape->GetStorageShape();
    const auto &targetStorage = targetShape->GetStorageShape();
    const size_t predDimNum = predStorage.GetDimNum();
    if (predDimNum < 2) {
        return ge::GRAPH_FAILED;
    }
    if (predStorage.GetDim(predDimNum - 1) != BOX_DIM) {
        return ge::GRAPH_FAILED;
    }
    if (targetStorage.GetDimNum() != predDimNum || targetStorage.GetDim(targetStorage.GetDimNum() - 1) != BOX_DIM) {
        return ge::GRAPH_FAILED;
    }

    uint64_t totalPairs = 1;
    for (size_t i = 0; i + 1 < predDimNum; ++i) {
        const int64_t d = predStorage.GetDim(i);
        if (d < 0) {
            return ge::GRAPH_FAILED;
        }
        totalPairs *= static_cast<uint64_t>(d);
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t availUB = static_cast<uint32_t>(ubSize) > UB_RESERVED_BYTES ?
                           static_cast<uint32_t>(ubSize) - UB_RESERVED_BYTES :
                           MIN_BUFFER_BYTES;

    DiffGiouRotationTilingData tiling;
    uint32_t usedCoreNum = 1;
    uint32_t coreDataNum = 0;
    uint32_t coreDataNumLast = 0;
    uint32_t tilePairs = 1;
    if (totalPairs > static_cast<uint64_t>(UINT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    if (totalPairs > 0) {
        usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(coreNum), totalPairs));
        coreDataNum = static_cast<uint32_t>(totalPairs / usedCoreNum);
        coreDataNumLast = static_cast<uint32_t>(totalPairs % usedCoreNum);
        const uint32_t maxPairsThisCore = coreDataNum + (coreDataNumLast > 0 ? 1u : 0u);

        uint32_t tileCap = availUB / BYTES_PER_PAIR;
        tilePairs = std::min(std::min(tileCap, maxPairsThisCore), MAX_TILE_PAIRS);
        // 按 8 向下对齐（保证 scalar/vector buffer 的 32B 对齐，且不会因向上取整撑破 UB 预算）
        if (tilePairs > TILE_ALIGN_PAIRS) {
            tilePairs = (tilePairs / TILE_ALIGN_PAIRS) * TILE_ALIGN_PAIRS;
        }
        if (tilePairs > maxPairsThisCore) {
            tilePairs = maxPairsThisCore;
        }
        tilePairs = std::max(tilePairs, 1u);
    }

    tiling.set_totalPairs(static_cast<uint32_t>(totalPairs));
    tiling.set_coreDataNum(coreDataNum);
    tiling.set_coreDataNumLast(coreDataNumLast);
    tiling.set_tilePairs(tilePairs);
    tiling.set_mode(static_cast<uint32_t>(mode));
    tiling.set_gtSwapXy(static_cast<uint32_t>(swapXy != 0 ? 1 : 0));
    tiling.set_eps(eps);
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
static ge::graphStatus InferShapeForDiffGiouRotation(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto predShape = context->GetInputShape(0);
    CHECK_NULLPTR(predShape);
    auto giouShape = context->GetOutputShape(0);
    CHECK_NULLPTR(giouShape);

    const size_t dimNum = predShape->GetDimNum();
    if (dimNum < 2) {
        return ge::GRAPH_FAILED;
    }
    giouShape->SetDimNum(dimNum - 1);
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        giouShape->SetDim(i, predShape->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDiffGiouRotation(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingDiffGiouRotation : public OpDef {
  public:
    explicit AdDrivingDiffGiouRotation(const char *name) : OpDef(name) {
        this->Input("pred")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("giou")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // mode: 0 = '3D' (default), 1 = 'BEV'; eps: GIoU smoothing term; gt_swap_xy: target 2D column order
        this->Attr("mode").AttrType(OPTIONAL).Int(static_cast<int64_t>(MODE_3D));
        this->Attr("eps").AttrType(OPTIONAL).Float(static_cast<float>(1e-6));
        this->Attr("gt_swap_xy").AttrType(OPTIONAL).Int(static_cast<int64_t>(1));

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_diff_giou_rotation");

        this->AICore().SetTiling(optiling::TilingForDiffGiouRotation);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingDiffGiouRotation)
    .InferShape(InferShapeForDiffGiouRotation)
    .InferDataType(InferDataTypeForDiffGiouRotation);

OP_ADD(AdDrivingDiffGiouRotation);
} // namespace ops
