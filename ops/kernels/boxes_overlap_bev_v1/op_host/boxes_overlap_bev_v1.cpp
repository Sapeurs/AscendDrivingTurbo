/*

Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/
#include "boxes_overlap_bev_v1_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace std;

namespace {
constexpr float AVALIABLE_UB_RATIO = 0.6;
const uint32_t POS_INPUT_BOXES_A = 0;
const uint32_t POS_INPUT_BOXES_B = 1;

const uint32_t POS_OUTPUT_RES = 0;

const uint32_t POS_ATTR_FORMAT_FLAG = 0;
const uint32_t POS_ATTR_CLOCKWISE = 1;
const uint32_t POS_ATTR_MODE_FLAG = 2;
const uint32_t POS_ATTR_ALIGNED = 3;
const uint32_t POS_ATTR_MARGIN = 4;

const uint32_t BOXES_NUM_DIM = 0;
const uint32_t BOXES_FORMAT_SIZE_DIM = 1;

const uint32_t TILE_N_910B = 64;
} // namespace

namespace optiling {
static ge::graphStatus AdBoxesOverlapBevV1TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendplatformInfo = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto aivNum = ascendplatformInfo.GetCoreNumAiv();

    context->SetBlockDim(aivNum);

    uint64_t ubSize;
    ascendplatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ubSize *= AVALIABLE_UB_RATIO;

    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    auto boxesATensorPtr = context->GetInputTensor(POS_INPUT_BOXES_A);
    auto boxesBTensorPtr = context->GetInputTensor(POS_INPUT_BOXES_B);
    auto attrs = context->GetAttrs();
    if (boxesATensorPtr == nullptr || boxesBTensorPtr == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto formatFlagPtr = attrs->GetAttrPointer<int>(POS_ATTR_FORMAT_FLAG);
    auto clockwisePtr = attrs->GetAttrPointer<bool>(POS_ATTR_CLOCKWISE);
    auto modeFlagPtr = attrs->GetAttrPointer<int>(POS_ATTR_MODE_FLAG);
    auto alignedPtr = attrs->GetAttrPointer<bool>(POS_ATTR_ALIGNED);
    auto marginPtr = attrs->GetAttrPointer<float>(POS_ATTR_MARGIN);
    if (formatFlagPtr == nullptr || clockwisePtr == nullptr || modeFlagPtr == nullptr || alignedPtr == nullptr ||
        marginPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto formatFlag = *formatFlagPtr;
    auto clockwise = *clockwisePtr;
    auto modeFlag = *modeFlagPtr;
    auto aligned = *alignedPtr;
    auto margin = *marginPtr;

    auto boxesAShape = boxesATensorPtr->GetStorageShape();
    auto boxesBShape = boxesBTensorPtr->GetStorageShape();

    uint32_t boxesANum = boxesAShape.GetDim(BOXES_NUM_DIM);
    uint32_t boxesBNum = boxesBShape.GetDim(BOXES_NUM_DIM);

    uint32_t M = boxesANum;
    uint32_t N = boxesBNum;
    uint32_t tileN = TILE_N_910B;
    uint32_t tileCountM = M;
    uint32_t tileCountN = (N + tileN - 1) / tileN;

    AdBoxesOverlapBevV1TilingData tilingData;

    tilingData.set_M(M);
    tilingData.set_N(N);
    tilingData.set_totalCoreCount(aivNum);
    tilingData.set_tileCountN(tileCountN);
    tilingData.set_tileCountM(tileCountM);
    tilingData.set_tileN(tileN);
    tilingData.set_modeFlag(modeFlag);
    tilingData.set_margin(margin);
    // [col-cache] 列框 UB 常驻模式：N×32B（每框 8-float 步进——DataCopyPad 28B
    // block 的 dst Pad 到 32B）+ 既有 ~85KB 预算 ≤ UB 可用量时启用。
    // 每核一次性分块加载全部列框（≤64 块/次），tile 内 box2Local_ 按 8-float
    // 步进重指向缓存偏移（零拷贝）。超预算回退逐 tile 搬运（无回归）。
    // 布局依据见 kernel InitBuffers 注释（PATTERN8_k 位模式 ⟹ 8-float 步进）。
    constexpr uint32_t CACHE_BYTES_PER_BOX = 8 * 4; // dst block Pad 到 32B
    constexpr uint64_t EXISTING_UB_BUDGET = 96 * 1024; // 既有缓冲（~85KB + 余量）
    const uint64_t colCacheNeed = static_cast<uint64_t>(N) * CACHE_BYTES_PER_BOX + 32;
    const bool cacheFits = (colCacheNeed + EXISTING_UB_BUDGET <= ubSize);
    tilingData.set_colCacheEn(cacheFits ? 1u : 0u);

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t systemWorkspaceSize = ascendplatformInfo.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = systemWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(AdBoxesOverlapBevV1).Tiling(AdBoxesOverlapBevV1TilingFunc);
} // namespace optiling

namespace ge {
static ge::graphStatus AdBoxesOverlapBevV1InferShape(gert::InferShapeContext* context)
{
    auto boxesAShape = context->GetInputShape(POS_INPUT_BOXES_A);
    auto boxesBShape = context->GetInputShape(POS_INPUT_BOXES_B);
    auto areaOverlapShape = context->GetOutputShape(POS_OUTPUT_RES);
    if (boxesAShape == nullptr || boxesBShape == nullptr || areaOverlapShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto boxesANum = boxesAShape->GetDim(BOXES_NUM_DIM);
    auto boxesBNum = boxesBShape->GetDim(BOXES_NUM_DIM);

    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto alignedPtr = attrs->GetAttrPointer<bool>(POS_ATTR_ALIGNED);
    if (alignedPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto aligned = *alignedPtr;

    if (aligned) {
        auto boxesMinNum = boxesANum < boxesBNum ? boxesANum : boxesBNum;
        areaOverlapShape->SetDimNum(0);
        areaOverlapShape->AppendDim(boxesMinNum);
    } else {
        areaOverlapShape->SetDimNum(0);
        areaOverlapShape->AppendDim(boxesANum);
        areaOverlapShape->AppendDim(boxesBNum);
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus AdBoxesOverlapBevV1InferDataType(gert::InferDataTypeContext* context)
{
    const ge::DataType box_dtype = context->GetInputDataType(POS_INPUT_BOXES_A);
    context->SetOutputDataType(POS_OUTPUT_RES, box_dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdBoxesOverlapBevV1)
    .InferShape(AdBoxesOverlapBevV1InferShape)
    .InferDataType(AdBoxesOverlapBevV1InferDataType);
} // namespace ge

namespace ops {
class AdBoxesOverlapBevV1 : public OpDef {
  public:
    explicit AdBoxesOverlapBevV1(const char *name) : OpDef(name) {
        this->Input("boxes_a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("boxes_b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("res")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("format_flag").AttrType(OPTIONAL).Int(1);
        this->Attr("clockwise").AttrType(OPTIONAL).Bool(true);
        this->Attr("mode_flag").AttrType(OPTIONAL).Int(0);
        this->Attr("aligned").AttrType(OPTIONAL).Bool(false);
        this->Attr("margin").AttrType(OPTIONAL).Float(1e-5);

        this->SetInferShape(ge::AdBoxesOverlapBevV1InferShape).SetInferDataType(ge::AdBoxesOverlapBevV1InferDataType);

        this->AICore().SetTiling(optiling::AdBoxesOverlapBevV1TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        OpAICoreConfig aicore_Config_950;
        aicore_Config_950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", aicore_Config_950);
#endif
    }
};

OP_ADD(AdBoxesOverlapBevV1);
} // namespace ops
