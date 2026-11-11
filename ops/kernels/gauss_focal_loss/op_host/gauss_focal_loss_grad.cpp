/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/
#include <vector>
#include <cstdint>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "gauss_focal_loss_tiling.h"

namespace optiling {
constexpr int32_t GRAD_INPUT_PRED_INDEX     = 0;
constexpr int32_t GRAD_INPUT_TARGET_INDEX   = 1;
constexpr int32_t GRAD_INPUT_GRAD_OUT_INDEX = 2;
constexpr int32_t GRAD_OUTPUT_INDEX          = 0;

constexpr int32_t ATTR_ALPHA_INDEX = 0;
constexpr int32_t ATTR_GAMMA_INDEX = 1;
constexpr int32_t ATTR_POSW_INDEX  = 2;
constexpr int32_t ATTR_NEGW_INDEX  = 3;
constexpr int32_t ATTR_EPS_INDEX   = 4;

constexpr uint32_t BLOCK_TILE_NUM = 2048;
constexpr uint32_t ALIGN_ELEMENTS  = 8;
constexpr int32_t  MAX_CORE_NUM    = 32;

static ge::graphStatus gauss_focal_loss_grad_tiling_func(gert::TilingContext* context) {
    GaussFocalLossTilingData tiling;
    auto pred_shape_storage = context->GetInputShape(optiling::GRAD_INPUT_PRED_INDEX);
    auto tgt_shape_storage  = context->GetInputShape(optiling::GRAD_INPUT_TARGET_INDEX);

    if (pred_shape_storage == nullptr || tgt_shape_storage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& pred_shape = pred_shape_storage->GetStorageShape();
    int64_t total = 1;
    for (size_t i = 0; i < pred_shape.GetDimNum(); ++i) {
        total *= pred_shape.GetDim(i);
    }
    if (total <= 0) {
        return ge::GRAPH_FAILED;
    }

    float alpha   = 2.0f;
    float gamma   = 4.0f;
    float pos_w   = 1.0f;
    float neg_w   = 1.0f;
    float eps_val = 1e-7f;
    auto attrsPtr = context->GetAttrs();
    if (attrsPtr != nullptr) {
        alpha   = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_ALPHA_INDEX));
        gamma   = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_GAMMA_INDEX));
        pos_w   = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_POSW_INDEX));
        neg_w   = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_NEGW_INDEX));
        eps_val = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_EPS_INDEX));
    }

    uint32_t core_num = 1;
    auto platform_info = context->GetPlatformInfo();
    if (platform_info != nullptr) {
        platform_ascendc::PlatformAscendC ascendc_platform(platform_info);
        core_num = ascendc_platform.GetCoreNum();
    }

    uint32_t total_elements = static_cast<uint32_t>(total);
    uint32_t total_align_blocks = (total_elements + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS;
    uint32_t used_cores = std::min(core_num, total_align_blocks);
    used_cores = used_cores > 0 ? used_cores : 1;
    uint32_t blocks_per_core = total_align_blocks / used_cores;
    uint32_t core_max_elements = blocks_per_core * ALIGN_ELEMENTS;
    uint32_t last_core_elements = total_elements - core_max_elements * (used_cores - 1);

    tiling.set_total_elem_num(total_elements);
    tiling.set_used_core_num(used_cores);
    uint32_t tile_num = std::min(BLOCK_TILE_NUM, core_max_elements);
    tile_num = std::min(tile_num, last_core_elements);
    tiling.set_tile_num(tile_num);
    tiling.set_last_tile_num(last_core_elements);
    tiling.set_blockLength(core_max_elements);

    tiling.set_alpha(alpha);
    tiling.set_gamma(gamma);
    tiling.set_pos_weight(pos_w);
    tiling.set_neg_weight(neg_w);
    tiling.set_eps(eps_val);

    context->SetBlockDim(used_cores);
    auto raw_tiling = context->GetRawTilingData();
    if (raw_tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t tiling_size = tiling.GetDataSize();
    raw_tiling->SetDataSize(tiling_size);
    tiling.SaveToBuffer(raw_tiling->GetData(), tiling_size);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus gauss_focal_loss_grad_tiling(gert::TilingContext* context) {
    return gauss_focal_loss_grad_tiling_func(context);
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape4GaussFocalLossGrad(gert::InferShapeContext* context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape* pred_shape = context->GetInputShape(0);
    gert::Shape* out_shape = context->GetOutputShape(optiling::GRAD_OUTPUT_INDEX);
    if (pred_shape == nullptr || out_shape == nullptr) return ge::GRAPH_FAILED;
    *out_shape = *pred_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype4GaussFocalLossGrad(gert::InferDataTypeContext* context) {
    const auto dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GaussFocalLossGrad : public OpDef {
public:
    explicit GaussFocalLossGrad(const char* name) : OpDef(name) {
        this->Input("pred")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gaussian_target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("alpha").AttrType(OPTIONAL).Float(2.0);
        this->Attr("gamma").AttrType(OPTIONAL).Float(4.0);
        this->Attr("pos_weight").AttrType(OPTIONAL).Float(1.0);
        this->Attr("neg_weight").AttrType(OPTIONAL).Float(1.0);
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-7f);

        this->SetInferShape(ge::InferShape4GaussFocalLossGrad);
        this->SetInferDataType(ge::InferDtype4GaussFocalLossGrad);

        this->AICore().SetTiling(optiling::gauss_focal_loss_grad_tiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(GaussFocalLossGrad);
}  // namespace ops
