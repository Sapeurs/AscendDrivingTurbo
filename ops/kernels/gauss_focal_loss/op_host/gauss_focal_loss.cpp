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
constexpr int32_t INPUT_PRED_INDEX   = 0;
constexpr int32_t INPUT_TARGET_INDEX = 1;
constexpr int32_t OUTPUT_INDEX       = 0;

constexpr int32_t ATTR_ALPHA_INDEX   = 0;
constexpr int32_t ATTR_GAMMA_INDEX   = 1;
constexpr int32_t ATTR_POSW_INDEX    = 2;
constexpr int32_t ATTR_NEGW_INDEX    = 3;
constexpr int32_t ATTR_EPS_INDEX     = 4;

// 限制单次进 UB 的切片大小，float 为 4 字节，2048 个元素仅需 8KB 空间，确保 UB 不会溢出
constexpr uint32_t BLOCK_TILE_NUM  = 2048; 
// 昇腾 32 字节对齐要求（float 为 4 字节，单次最少分配需满足 8 个元素对齐）
constexpr uint32_t ALIGN_ELEMENTS  = 8; 
constexpr int32_t MAX_CORE_NUM     = 32;

static ge::graphStatus gauss_focal_loss_tiling_func(gert::TilingContext* context) {
    GaussFocalLossTilingData tiling;
    auto pred_shape_storage = context->GetInputShape(optiling::INPUT_PRED_INDEX);
    auto tgt_shape_storage  = context->GetInputShape(optiling::INPUT_TARGET_INDEX);
    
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

    float alpha     = 2.0f;
    float gamma     = 4.0f;
    float pos_w     = 1.0f;
    float neg_w     = 1.0f;
    float eps_val   = 1e-7f;
    auto attrsPtr   = context->GetAttrs();
    if (attrsPtr != nullptr) {
        alpha = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_ALPHA_INDEX));
        gamma = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_GAMMA_INDEX));
        pos_w = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_POSW_INDEX));
        neg_w = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_NEGW_INDEX));
        eps_val = *(attrsPtr->GetAttrPointer<float>(optiling::ATTR_EPS_INDEX));
    }

    uint32_t core_num = 1;
    auto platform_info = context->GetPlatformInfo();
    if (platform_info != nullptr) {
        platform_ascendc::PlatformAscendC ascendc_platform(platform_info);
        core_num = ascendc_platform.GetCoreNum();
    }

    uint32_t total_elements = static_cast<uint32_t>(total);

    // 1. 将总元素按 8 元素（32字节）对齐，计算总块数
    uint32_t total_align_blocks = (total_elements + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS;

    // 2. 动态调节使用核数，避免空跑核
    uint32_t used_cores = std::min(core_num, total_align_blocks);
    used_cores = used_cores > 0 ? used_cores : 1;

    // 3. 计算前 (used_cores - 1) 个核均分的 32 字节对齐块数
    uint32_t blocks_per_core = total_align_blocks / used_cores;
    
    // 4. 每个常规核心（非最后一个核）分到的元素量 (必为 8 的倍数)
    uint32_t core_max_elements = blocks_per_core * ALIGN_ELEMENTS;

    // 5. 最后一个核心承担剩下的所有实际元素量
    uint32_t last_core_elements = total_elements - core_max_elements * (used_cores - 1);

    // 给 Tiling 结构体赋值
    tiling.set_total_elem_num(total_elements);
    tiling.set_used_core_num(used_cores);
    uint32_t tile_num = std::min(BLOCK_TILE_NUM, core_max_elements);
    tile_num = std::min(tile_num, last_core_elements);
    tiling.set_tile_num(tile_num);
    tiling.set_last_tile_num(last_core_elements);
    
    // ⬇️ 新增：设置核函数中报错缺失的 blockLength ⬇️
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

ge::graphStatus gauss_focal_loss_tiling(gert::TilingContext* context) {    
    return gauss_focal_loss_tiling_func(context);
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape4GaussFocalLoss(gert::InferShapeContext* context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape* pred_shape = context->GetInputShape(0);
    const gert::Shape* tgt_shape  = context->GetInputShape(1);
    gert::Shape* out_shape = context->GetOutputShape(optiling::OUTPUT_INDEX);
    if (pred_shape == nullptr || tgt_shape == nullptr || out_shape == nullptr) return ge::GRAPH_FAILED;
    if (pred_shape->GetDimNum() != tgt_shape->GetDimNum()) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < pred_shape->GetDimNum(); ++i) {
        if (pred_shape->GetDim(i) != tgt_shape->GetDim(i)) return ge::GRAPH_FAILED;
    }
    *out_shape = *pred_shape; 
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype4GaussFocalLoss(gert::InferDataTypeContext* context) {
    const auto dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GaussFocalLoss : public OpDef {
public:
    explicit GaussFocalLoss(const char* name) : OpDef(name) {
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

        this->SetInferShape(ge::InferShape4GaussFocalLoss);
        this->SetInferDataType(ge::InferDtype4GaussFocalLoss);

        this->AICore().SetTiling(optiling::gauss_focal_loss_tiling);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(GaussFocalLoss);
}  // namespace ops