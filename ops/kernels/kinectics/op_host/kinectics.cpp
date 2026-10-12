/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * kinectics (Bicycle Kinematic Model) — Host layer.
 * OpDef + TilingFunc for the 6-step forward kinematic update.
 *
 * 7 inputs (x, y, theta, v_r, a_steer, a_accl, dt) + 4 float attributes
 * (eps, l_whl, spd_min, spd_max) -> 4 outputs (x_new, y_new, theta_new, v_new).
 * All tensors are float32, ND format.
 *
 * Dynamic core allocation: used_cores = min(core_num, total_align_blocks).
 * Host-layer precise tiling: blockLength (regular) + last_tile_num (tail).
 */
#include <algorithm>
#include <vector>
#include <cstdint>
#include "kinectics_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
using namespace ge;
using namespace std;
using namespace AscendC;

namespace optiling {

constexpr uint32_t BLOCK_TILE_NUM  = 1024;  // UB slice size (1024 * 4B = 4KB per buffer)
constexpr uint32_t ALIGN_ELEMENTS  = 8;      // 32-byte alignment for float32

static ge::graphStatus TilingFuncForKinectics(gert::TilingContext *context) {
    CHECK_NULLPTR(context);

    // --- Get total element count from input 0 (x) ---
    auto x_shape_storage = context->GetInputShape(0);
    if (x_shape_storage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x_shape = x_shape_storage->GetStorageShape();
    int64_t total = 1;
    for (size_t i = 0; i < x_shape.GetDimNum(); ++i) {
        total *= x_shape.GetDim(i);
    }
    if (total <= 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t total_elements = static_cast<uint32_t>(total);

    // --- Get platform core count ---
    auto platform = context->GetPlatformInfo();
    CHECK_NULLPTR(platform);
    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // --- Get attributes (OPTIONAL with defaults) ---
    float eps     = 1e-6f;
    float l_whl   = 2.8f;
    float spd_min = -5.0f;
    float spd_max = 30.0f;
    auto attrsPtr = context->GetAttrs();
    if (attrsPtr != nullptr) {
        eps     = *(attrsPtr->GetAttrPointer<float>(0));
        l_whl   = *(attrsPtr->GetAttrPointer<float>(1));
        spd_min = *(attrsPtr->GetAttrPointer<float>(2));
        spd_max = *(attrsPtr->GetAttrPointer<float>(3));
    }

    // --- Dynamic core allocation ---
    // Align total elements to 8 (32 bytes), compute total aligned blocks
    uint32_t total_align_blocks = (total_elements + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS;
    // Don't start more cores than aligned blocks (avoid empty cores)
    uint32_t used_cores = std::min(coreNum, total_align_blocks);
    used_cores = used_cores > 0 ? used_cores : 1;

    // --- Host-layer precise tiling ---
    // Regular cores get blockLength elements (8-aligned)
    uint32_t blocks_per_core = total_align_blocks / used_cores;
    uint32_t core_max_elements = blocks_per_core * ALIGN_ELEMENTS;
    // Tail core gets the remainder
    uint32_t last_core_elements = total_elements - core_max_elements * (used_cores - 1);
    // Tile size: min(BLOCK_TILE_NUM, core_max, last_core)
    uint32_t tile_num = std::min(BLOCK_TILE_NUM, core_max_elements);
    tile_num = std::min(tile_num, last_core_elements);
    tile_num = tile_num > 0 ? tile_num : ALIGN_ELEMENTS;

    // --- Set tiling data ---
    KinecticsTilingData tiling;
    tiling.set_total_elem_num(total_elements);
    tiling.set_tile_num(tile_num);
    tiling.set_used_core_num(used_cores);
    tiling.set_last_tile_num(last_core_elements);
    tiling.set_blockLength(core_max_elements);
    tiling.set_eps(eps);
    tiling.set_l_whl(l_whl);
    tiling.set_spd_min(spd_min);
    tiling.set_spd_max(spd_max);

    context->SetBlockDim(used_cores);

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape4Kinectics(gert::InferShapeContext *context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape *x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) return ge::GRAPH_FAILED;
    // 4 outputs all have the same shape as x
    for (size_t i = 0; i < 4; ++i) {
        gert::Shape *out_shape = context->GetOutputShape(i);
        if (out_shape == nullptr) return ge::GRAPH_FAILED;
        *out_shape = *x_shape;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype4Kinectics(gert::InferDataTypeContext *context) {
    const auto dtype = context->GetInputDataType(0);
    for (size_t i = 0; i < 4; ++i) {
        context->SetOutputDataType(i, dtype);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Kinectics : public OpDef {
  public:
    explicit Kinectics(const char *name) : OpDef(name) {
        // 7 个 Input (float32, ND)
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("theta").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("v_r").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("a_steer").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("a_accl").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("dt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        // 4 个 Attribute (OPTIONAL with defaults)
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("l_whl").AttrType(OPTIONAL).Float(2.8f);
        this->Attr("spd_min").AttrType(OPTIONAL).Float(-5.0f);
        this->Attr("spd_max").AttrType(OPTIONAL).Float(30.0f);
        // 4 个 Output (float32, ND, shape = x shape)
        this->Output("x_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("theta_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // InferShape + InferDataType for graph mode
        this->SetInferShape(ge::InferShape4Kinectics);
        this->SetInferDataType(ge::InferDtype4Kinectics);
        // 注册
        this->AICore().SetTiling(optiling::TilingFuncForKinectics);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(Kinectics);
} // namespace ops
