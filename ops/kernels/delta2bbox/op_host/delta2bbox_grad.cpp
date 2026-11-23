/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Delta2BBoxGrad：mmdet delta_xywh_bbox_coder.delta2bbox 的反向算子。
 * 对前向 y = delta2bbox(rois, deltas) 求 ∂L/∂deltas 与 ∂L/∂rois。
 *   grad_out   : deltas_row_major=1 时 [N, C*4] 行主序直通（白名单 S∈{4,8,16,32}，
 *                同前向——OD-120 GatherMask keep 8 倍数）；=0 时 [C*4, N] 通道主序
 *   rois       : [N, 4] 恒行主序（同前向契约，autograd 链路天然连续）
 *   deltas     : 同 grad_out 双布局
 *   grad_deltas: [C*4, nPad]  对齐 denorm 仿射（*stds）
 *   grad_rois  : [4,   nPad]  跨类别求和（rois.repeat(1,C) 的归约）
 * 数学为逐元素链式求导；clamp/clip 用 straight-through 掩码（与 torch autograd 一致）。
 * 判型规则与 csrc/kernel 三处一致：dim0==N && dim1!=N && dim1∈{4,8,16,32} → 行主序；
 * 方阵 [N==cols] 双解释 kernel 无法区分 → csrc 归一 transpose 走通道主序。
 * 输出侧恒通道主序（写端无交织原语），桥接层 narrow+transpose 转回行主序。
 */
#include <cmath>
#include <cstdint>
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "delta2bbox_tiling.h"

namespace optiling {
constexpr int32_t ATTR_MEANS0_INDEX   = 0;
constexpr int32_t ATTR_MEANS1_INDEX   = 1;
constexpr int32_t ATTR_MEANS2_INDEX   = 2;
constexpr int32_t ATTR_MEANS3_INDEX   = 3;
constexpr int32_t ATTR_STDS0_INDEX    = 4;
constexpr int32_t ATTR_STDS1_INDEX    = 5;
constexpr int32_t ATTR_STDS2_INDEX    = 6;
constexpr int32_t ATTR_STDS3_INDEX    = 7;
constexpr int32_t ATTR_WH_RATIO_INDEX = 8;
constexpr int32_t ATTR_MAX_H_INDEX    = 9;
constexpr int32_t ATTR_MAX_W_INDEX    = 10;
constexpr int32_t ATTR_CLIP_INDEX     = 11;
constexpr int32_t ATTR_CTR_CLAMP_INDEX = 12;
constexpr int32_t ATTR_CTR_VALUE_INDEX = 13;

// 反向单核 UB 缓存较多（17 组 4 平面 + 掩码 + 位图），tile 行数取较小值保证 UB 预算安全；
// kernel 侧 TILE_MAX 与此常量一致（512）。行主序分支下 intlv/gradIntlv 各 4*per，
// tileRows 按 c 缩水（同前向）：c=8 → 64 行/tile，len*S 恰满交织缓冲。
constexpr uint32_t TILE_ROWS_GRAD = 512;

static ge::graphStatus TilingForDelta2BBoxGrad(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto gradShape = context->GetInputShape(0);   // grad_out [N,S] 行主序 / [S,N] 通道主序
    auto roisShape = context->GetInputShape(1);    // rois     [N,4] 恒行主序
    auto deltasShape = context->GetInputShape(2);  // deltas   同 grad_out 双布局
    CHECK_NULLPTR(gradShape);
    CHECK_NULLPTR(roisShape);
    CHECK_NULLPTR(deltasShape);
    const gert::Shape& gShape = gradShape->GetStorageShape();
    const gert::Shape& rShape = roisShape->GetStorageShape();
    const gert::Shape& dShape = deltasShape->GetStorageShape();
    if (gShape.GetDimNum() != 2 || rShape.GetDimNum() != 2 || dShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    // rois 恒行主序 [n,4]（同前向契约）：n 由 rois 唯一确定
    if (rShape.GetDim(1) != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = rShape.GetDim(0);
    if (n <= 0) {
        return ge::GRAPH_FAILED;
    }
    // grad_out/deltas 判型（与 csrc 分支互斥完备；通道主序 dim1==N 恒成立 → 两支互斥）：
    //   行主序 [N,S] ⇔ dim0==N && dim1!=N && dim1∈{4,8,16,32}（白名单，OD-120 keep 8 倍数）；
    //   其余按通道主序 [S,N] 校验（含方阵 N==cols——csrc 已归一 transpose）。
    const int64_t g0 = gShape.GetDim(0);
    const int64_t g1 = gShape.GetDim(1);
    if (g0 <= 0 || g1 <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t s = g0;
    bool rowMajor = false;
    if (g0 == n && g1 != n && (g1 == 4 || g1 == 8 || g1 == 16 || g1 == 32)) {
        rowMajor = true;
        s = g1;
    } else {
        if (g1 != n || g0 % 4 != 0) {
            return ge::GRAPH_FAILED;
        }
    }
    if (dShape.GetDim(0) != g0 || dShape.GetDim(1) != g1) {
        return ge::GRAPH_FAILED;   // deltas 与 grad_out 同形
    }
    const int64_t c = s / 4;

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    // 每个 attr 按 OpDef 声明类型独立读取；OPTIONAL 未物化时钳回默认值（对齐前向/先例防御）。
    const float* meansPtr[4] = {
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS0_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS1_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS2_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS3_INDEX)};
    const float* stdsPtr[4] = {
        attrsPtr->GetAttrPointer<float>(ATTR_STDS0_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS1_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS2_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS3_INDEX)};
    const float* whRatioPtr = attrsPtr->GetAttrPointer<float>(ATTR_WH_RATIO_INDEX);
    const int64_t* maxHPtr = attrsPtr->GetAttrPointer<int64_t>(ATTR_MAX_H_INDEX);
    const int64_t* maxWPtr = attrsPtr->GetAttrPointer<int64_t>(ATTR_MAX_W_INDEX);
    const bool* clipBorderPtr = attrsPtr->GetAttrPointer<bool>(ATTR_CLIP_INDEX);
    const bool* addCtrClampPtr = attrsPtr->GetAttrPointer<bool>(ATTR_CTR_CLAMP_INDEX);
    const float* ctrClampPtr = attrsPtr->GetAttrPointer<float>(ATTR_CTR_VALUE_INDEX);
    const float means[4] = {
        (meansPtr[0] != nullptr) ? meansPtr[0][0] : 0.0f,
        (meansPtr[1] != nullptr) ? meansPtr[1][0] : 0.0f,
        (meansPtr[2] != nullptr) ? meansPtr[2][0] : 0.0f,
        (meansPtr[3] != nullptr) ? meansPtr[3][0] : 0.0f};
    const float stds[4] = {
        (stdsPtr[0] != nullptr) ? stdsPtr[0][0] : 1.0f,
        (stdsPtr[1] != nullptr) ? stdsPtr[1][0] : 1.0f,
        (stdsPtr[2] != nullptr) ? stdsPtr[2][0] : 1.0f,
        (stdsPtr[3] != nullptr) ? stdsPtr[3][0] : 1.0f};
    const float whRatio = (whRatioPtr != nullptr) ? whRatioPtr[0] : (16.0f / 1000.0f);
    const int64_t maxH = (maxHPtr != nullptr) ? maxHPtr[0] : 0;
    const int64_t maxW = (maxWPtr != nullptr) ? maxWPtr[0] : 0;
    const bool clipBorder = (clipBorderPtr != nullptr) ? clipBorderPtr[0] : false;
    const bool addCtrClamp = (addCtrClampPtr != nullptr) ? addCtrClampPtr[0] : false;
    const float ctrClamp = (ctrClampPtr != nullptr) ? ctrClampPtr[0] : 32.0f;

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    // 核切分：与前向同策略——先定每核行数（8 对齐）再导出实际核数，保证尾核不越界。
    const uint32_t nU = static_cast<uint32_t>(n);
    const uint32_t blockRows = ((nU + coreNum - 1) / coreNum + 7) / 8 * 8;
    const uint32_t usedCores = (nU + blockRows - 1) / blockRows;
    const uint32_t lastRows = nU - (usedCores - 1) * blockRows;

    Delta2BBoxTilingData tiling;
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_deltas_row_major(static_cast<uint32_t>(rowMajor)); // 1=行主序直通；0=通道主序（csrc 归一）
    tiling.set_used_core_num(usedCores);
    tiling.set_block_rows(blockRows);
    tiling.set_last_rows(lastRows);
    // 行主序下 tileRows 按 c 缩水（同前向）：tileRows*S 恰满 kernel 交织缓冲（4*TILE_MAX），
    // 消除尾窗过读越界风险；通道主序维持原 512。
    tiling.set_tile_rows(rowMajor ? (TILE_ROWS_GRAD / static_cast<uint32_t>(c)) : TILE_ROWS_GRAD);
    tiling.set_means0(means[0]);
    tiling.set_means1(means[1]);
    tiling.set_means2(means[2]);
    tiling.set_means3(means[3]);
    tiling.set_stds0(stds[0]);
    tiling.set_stds1(stds[1]);
    tiling.set_stds2(stds[2]);
    tiling.set_stds3(stds[3]);
    tiling.set_max_ratio(std::fabs(std::log(whRatio)));
    tiling.set_ctr_clamp(ctrClamp);
    tiling.set_max_h(static_cast<uint32_t>(maxH));
    tiling.set_max_w(static_cast<uint32_t>(maxW));
    tiling.set_clip_border(static_cast<uint32_t>(clipBorder));
    tiling.set_add_ctr_clamp(static_cast<uint32_t>(addCtrClamp));

    context->SetBlockDim(usedCores);
    context->SetTilingKey(0);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);

    ADD_TILING_DATA(context, tiling);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeForDelta2BBoxGrad(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    // rois [N,4] 恒行主序：n 由 rois 唯一确定（同 TilingForDelta2BBoxGrad 判型规则）
    const gert::Shape* rShape = context->GetInputShape(1);
    CHECK_NULLPTR(rShape);
    const int64_t n = rShape->GetDim(0);
    const gert::Shape* gShape = context->GetInputShape(0); // grad_out 双布局
    CHECK_NULLPTR(gShape);
    const int64_t g0 = gShape->GetDim(0);
    const int64_t g1 = gShape->GetDim(1);
    const int64_t cols = (g0 == n && g1 != n &&
                          (g1 == 4 || g1 == 8 || g1 == 16 || g1 == 32))
                             ? g1 : g0;
    // 输出按 8（32B）对齐预留列，桥接层 narrow 丢弃尾部 pad（同前向）。
    const int64_t nPad = (n + 7) / 8 * 8;
    gert::Shape* gdShape = context->GetOutputShape(0);
    CHECK_NULLPTR(gdShape);
    gdShape->SetDimNum(2);
    gdShape->SetDim(0, cols);
    gdShape->SetDim(1, nPad);
    gert::Shape* grShape = context->GetOutputShape(1);
    CHECK_NULLPTR(grShape);
    grShape->SetDimNum(2);
    grShape->SetDim(0, 4);
    grShape->SetDim(1, nPad);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDelta2BBoxGrad(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetInputDataType(0)); // grad_deltas: grad_out
    context->SetOutputDataType(1, context->GetInputDataType(1)); // grad_rois: rois
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AdDrivingDelta2bboxGrad : public OpDef {
public:
    explicit AdDrivingDelta2bboxGrad(const char* name) : OpDef(name)
    {
        this->Input("grad_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("rois")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("deltas")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("grad_deltas")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_rois")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 属性与前向完全一致（14 个 REQUIRED），保证桥接层实参序对齐。
        this->Attr("means0").AttrType(REQUIRED).Float();
        this->Attr("means1").AttrType(REQUIRED).Float();
        this->Attr("means2").AttrType(REQUIRED).Float();
        this->Attr("means3").AttrType(REQUIRED).Float();
        this->Attr("stds0").AttrType(REQUIRED).Float();
        this->Attr("stds1").AttrType(REQUIRED).Float();
        this->Attr("stds2").AttrType(REQUIRED).Float();
        this->Attr("stds3").AttrType(REQUIRED).Float();
        this->Attr("wh_ratio_clip").AttrType(REQUIRED).Float();
        this->Attr("max_h").AttrType(REQUIRED).Int();
        this->Attr("max_w").AttrType(REQUIRED).Int();
        this->Attr("clip_border").AttrType(REQUIRED).Bool();
        this->Attr("add_ctr_clamp").AttrType(REQUIRED).Bool();
        this->Attr("ctr_clamp").AttrType(REQUIRED).Float();

        this->SetInferShape(ge::InferShapeForDelta2BBoxGrad)
            .SetInferDataType(ge::InferDataTypeForDelta2BBoxGrad);
        this->AICore().SetTiling(optiling::TilingForDelta2BBoxGrad);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(AdDrivingDelta2bboxGrad);
} // namespace ops
