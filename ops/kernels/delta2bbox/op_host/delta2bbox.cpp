/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Delta2BBox：融合的 bbox 解码算子（对应 mmdet delta_xywh_bbox_coder.delta2bbox）。
 *   rois   : [N, 4]      (x1, y1, x2, y2)
 *   deltas : [N, C*4]    C = num_classes
 *   output : [N, C*4]    解码后的 (x1, y1, x2, y2)，支持 C 个类别通道。
 * 一个 AI Core 核内完成：denorm -> clamp -> exp -> 坐标变换 -> clip，中间张量不落 HBM。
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

constexpr uint32_t TILE_ROWS = 1024; // 单次 UB 切片的行数

static ge::graphStatus TilingForDelta2BBox(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto roisShape = context->GetInputShape(0);
    auto deltasShape = context->GetInputShape(1);
    CHECK_NULLPTR(roisShape);
    CHECK_NULLPTR(deltasShape);
    const gert::Shape& rShape = roisShape->GetStorageShape();   // [N, 4] 行主序（kernel 直读，免上游 transpose）
    const gert::Shape& dShape = deltasShape->GetStorageShape(); // [N,c*4] 行主序 / [c*4,N] 通道主序
    if (rShape.GetDimNum() != 2 || dShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (rShape.GetDim(1) != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = rShape.GetDim(0);
    if (n <= 0) {
        return ge::GRAPH_FAILED;
    }
    // deltas 判型（与 csrc 分支互斥完备，方阵 [n==cols] 双解释一律由 csrc 归一 transpose）：
    //   行主序 [N,S] ⇔ dim0==N && dim1!=N && dim1∈{4,8,16,32}；
    //     c 限定 {1,2,4,8}——OD-120 GatherMask 每调用 keep 须 8 倍数（dot_prod_v3_grad
    //     二分实证），S=64 列组 keep=4 违规不入白名单（c=1 是上轮已验证的 S=4 特例）。
    //   其余按通道主序 [C*4,N] 校验（含方阵 dim0==dim1==N 时 dim1==N 命中此支）。
    //   通道主序误判为行主序需 dim0==N 且 dim1!=N，但通道主序 dim1==N 恒成立 -> 互斥。
    const int64_t d0 = dShape.GetDim(0);
    const int64_t d1 = dShape.GetDim(1);
    int64_t c = 0;
    bool rowMajor = false;
    if (d0 == n && d1 != n &&
        (d1 == 4 || d1 == 8 || d1 == 16 || d1 == 32)) {
        rowMajor = true;
        c = d1 / 4;
    } else {
        if (d1 != n || d0 % 4 != 0) {
            return ge::GRAPH_FAILED;
        }
        c = d0 / 4;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    // [coredump fix] 每个 attr 必须按 OpDef 声明类型独立 GetAttrPointer<T>(i) 读取：
    // 属性存储不保证连续布局，用单一 float* 跨属性索引偏移会越界 + 类型双关。
    // OPTIONAL attr 未物化时指针可空，钳回 OpDef 默认值（对齐 batched_nms 防御先例）。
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
    // [coredump fix] AscendC API 框架要求系统 workspace（框架内部 API 元数据使用），
    // 缺失会导致 device 侧非法访问。仓库内全部算子（batched_nms 先例）均必设。
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    // [coredump fix] 旧式 usedCores=min(n,coreNum) + lastRows=n-(u-1)*b 在
    // (u-1)*ceil(n/u) >= n 时（如 n=500、coreNum=40 -> b=13、39*13=507>500）uint32 下溢
    // 成巨数，且非尾核 rowStart+rows 越过 n 造成 GM 越界读写 -> device coredump。
    // 改为先定每核行数再导出实际核数：usedCores=ceil(n/b) 保证 (u-1)*b < n 恒成立。
    // [精度 fix] blockRows 对齐到 8 元素（32B）：MTE3 Local->GM 的 DataCopyPad 在
    // blockLen 非 32B 对齐时按 32B 事务粒度向上取整写出，UB 尾部残留会覆盖相邻核
    // 已写入的有效数据（grouping_grad.cpp:139 "pad 尾字节"实测同坑）。对齐后所有
    // store 事务天然精确，跨核零覆盖。
    const uint32_t nU = static_cast<uint32_t>(n);
    const uint32_t blockRows = ((nU + coreNum - 1) / coreNum + 7) / 8 * 8; // 每核行数（8 对齐，>=8）
    const uint32_t usedCores = (nU + blockRows - 1) / blockRows;           // 实际启用核数
    const uint32_t lastRows = nU - (usedCores - 1) * blockRows;            // 尾核行数（>=1）

    // [精度 fix] 输出行 stride（align8(n)）不进 tiling：n_pad 可由 n 唯一推导，
    // 塞进 tiling 会造成 host/kernel 结构布局强耦合——任一侧未同步重编即整体
    // 错位（c_ 读到 n_pad -> 越界读 -> 全 nan），kernel 侧本地计算零耦合。
    // [行主序 UB 预算] tile 级交织块 S*len float 受 deltaIntlv（16KB=4096 float）
    // 约束：tileRows 缩水到 TILE_ROWS/c（c=8 -> 128 行 -> 32*128=4096 float 恰满；
    // c=1 维持 1024 与上轮一致）。通道主序不缩水（逐通道载入，与 tileRows 线性无关）。
    Delta2BBoxTilingData tiling;
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_deltas_row_major(static_cast<uint32_t>(rowMajor));
    tiling.set_used_core_num(usedCores);
    tiling.set_block_rows(blockRows);
    tiling.set_last_rows(lastRows);
    tiling.set_tile_rows(rowMajor ? (TILE_ROWS / static_cast<uint32_t>(c)) : TILE_ROWS);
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
    // delta2bbox 中间张量全在 UB，无用户 workspace 依赖，仅保留系统最小段。
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);

    ADD_TILING_DATA(context, tiling);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeForDelta2BBox(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    gert::Shape* outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    const int64_t n = context->GetInputShape(0)->GetDim(0); // rois [N,4] 行主序
    // deltas 判型与 tiling 同规则：行主序 [N,S]（S∈{4,8,16,32} 且 S!=N）→ cols=S；
    // 否则通道主序 [cols,N] → cols=dim0（含方阵归一 transpose 场景）
    const gert::Shape* dShape = context->GetInputShape(1);
    CHECK_NULLPTR(dShape);
    const int64_t d0 = dShape->GetDim(0);
    const int64_t d1 = dShape->GetDim(1);
    const int64_t cols = (d0 == n && d1 != n &&
                          (d1 == 4 || d1 == 8 || d1 == 16 || d1 == 32))
                             ? d1 : d0;
    // [精度 fix] 输出列对齐到 8（32B）：kernel store 按 MTE3 对齐事务写整块，
    // 尾核多写的 [n, nPad) 预留列由桥接层 slice 丢弃（grouping cPrime_ 同款手法）。
    const int64_t nPad = (n + 7) / 8 * 8;
    outShape->SetDimNum(2);
    outShape->SetDim(0, cols);
    outShape->SetDim(1, nPad);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDelta2BBox(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AdDrivingDelta2bbox : public OpDef {
public:
    explicit AdDrivingDelta2bbox(const char* name) : OpDef(name)
    {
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
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // [T7 先例 batched_nms] OPTIONAL 属性与默认等值时不物化，GetAttrPointer 可返回
        // 空/野指针；全部 REQUIRED 强制物化（桥接层每次调用都显式传全部属性）。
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

        this->SetInferShape(ge::InferShapeForDelta2BBox)
            .SetInferDataType(ge::InferDataTypeForDelta2BBox);
        this->AICore().SetTiling(optiling::TilingForDelta2BBox);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(AdDrivingDelta2bbox);
} // namespace ops
