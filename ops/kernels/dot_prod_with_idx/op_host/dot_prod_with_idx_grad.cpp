/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "dot_prod_with_idx_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
// ATTR 索引置于匿名命名空间——InferShape（namespace ops）不引用 optiling 域常量（OD-60）
constexpr size_t ATTR_N_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr size_t ATTR_H_IDX = 2;
constexpr size_t ATTR_HDIM_IDX = 3;
constexpr size_t ATTR_L_IDX = 4;
constexpr int32_t RESERVE_UB = 10 * 1024; // 10 KB（与 bev_pool_v3 先例同值）
} // namespace

namespace optiling {
template <bool is_grad> static ge::graphStatus TilingForDotProdWithIdxGrad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    DotProdWithIdxTilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = platform.GetCoreNum();
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto getAttr = [attrsPtr](size_t idx) -> int64_t {
        auto ptr = attrsPtr->GetInt(idx);
        if (!ptr) {
            return 0;
        }
        return static_cast<int64_t>(*ptr);
    };
    auto n = getAttr(ATTR_N_IDX);
    auto m = getAttr(ATTR_M_IDX);
    auto h = getAttr(ATTR_H_IDX);
    auto hdim = getAttr(ATTR_HDIM_IDX);
    auto l = getAttr(ATTR_L_IDX);
    if (n <= 0 || m <= 0 || h <= 0 || hdim <= 0 || l <= 0) {
        return ge::GRAPH_FAILED; // OD-4：非法入参 host 拦截
    }

    // 任务空间 [T10 opt3 C4] task = m 展平 = M（v2 为 m*h：单任务处理单 m 全 h 头批量——标量管线开销
    // 按 h× 摊薄 + go 行单次载入 + grad_q/grad_table 连续块原子写快速路径）
    // ⛔ fwd（TilingForDotProdWithIdx）任务空间同为 M（v3 起 fwd/bwd 对齐，共享 TilingData 结构、各 op 独立语义）
    auto totalTaskNum = static_cast<uint64_t>(m);
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), totalTaskNum);
    if (usedCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(usedCoreNum);
    // TilingKey 回退链（design D4）：0=主路径（GatherMask tJ 提取 + grad_table 整行原子写）；2=tJ 标量提取降级；
    // 1=全标量兜底。2/1 为运行期异常降级档，host 侧无确定性异常判据 → 固定设主路径 0
    // （farthest_point_sampling.cpp:104 先例；原缺陷=未设 key 时运行期默认 tilingKey=0 而 entry _0 缺失 → 107000，T6 Fault#4）
    // TilingKey 选择（design D4 回退链落地）：hdim3=3*hdim>64 时 GatherMask 需多 rep 分块调用，
    // rep≥1 的 dst 落点（累计选取数）非 32B 对齐 → 向量核异常（507035，hdim=21/22 上板二分实测边界）
    // → 设 2（tJ 标量提取降级档，数学等价：tJ[c]=t[3c+j] 逐标量构造）；hdim3≤64 维持 0（主路径）
    // [T10 opt3] key0/key2 语义平移：key0=GatherTJ 三趟提取（hdim3≤64）；key2=tJ 单趟 S 三元组和提取
    // （hdim3>64 GatherMask 边界约束保留，提取趟数 3→1/头）；key 公式与 v2 一致
    context->SetTilingKey((3 * hdim) > 64 ? 2 : 0);
    auto avgTaskNum = totalTaskNum / usedCoreNum;
    auto tailTaskNum = totalTaskNum % usedCoreNum;
    // task=m 时任务区间即 m 区间（DivCeil(·,1)+1 与 v2 公式同构，除数 1）
    auto maxMSeg = std::min<uint64_t>(static_cast<uint64_t>(m), DivCeil(avgTaskNum + 1, static_cast<uint64_t>(1)) + 1);

    // UB 预算静态校验（design c.4）：bwd 缓冲集按 C2 融合后账目计
    auto alignH = CeilAlign(static_cast<uint64_t>(hdim), static_cast<uint64_t>(8));
    auto align3H = CeilAlign(static_cast<uint64_t>(3 * hdim), static_cast<uint64_t>(8));
    auto align64_3H = CeilAlign(static_cast<uint64_t>(3 * hdim), static_cast<uint64_t>(64));
    // T8 opt1（C1）：行块缓存 qBlk（h*alignH+8）/ tBlk 3 槽（3*(h*align64_3H+8)）；
    // T9 opt2（C2）：gTab 行缓冲（e_j/goEj/qRep 保留）；
    // [T10 opt3]：goLocal（h+8）/ dq 扩 (h*alignH+8) / gTab0/1/2 扩 (h*align3H+8)（单任务全 h 头批量构造）
    uint64_t fixedElems = 2 * (h * alignH + 8) + (alignH + 8) + 3 * (h * align64_3H + 8) + (h + 8) + 5 * (align3H + 8) +
        3 * (h * align3H + 8) + 3 * CeilAlign(align64_3H, static_cast<uint64_t>(32));
    uint64_t fixedBytes = fixedElems * sizeof(float) + 3 * 1024;
    uint64_t idxBudget = ubSize > (RESERVE_UB + fixedBytes) ? ubSize - RESERVE_UB - fixedBytes : 1024;
    auto idxChunkM = std::min(maxMSeg, std::max<uint64_t>(idxBudget / (4 * sizeof(int32_t)), 1));

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(totalTaskNum);
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_maxMSeg(maxMSeg);
    tiling.set_idxChunkM(idxChunkM);
    tiling.set_n(static_cast<uint64_t>(n));
    tiling.set_m(static_cast<uint64_t>(m));
    tiling.set_h(static_cast<uint64_t>(h));
    tiling.set_hdim(static_cast<uint64_t>(hdim));
    tiling.set_l(static_cast<uint64_t>(l));
    AD_DRIVING_LOGI("DotProdWithIdxGrad tiling: usedCoreNum=%d, totalTaskNum=%d, avgTaskNum=%d, tailTaskNum=%d, "
                    "maxMSeg=%d, idxChunkM=%d, n=%d, m=%d, h=%d, hdim=%d, l=%d",
        static_cast<int32_t>(usedCoreNum), static_cast<int32_t>(totalTaskNum), static_cast<int32_t>(avgTaskNum),
        static_cast<int32_t>(tailTaskNum), static_cast<int32_t>(maxMSeg), static_cast<int32_t>(idxChunkM),
        static_cast<int32_t>(n), static_cast<int32_t>(m), static_cast<int32_t>(h), static_cast<int32_t>(hdim),
        static_cast<int32_t>(l));

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForDotProdWithIdxGrad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto getAttr = [attrs](size_t idx) -> int64_t {
        auto ptr = attrs->GetInt(idx);
        if (!ptr) {
            return ge::GRAPH_FAILED;
        }
        return static_cast<int64_t>(*ptr);
    };
    auto n = getAttr(ATTR_N_IDX);
    auto h = getAttr(ATTR_H_IDX);
    auto hdim = getAttr(ATTR_HDIM_IDX);
    auto l = getAttr(ATTR_L_IDX);
    if (n <= 0 || h <= 0 || hdim <= 0 || l <= 0) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradQShape = context->GetOutputShape(0);
    *gradQShape = {n, h, hdim}; // grad_q (N, h, hdim)
    gert::Shape *gradTableShape = context->GetOutputShape(1);
    *gradTableShape = {l, h, hdim, 3}; // grad_table (L, h, hdim, 3)
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDotProdWithIdxGrad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(1)); // grad_q: q(FLOAT)
    context->SetOutputDataType(1, context->GetRequiredInputDataType(3)); // grad_table: table(FLOAT)
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class DotProdWithIdxGrad : public OpDef {
  public:
    explicit DotProdWithIdxGrad(const char *name) : OpDef(name) {
        this->Input("grad_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rel_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("N").AttrType(REQUIRED).Int();
        this->Attr("M").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("hdim").AttrType(REQUIRED).Int();
        this->Attr("L").AttrType(REQUIRED).Int();

        this->Output("grad_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForDotProdWithIdxGrad<true>);
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(DotProdWithIdxGrad)
    .InferShape(InferShapeForDotProdWithIdxGrad)
    .InferDataType(InferDataTypeForDotProdWithIdxGrad);

OP_ADD(DotProdWithIdxGrad);
} // namespace ops
