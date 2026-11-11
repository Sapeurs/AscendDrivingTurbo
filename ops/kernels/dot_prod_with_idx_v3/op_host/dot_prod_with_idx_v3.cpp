/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * dot_prod_with_idx_v3 op_host（fwd+bwd 两 op 单文件，v1/bev_pool_v3 宏与签名照搬）
 * fwd: aclnnDotProdWithIdxV3    7 输入 + 6 Attr(n/m/h/hdim/l/n_max) + 1 输出 output(M, h)
 * bwd: aclnnDotProdWithIdxV3Grad 8 输入 + 6 Attr + 4 输出(grad_q/grad_k/grad_table_q/grad_table_k)
 * 校验集（D4 + 边界矩阵 #11/#15）：hdim∈{16,32}（InferShape，文案同源 CUDA "hdim != 16 and hdim != 32"）、
 * offsets 长度==N+1、table_q/table_k 的 (L,h,hdim) 一致、UB 静态闸（tiling 期，W1 统一口径 C≲1050）。
 * n/m 允许 0（边界矩阵 #10 全段空路径：kernel 全核空转、输出由桥接侧 at::zeros 产出）；h/l<=0 拦截。
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include "common/op_host/common.h"

namespace {
// ATTR 索引置于匿名命名空间——InferShape（namespace ops）不引用 optiling 域常量
constexpr size_t ATTR_N_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr size_t ATTR_H_IDX = 2;
constexpr size_t ATTR_HDIM_IDX = 3;
constexpr size_t ATTR_L_IDX = 4;
constexpr size_t ATTR_NMAX_IDX = 5;
constexpr uint64_t CHUNK_B = 16;              // m 分块（Q1 裁决默认值；P6 autotune 杠杆）
constexpr uint64_t UB_BUDGET_ELEMS = 46080;   // 180KB / 4B（物理 192KB 留 12KB 系统预留，v1 RESERVE_UB 10KB 同源）
constexpr uint64_t UB_GATE_C_MAX = 550;       // opt1 B 变体（warning③ 跨 h 合并）下重推闸值：bwd outQue
                                              // 2×19C 使 bwd ≤ 46080 → C≤559，取 550 留余量（原 W1 值 1050
                                              // 由 fwd 单侧推导；fwd 侧 40C+55d+2h+2·chunkB·h+8·chunkB 在
                                              // C=550 时 ≈24KB 仍远在闸内）。bwd A/B 收益实证（profiling/opt1：
                                              // bwd 0.45-0.91×v0）支撑 UB 换收益（bench/现实 workload C≤128）。
                                              // opt2 乒乓第二槽重推后 550 仍保守（见 UbBudgetOk 注）。
} // namespace

namespace optiling {
// UB 静态核算（fwd/bwd 缓冲并集上界，W1 统一口径 + opt1 B 变体重推）：
//   fwd: rowQue 2×19C + qRow C = 40C；outQue 2×19d + patterns 3×3d + qRep/kRep 2×3d = 55d；goQue 2×chunkB·h
//        + idxQue 2×4·chunkB(i32) + outQue(fwd) 2h
//   bwd(B): rowQue 2×19C + outQue 2×(C+6·3C)=38C + qRow C + accQ C = 78C；pats+reps+tqh/tkh(乒乓双槽) 19d
//        （opt2：+2D 乒乓第二槽，15d+4D 恰为 19d）；goQue 2×chunkB·h + idxQue 8·chunkB(i32) + maskJ/offs ~24
// 最坏角核验：C=550(d=16,h=34)：fwd≈23.9KB、bwd 78·550+19·16+2·16·34+8·16+24 = 44444 ≤180KB 闸；
// C=550(d=32,h=17)：bwd 78·550+19·32+2·16·17+8·16+24 = 44204 ✓（opt2 重推，UB_GATE_C_MAX=550 维持）
static bool UbBudgetOk(uint64_t c, uint64_t hdim, uint64_t h, uint64_t chunkB) {
    uint64_t ubFwd = 40 * c + 55 * hdim + 2 * h + 2 * chunkB * h + 8 * chunkB;
    uint64_t ubBwd = 78 * c + 19 * hdim + 2 * chunkB * h + 8 * chunkB + 24;
    return ubFwd <= UB_BUDGET_ELEMS && ubBwd <= UB_BUDGET_ELEMS && c <= UB_GATE_C_MAX;
}

static ge::graphStatus TilingForDotProdWithIdxV3(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    DotProdWithIdxV3TilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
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
    auto nMax = getAttr(ATTR_NMAX_IDX);
    if (n < 0 || m < 0 || h <= 0 || l <= 0) {
        return ge::GRAPH_FAILED; // 非法入参 host 拦截（n/m=0 为退化合法路径，边界矩阵 #10）
    }
    if (hdim != 16 && hdim != 32) {
        // D4：hdim 越界拒绝（InferShape 已先行拦截，此处双保险）；文案同源 CUDA "hdim != 16 and hdim != 32"
        return ge::GRAPH_FAILED;
    }
    auto c = static_cast<uint64_t>(h) * static_cast<uint64_t>(hdim);
    // D5 UB 静态闸（W1 统一口径）：超限报错而非静默截断（边界矩阵 #15）
    if (!UbBudgetOk(c, static_cast<uint64_t>(hdim), static_cast<uint64_t>(h), CHUNK_B)) {
        return ge::GRAPH_FAILED;
    }

    // D2 裁决 A：task = q（全 h 头），avg/tail 连续分块（v1 先例模式）；N=0 → usedCore=1 全核空转
    auto totalUnitNum = static_cast<uint64_t>(n);
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), std::max(totalUnitNum, static_cast<uint64_t>(1)));
    context->SetBlockDim(usedCoreNum);
    // TilingKey = hdim 模板分发（D4 模板特化 <16>/<32>）：0→D16 / 1→D32（fwd/bwd 各 op 独立 keyspace）
    context->SetTilingKey(hdim == 16 ? 0 : 1);
    auto avgUnitNum = totalUnitNum / usedCoreNum;
    auto tailUnitNum = totalUnitNum % usedCoreNum;

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalUnitNum(totalUnitNum);
    tiling.set_avgUnitNum(avgUnitNum);
    tiling.set_tailUnitNum(tailUnitNum);
    tiling.set_chunkB(CHUNK_B);
    tiling.set_n(static_cast<uint64_t>(n));
    tiling.set_m(static_cast<uint64_t>(m));
    tiling.set_h(static_cast<uint64_t>(h));
    tiling.set_hdim(static_cast<uint64_t>(hdim));
    tiling.set_l(static_cast<uint64_t>(l));
    tiling.set_nMax(static_cast<uint64_t>(nMax));
    AD_DRIVING_LOGI("DotProdWithIdxV3 tiling: usedCoreNum=%d, totalUnitNum=%d, avgUnitNum=%d, tailUnitNum=%d, "
                    "chunkB=%d, n=%d, m=%d, h=%d, hdim=%d, l=%d, nMax=%d",
        static_cast<int32_t>(usedCoreNum), static_cast<int32_t>(totalUnitNum), static_cast<int32_t>(avgUnitNum),
        static_cast<int32_t>(tailUnitNum), static_cast<int32_t>(CHUNK_B), static_cast<int32_t>(n),
        static_cast<int32_t>(m), static_cast<int32_t>(h), static_cast<int32_t>(hdim), static_cast<int32_t>(l),
        static_cast<int32_t>(nMax));

    ADD_TILING_DATA(context, tiling);

    // 主路径 workspace=0（D3 两级规约备选未启用，启用时按
    // usedCoreNum×(2×L×C×3+N×C)×4B 申请——原子路径失效时的对冲，不在 V1）
    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForDotProdWithIdxV3Grad(gert::TilingContext *context) {
    // bwd 与 fwd 共享 TilingData 与分核公式（D2：task=q 两侧同构）；仅日志名区分
    return TilingForDotProdWithIdxV3(context);
}
} // namespace optiling

namespace ops {
// ⚠ 本文件 InferShape 函数体内不引用任何 optiling 域常量（ATTR 索引在匿名命名空间、
// UB 闸在 optiling 域内），跨 namespace 限定名查找不达风险为零
static ge::graphStatus InferShapeForDotProdWithIdxV3(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto qShape = context->GetInputShape(0);        // q (N, h, hdim)
    auto offsetsShape = context->GetInputShape(1);  // index_q_offsets (N+1,)
    auto kShape = context->GetInputShape(2);        // k (N, h, hdim)
    auto indexKShape = context->GetInputShape(3);   // index_k (M,)
    auto tableQShape = context->GetInputShape(4);   // table_q (L, h, hdim, 3)
    auto tableKShape = context->GetInputShape(5);   // table_k (L, h, hdim, 3)
    auto relIdxShape = context->GetInputShape(6);   // rel_idx (M, 3)
    CHECK_NULLPTR(qShape);
    CHECK_NULLPTR(offsetsShape);
    CHECK_NULLPTR(kShape);
    CHECK_NULLPTR(indexKShape);
    CHECK_NULLPTR(tableQShape);
    CHECK_NULLPTR(tableKShape);
    CHECK_NULLPTR(relIdxShape);
    if (qShape->GetDimNum() != 3 || kShape->GetDimNum() != 3 || indexKShape->GetDimNum() != 1 ||
        tableQShape->GetDimNum() != 4 || tableQShape->GetDim(3) != 3 || tableKShape->GetDimNum() != 4 ||
        tableKShape->GetDim(3) != 3 || relIdxShape->GetDimNum() != 2 || relIdxShape->GetDim(1) != 3) {
        return ge::GRAPH_FAILED;
    }
    auto n = qShape->GetDim(0);
    auto h = qShape->GetDim(1);
    auto hdim = qShape->GetDim(2);
    auto m = indexKShape->GetDim(0);
    auto l = tableQShape->GetDim(0);
    if (hdim != 16 && hdim != 32) {
        // D4：报错文案同源 CUDA launcher（"d != 16 and d != 32"），对 Python 侧表现为 aclnn 调用失败
        AD_DRIVING_LOGE("DotProdWithIdxV3 infer shape failed: hdim != 16 and hdim != 32 (hdim=%d).",
            static_cast<int32_t>(hdim));
        return ge::GRAPH_FAILED;
    }
    // 加固校验 #11（对 CUDA 未防御边界的加固，合法输入行为不变）：offsets 长度==N+1
    if (offsetsShape->GetDim(0) != n + 1) {
        AD_DRIVING_LOGE("DotProdWithIdxV3 infer shape failed: index_q_offsets length must be N+1.");
        return ge::GRAPH_FAILED;
    }
    // 加固校验：table_q/table_k 的 (L, h, hdim) 一致；k/rel_idx 与 q/index_k 匹配
    if (kShape->GetDim(0) != n || kShape->GetDim(1) != h || kShape->GetDim(2) != hdim ||
        tableQShape->GetDim(1) != h || tableQShape->GetDim(2) != hdim || tableKShape->GetDim(0) != l ||
        tableKShape->GetDim(1) != h || tableKShape->GetDim(2) != hdim || relIdxShape->GetDim(0) != m) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    *outShape = {m, h}; // output (M, h)（m 取 index_k.dim0，h 取 q.dim1）
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDotProdWithIdxV3(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(0)); // output: q(FLOAT)
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class DotProdWithIdxV3 : public OpDef {
  public:
    explicit DotProdWithIdxV3(const char *name) : OpDef(name) {
        // OpDef 声明序：7 输入 → 6 Attr → 1 输出
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index_q_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table_k")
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

        // Attr 顺序 = aclnn 实参序的标量段：n, m, h, hdim, l, n_max
        this->Attr("n").AttrType(REQUIRED).Int();
        this->Attr("m").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("hdim").AttrType(REQUIRED).Int();
        this->Attr("l").AttrType(REQUIRED).Int();
        this->Attr("n_max").AttrType(REQUIRED).Int();

        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForDotProdWithIdxV3);
        // D4：仅 ascend910b + ascend910_93（本机 910_93 实测目标；原子路径仅对 c220 族做过实测，
        // 310P/950 支持性留待独立实测，不盲目扩配置）
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(DotProdWithIdxV3).InferShape(InferShapeForDotProdWithIdxV3).InferDataType(InferDataTypeForDotProdWithIdxV3);

OP_ADD(DotProdWithIdxV3);
} // namespace ops

namespace ops {
static ge::graphStatus InferShapeForDotProdWithIdxV3Grad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto gradOutShape = context->GetInputShape(0);  // grad_out (M, h)
    auto qShape = context->GetInputShape(1);        // q (N, h, hdim)
    auto offsetsShape = context->GetInputShape(2);  // index_q_offsets (N+1,)
    auto kShape = context->GetInputShape(3);        // k (N, h, hdim)
    auto indexKShape = context->GetInputShape(4);   // index_k (M,)
    auto tableQShape = context->GetInputShape(5);   // table_q (L, h, hdim, 3)
    auto tableKShape = context->GetInputShape(6);   // table_k (L, h, hdim, 3)
    auto relIdxShape = context->GetInputShape(7);   // rel_idx (M, 3)
    CHECK_NULLPTR(gradOutShape);
    CHECK_NULLPTR(qShape);
    CHECK_NULLPTR(offsetsShape);
    CHECK_NULLPTR(kShape);
    CHECK_NULLPTR(indexKShape);
    CHECK_NULLPTR(tableQShape);
    CHECK_NULLPTR(tableKShape);
    CHECK_NULLPTR(relIdxShape);
    if (gradOutShape->GetDimNum() != 2 || qShape->GetDimNum() != 3 || kShape->GetDimNum() != 3 ||
        indexKShape->GetDimNum() != 1 || tableQShape->GetDimNum() != 4 || tableQShape->GetDim(3) != 3 ||
        tableKShape->GetDimNum() != 4 || tableKShape->GetDim(3) != 3 || relIdxShape->GetDimNum() != 2 ||
        relIdxShape->GetDim(1) != 3) {
        return ge::GRAPH_FAILED;
    }
    auto n = qShape->GetDim(0);
    auto h = qShape->GetDim(1);
    auto hdim = qShape->GetDim(2);
    auto m = indexKShape->GetDim(0);
    auto l = tableQShape->GetDim(0);
    if (hdim != 16 && hdim != 32) {
        AD_DRIVING_LOGE("DotProdWithIdxV3Grad infer shape failed: hdim != 16 and hdim != 32 (hdim=%d).",
            static_cast<int32_t>(hdim));
        return ge::GRAPH_FAILED;
    }
    if (offsetsShape->GetDim(0) != n + 1) {
        AD_DRIVING_LOGE("DotProdWithIdxV3Grad infer shape failed: index_q_offsets length must be N+1.");
        return ge::GRAPH_FAILED;
    }
    if (gradOutShape->GetDim(0) != m || gradOutShape->GetDim(1) != h || kShape->GetDim(0) != n ||
        kShape->GetDim(1) != h || kShape->GetDim(2) != hdim || tableQShape->GetDim(1) != h ||
        tableQShape->GetDim(2) != hdim || tableKShape->GetDim(0) != l || tableKShape->GetDim(1) != h ||
        tableKShape->GetDim(2) != hdim || relIdxShape->GetDim(0) != m) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradQShape = context->GetOutputShape(0);
    CHECK_NULLPTR(gradQShape);
    *gradQShape = {n, h, hdim}; // grad_q (N, h, hdim)（取 q）
    gert::Shape *gradKShape = context->GetOutputShape(1);
    CHECK_NULLPTR(gradKShape);
    *gradKShape = {n, h, hdim}; // grad_k (N, h, hdim)
    gert::Shape *gradTableQShape = context->GetOutputShape(2);
    CHECK_NULLPTR(gradTableQShape);
    *gradTableQShape = {l, h, hdim, 3}; // grad_table_q (L, h, hdim, 3)（取 table_q）
    gert::Shape *gradTableKShape = context->GetOutputShape(3);
    CHECK_NULLPTR(gradTableKShape);
    *gradTableKShape = {l, h, hdim, 3}; // grad_table_k（取 table_k）
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDotProdWithIdxV3Grad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(1)); // grad_q: q(FLOAT)
    context->SetOutputDataType(1, context->GetRequiredInputDataType(3)); // grad_k: k(FLOAT)
    context->SetOutputDataType(2, context->GetRequiredInputDataType(5)); // grad_table_q: table_q(FLOAT)
    context->SetOutputDataType(3, context->GetRequiredInputDataType(6)); // grad_table_k: table_k(FLOAT)
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class DotProdWithIdxV3Grad : public OpDef {
  public:
    explicit DotProdWithIdxV3Grad(const char *name) : OpDef(name) {
        // OpDef 声明序：8 输入 → 6 Attr → 4 输出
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
        this->Input("index_q_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table_k")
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

        this->Attr("n").AttrType(REQUIRED).Int();
        this->Attr("m").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("hdim").AttrType(REQUIRED).Int();
        this->Attr("l").AttrType(REQUIRED).Int();
        this->Attr("n_max").AttrType(REQUIRED).Int();

        this->Output("grad_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_table_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_table_k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForDotProdWithIdxV3Grad);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(DotProdWithIdxV3Grad)
    .InferShape(InferShapeForDotProdWithIdxV3Grad)
    .InferDataType(InferDataTypeForDotProdWithIdxV3Grad);

OP_ADD(DotProdWithIdxV3Grad);
} // namespace ops
