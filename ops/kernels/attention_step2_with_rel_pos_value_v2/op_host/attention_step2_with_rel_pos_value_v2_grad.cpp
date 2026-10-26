/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_with_rel_pos_value_v2_grad bwd 算子注册（语义：
 * grad_attn[m,h]  = Σ_i grad_out[q,h,i]·(tsum_i + v[index1[m],h,i])   （⛔ 无 attn 因子）
 * grad_v[index1[m],h,i]    += attn[m,h]·grad_out[q,h,i]               （index1 可重复 → 原子散射）
 * grad_table[r_j,h,i,j]    += attn[m,h]·grad_out[q,h,i]（j=0/1/2 ↔ r1/r2/r3 三路散射））。
 * 成对先例：attention_step2_grad.cpp（同家族 bwd 形态）+ bev_pool_v3_grad.cpp；注册面同 fwd
 * （aicoreConfig support_aclnn）。D4：hdim∈{16,32} host 硬校验（LOGE + GRAPH_FAILED 双保险道）。
 * opt2（性能迭代 2，profiling/opt1 数据驱动）：D1 grad 常驻反交错表（镜像 fwd opt1-C2'，
 *   host 决策 tblResident 字段新增；bwd scalar 0.64-0.78 残余 + 逐 m 表 MTE2 双主靶，tsum 稠密
 *   V Add (t0+t1)+t2 序 = 标量提取位等价 → grad_attn 位确定档保持）+ D2 aexp 流式面（chunk 级
 *   attn 展开矩阵 UB 预算）+ D4 等行合并（kernel 侧，host 零分支）。
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "attention_step2_with_rel_pos_value_v2_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t INPUT_GRAD_OUTPUT = 0;    // (N, h, hdim) float32 上游梯度
constexpr size_t INPUT_ATTN = 1;           // (M, h) float32
constexpr size_t INPUT_V = 2;              // (N, h, hdim) float32
constexpr size_t INPUT_INDEX0_OFFSETS = 3; // (N+1,) int32
constexpr size_t INPUT_INDEX1 = 4;         // (M,) int32
constexpr size_t INPUT_TABLE = 5;          // (L, h, hdim, 3) float32
constexpr size_t INPUT_REL_IDX = 6;        // (M, 3) int32
constexpr size_t OUTPUT_GRAD_ATTN = 0;     // (M, h) float32（WRS 归约直写，D3-2 位确定）
constexpr size_t OUTPUT_GRAD_V = 1;        // (N, h, hdim) float32（DMA 随路原子散射，D3-3）
constexpr size_t OUTPUT_GRAD_TABLE = 2;    // (L, h, hdim, 3) float32（三路原子散射，D3-4）
constexpr size_t ATTR_N_MAX_IDX = 0;
constexpr int64_t HDIM_16 = 16;
constexpr int64_t HDIM_32 = 32;
constexpr uint64_t UB_RESERVE = 16 * 1024;
constexpr uint64_t VEC_ALIGN = 8;
constexpr uint64_t GATTN_SLACK_FLOATS = 8; // WRS fp32 结果 8-float 窗口越界末槽吸收
constexpr uint64_t TBL_SHARE_MIN_LC = 384; // opt3-E1：共享构建门控 L·C 下界（镜像 fwd）
constexpr uint64_t SYNC_SLOT_BYTES = 32;   // opt3-E1：每核 barrier 槽 32B 扇区（fps bank 布局同款）
constexpr uint64_t TAG_WRAP_GUARD = 0x7FFF0000ULL; // opt3-E1：int32 tag 安全余量界（fps host 同款）
} // namespace

namespace optiling {
// opt3-E1：跨调用严格递增 tag 序（镜像 fwd host g_tagSeq；grad 独立计数器，fps host 同款）——
// workspace 脏页只可能携带旧 tag（< 本轮 syncTag）→ arrive/poll 轮询无假通过。
static uint64_t g_tagSeq = 0;

static ge::graphStatus TilingForAttentionStep2WithRelPosValueV2Grad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep2WithRelPosValueV2GradTilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto attnShape = context->GetRequiredInputShape(INPUT_ATTN);
    auto vShape = context->GetRequiredInputShape(INPUT_V);
    auto offsShape = context->GetRequiredInputShape(INPUT_INDEX0_OFFSETS);
    auto tableShape = context->GetRequiredInputShape(INPUT_TABLE);
    if (attnShape == nullptr || vShape == nullptr || offsShape == nullptr || tableShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nMaxPtr = attrsPtr->GetInt(ATTR_N_MAX_IDX);
    CHECK_NULLPTR(nMaxPtr);
    int64_t nMax = *nMaxPtr;
    if (nMax < 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: invalid attr n_max=%ld.", (long)nMax);
        return ge::GRAPH_FAILED;
    }

    int64_t m = attnShape->GetOriginShape().GetDim(0);
    int64_t h = attnShape->GetOriginShape().GetDim(1);
    int64_t n = vShape->GetOriginShape().GetDim(0);
    int64_t hdim = vShape->GetOriginShape().GetDim(2);
    int64_t tableL = tableShape->GetOriginShape().GetDim(0);
    if (m < 0 || h <= 0 || n <= 0 || tableL < 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: invalid shapes m=%ld h=%ld n=%ld l=%ld.", (long)m,
            (long)h, (long)n, (long)tableL);
        return ge::GRAPH_FAILED;
    }
    // D4 冗余校验道（主报错 = 桥接 TORCH_CHECK）
    if (hdim != HDIM_16 && hdim != HDIM_32) {
        AD_DRIVING_LOGE(
            "AttentionStep2WithRelPosValueV2Grad tiling: hdim(%ld) must be 16 or 32 (d != 16 and d != 32).", (long)hdim);
        return ge::GRAPH_FAILED;
    }
    if (attnShape->GetOriginShape().GetDimNum() != 2 || vShape->GetOriginShape().GetDimNum() != 3 ||
        tableShape->GetOriginShape().GetDimNum() != 4) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: attn/v/table must be 2D/3D/4D.");
        return ge::GRAPH_FAILED;
    }
    if (vShape->GetOriginShape().GetDim(1) != h || tableShape->GetOriginShape().GetDim(1) != h ||
        tableShape->GetOriginShape().GetDim(2) != hdim || tableShape->GetOriginShape().GetDim(3) != 3) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: attn/v/table h or hdim mismatch (attn h=%ld, v "
                        "dim1=%ld, table dims=%ldx%ldx%ld).",
            (long)h, (long)vShape->GetOriginShape().GetDim(1), (long)tableShape->GetOriginShape().GetDim(1),
            (long)tableShape->GetOriginShape().GetDim(2), (long)tableShape->GetOriginShape().GetDim(3));
        return ge::GRAPH_FAILED;
    }
    if (offsShape->GetOriginShape().GetDim(0) != n + 1) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: index0_offsets dim0(%ld) must equal N+1 (%ld).",
            (long)offsShape->GetOriginShape().GetDim(0), (long)(n + 1));
        return ge::GRAPH_FAILED;
    }

    // ── 核分配（D2 + 全核均匀化，opt1-C1；公式与 fwd 同式独立计算，D1 便于未来非对称调优）──
    // 基线 AlignUp8(avgTaskNum) 抬升在小 N 场景压塌核数（B6 N=32 → 4/32 核、B7 N=64 → 8/32 核，
    // 基线 Block Num 实测）；opt1 改全核均摊（与 fwd op_host opt1-C1 同式，注释详见彼处）。
    // ⚠ grad 确定性守卫（opt1-C1g）：n ≤ 8 时强制单核——bwd grad_v/grad_table 为跨核原子散射
    // （完成序硬件任意），基线在 n≤8 恰为单核 → 散射严格 m 升序 → 与 golden（CPU index_add_
    // m 升序序参照）bitwise 相等（基线 case07/08 实测 max_abs=0.0）；多核化打破该巧合
    // 确定性，重排噪声实测超绝对容差档（case08 K=1024 档 1.59e-3 > 5e-4）。n≤8 时任务数 ≤8，
    // 多核收益天然有界（≤8 核），单核零性能损失且保序；n≥9 基线本就 ≥2 核（非确定序域），
    // 全核化不引入新正确性类别。fwd 侧无原子（D3-1）不受此约束（fwd op_host 全核无条件）。
    uint64_t usedCoreNum =
        (n <= 8) ? 1 : std::min(static_cast<uint64_t>(coreNum), static_cast<uint64_t>(n));
    uint64_t avgTaskNum = DivCeil(static_cast<uint64_t>(n), usedCoreNum);
    usedCoreNum = DivCeil(static_cast<uint64_t>(n), avgTaskNum);
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: usedCoreNum is 0 (n=%ld).", (long)n);
        return ge::GRAPH_FAILED;
    }
    uint64_t tailTaskNum = static_cast<uint64_t>(n) - (usedCoreNum - 1) * avgTaskNum;

    // ── mChunk 推导（bwd 独立预算；opt1-C3 面积账更新；opt2-D1/D2 面积账再更新）──
    // 公共固定面（bwd，float 元素计）：offs (avgTaskNum+1)*4B + vQue 双缓冲 2 槽 × C = 2C
    //   + goRow/prod/tsum_c/tsum_v 4C（tsum_pd 复用 tsum_v 槽）+ wUb 3C*3 = 9C + ej0/1/2 = 9C
    //   → 24C floats + gAttn slack 32B；
    // opt2-D1 resident 模式：tblQue 双缓冲 18C 让位 → 整表 L*3C + 逐行提取暂存 3C（镜像 fwd opt1-C2'）；
    // fallback 模式：tblQue 双缓冲 18C → 42C（opt1 基线同式）。
    // host 决策门槛：L≥1 且 M > 2L（反交错代价 L×(1 MTE2+6C S) < 收益 M×(4C S+3 MTE2) 的保守化）
    //   且整表+暂存适配 UB 余量；两路径值域 bitwise 一致（(t0+t1)+t2 稠密 V Add 序 = 标量提取
    //   逐位一致 → grad_attn WRS 归约树不变，位确定档保持），模式为纯性能开关。
    // （bwd 无 fwd 的 acc3/accV output 累加路径，故预算不含）
    uint64_t cTotal = static_cast<uint64_t>(h) * static_cast<uint64_t>(hdim);
    uint64_t offsBytes = (avgTaskNum + 1) * sizeof(int32_t);
    uint64_t fixedBytes = offsBytes + (2 + 4 + 3 * 3 + 3 * 3) * cTotal * sizeof(float) +
                          GATTN_SLACK_FLOATS * sizeof(float);
    uint64_t residentBytes = (tableL * 3 + 3) * cTotal * sizeof(float); // 整表 L*3C + 暂存 3C
    uint64_t tblResident = 0;
    if (tableL >= 1 && static_cast<uint64_t>(m) > 2 * tableL &&
        ubSize > UB_RESERVE + fixedBytes + residentBytes) {
        tblResident = 1; // resident：无 tblQue（fallback 才需要 18C），整表常驻
    } else {
        fixedBytes += (2 * 3 * 3) * cTotal * sizeof(float); // fallback：tblQue 双缓冲 18C → 42C（opt1 基线同式）
    }
    // 每任务流式面（bwd）：attnChunk mChunk*h*4B + idx1Chunk mChunk*4B + relChunk mChunk*12B
    //                     + gAttnChunk mChunk*h*4B（攒批直写槽）
    //                     + aexpChunk mChunk*C*4B（opt2-D2：chunk 级 attn 展开矩阵，BroadCast 源/乘法因子面）
    uint64_t perMBytes = 2 * static_cast<uint64_t>(h) * sizeof(float) + 2 * sizeof(int32_t) + 3 * sizeof(int32_t) +
                         cTotal * sizeof(float);
    if (ubSize <= UB_RESERVE + fixedBytes) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2Grad tiling: fixed face %lu bytes does not fit UB %lu "
                        "(reserve %lu).",
            fixedBytes, ubSize, UB_RESERVE);
        return ge::GRAPH_FAILED;
    }
    uint64_t mChunkBudget = (ubSize - UB_RESERVE - fixedBytes) / perMBytes;
    mChunkBudget = mChunkBudget / VEC_ALIGN * VEC_ALIGN;
    if (mChunkBudget == 0) {
        mChunkBudget = VEC_ALIGN;
    }
    uint64_t nCap = AlignUp(static_cast<uint64_t>(nMax), VEC_ALIGN);
    if (nCap == 0) {
        nCap = mChunkBudget; // M=0（全空段）n_max=0：kernel 不消费 mChunk，保持字段非零防御类错值
    }
    uint64_t mChunk = std::min(nCap, mChunkBudget);

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0); // 单路径 kernel（D1）

    // ── opt3-E1：workspace 共享反交错表门控（镜像 fwd 同名决策）──
    // 门控追加约束：usedCoreNum≥2 同时天然排除 C1g 守卫域（n≤8 强制单核 → 散射 m 升序 bitwise
    // 域不受本字段影响——构建路径只产出 tDeint 常驻表，与散射序正交）。L·C≥384 同 fwd
    // （B7 L·C=32 不走，B1-B6 416-2048 全走）。
    uint64_t tblBytes = tableL * 3 * cTotal * sizeof(float); // opt3-E1：反交错整表面 = L*3C*4B
    uint64_t tblShare = 0;
    uint64_t syncTag = 0;
    uint64_t syncOffset = 0;
    if (tblResident == 1 && usedCoreNum >= 2 && tableL * cTotal >= TBL_SHARE_MIN_LC) {
        tblShare = 1;
        syncOffset = tblBytes;
        syncTag = (g_tagSeq++) + 1; // +1：0 = 未到达歧义值（脏零页防御，fps 同款）
        if (syncTag >= TAG_WRAP_GUARD) {
            g_tagSeq = 0; // int32 安全余量兜底（fps host 同款）
            syncTag = 1;
        }
    }

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(static_cast<uint64_t>(n));
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_mTotal(static_cast<uint64_t>(m));
    tiling.set_hHead(static_cast<uint64_t>(h));
    tiling.set_hDim(static_cast<uint64_t>(hdim));
    tiling.set_cTotal(cTotal);
    tiling.set_tableL(static_cast<uint64_t>(tableL));
    tiling.set_mChunk(mChunk);
    tiling.set_tblResident(tblResident);
    tiling.set_tblShare(tblShare);
    tiling.set_syncTag(syncTag);
    tiling.set_syncOffset(syncOffset);
    AD_DRIVING_LOGI("AttentionStep2WithRelPosValueV2Grad tiling: usedCoreNum=%lu, n=%lu, m=%lu, avgTaskNum=%lu, "
                    "tailTaskNum=%lu, hdim=%ld, h=%ld, c=%lu, tableL=%ld, mChunk=%lu, tblResident=%lu, "
                    "tblShare=%lu, syncTag=%lu, syncOffset=%lu.",
        usedCoreNum, (unsigned long)n, (unsigned long)m, avgTaskNum, tailTaskNum, (long)hdim, (long)h,
        (unsigned long)cTotal, (long)tableL, mChunk, (unsigned long)tblResident, (unsigned long)tblShare,
        (unsigned long)syncTag, (unsigned long)syncOffset);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    // opt3-E1：用户区追加 = 反交错表区 L*3C*4B + sync 槽区 usedCoreNum*32B（仅 tblShare 时；镜像 fwd）
    currentWorkspace[0] = sysWorkspaceSize;
    if (tblShare == 1) {
        currentWorkspace[0] += tblBytes + usedCoreNum * SYNC_SLOT_BYTES;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAttentionStep2WithRelPosValueV2Grad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attnShape = context->GetRequiredInputShape(INPUT_ATTN);
    auto vShape = context->GetRequiredInputShape(INPUT_V);
    auto tableShape = context->GetRequiredInputShape(INPUT_TABLE);
    CHECK_NULLPTR(attnShape);
    CHECK_NULLPTR(vShape);
    CHECK_NULLPTR(tableShape);
    // InferShapeContext 返回 gert::Shape*（raw shape），GetDim 直取
    if (attnShape->GetDimNum() != 2 || vShape->GetDimNum() != 3 || tableShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    if (vShape->GetDim(2) != HDIM_16 && vShape->GetDim(2) != HDIM_32) { // D4
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradAttnShape = context->GetOutputShape(OUTPUT_GRAD_ATTN);
    gert::Shape *gradVShape = context->GetOutputShape(OUTPUT_GRAD_V);
    gert::Shape *gradTableShape = context->GetOutputShape(OUTPUT_GRAD_TABLE);
    CHECK_NULLPTR(gradAttnShape);
    CHECK_NULLPTR(gradVShape);
    CHECK_NULLPTR(gradTableShape);
    *gradAttnShape = {attnShape->GetDim(0), attnShape->GetDim(1)};     // (M, h)
    *gradVShape = {vShape->GetDim(0), vShape->GetDim(1), vShape->GetDim(2)}; // (N, h, hdim)
    *gradTableShape = {tableShape->GetDim(0), tableShape->GetDim(1), tableShape->GetDim(2),
        tableShape->GetDim(3)};                                        // (L, h, hdim, 3)
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep2WithRelPosValueV2Grad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_GRAD_ATTN, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_GRAD_V, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_GRAD_TABLE, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep2WithRelPosValueV2Grad : public OpDef {
  public:
    explicit AttentionStep2WithRelPosValueV2Grad(const char *name) : OpDef(name) {
        this->Input("grad_output") // (N, h, hdim) float32 上游梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("attn") // (M, h) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v") // (N, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0_offsets") // (N+1,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table") // (L, h, hdim, 3) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rel_idx") // (M, 3) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_max").AttrType(REQUIRED).Int();

        this->Output("grad_attn") // (M, h) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_v") // (N, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_table") // (L, h, hdim, 3) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "attention_step2_with_rel_pos_value_v2_grad"); // kernel 文件名锚定

        this->AICore().SetTiling(optiling::TilingForAttentionStep2WithRelPosValueV2Grad);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep2WithRelPosValueV2Grad)
    .InferShape(InferShapeForAttentionStep2WithRelPosValueV2Grad)
    .InferDataType(InferDataTypeForAttentionStep2WithRelPosValueV2Grad);

OP_ADD(AttentionStep2WithRelPosValueV2Grad);
} // namespace ops
