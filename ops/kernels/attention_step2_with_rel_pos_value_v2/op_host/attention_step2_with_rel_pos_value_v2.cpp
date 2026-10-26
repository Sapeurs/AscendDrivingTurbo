/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_with_rel_pos_value_v2 fwd 算子注册（语义：output[q,h,i] = Σ_{m∈seg(q)} attn[m,h]·
 * (T[r1,h,i,0]+T[r2,h,i,1]+T[r3,h,i,2]+v[index1[m],h,i])，段定位 = index0_offsets CSR）。
 * 宏/签名照搬同仓先例：v1 attention_step2.cpp（OpDef/Tiling/InferShape 形态 +
 * aicoreConfig support_aclnn + opFile.value + GetCoreNumAiv 动态核数）+ bev_pool_v3.cpp。
 * hdim∈{16,32} host 硬校验（LOGE + GRAPH_FAILED，桥接 TORCH_CHECK 为主报错道）。
 * opt2（性能迭代 2，profiling/opt1 数据驱动）：D2 aexp 流式面（chunk 级 attn 展开矩阵
 *   mChunk*C*4B UB 预算；kernel 侧每 chunk 1 次 BroadCast，per-m C 宽 Mul 消 attn 逐 m S 读）+
 *   D3 v 行复用缓存（kernel 侧，host 零分支）——fwd UB 预算表与 mChunk 推导同步更新。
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
constexpr size_t INPUT_ATTN = 0;           // (M, h) float32
constexpr size_t INPUT_V = 1;              // (N, h, hdim) float32
constexpr size_t INPUT_INDEX0_OFFSETS = 2; // (N+1,) int32 CSR 段表
constexpr size_t INPUT_INDEX1 = 3;         // (M,) int32，可重复
constexpr size_t INPUT_TABLE = 4;          // (L, h, hdim, 3) float32
constexpr size_t INPUT_REL_IDX = 5;        // (M, 3) int32，可重复
constexpr size_t ATTR_N_MAX_IDX = 0;       // n_max：Python int 标量（mChunk 上界，kernel 不消费）
constexpr int64_t HDIM_16 = 16;
constexpr int64_t HDIM_32 = 32;
constexpr uint64_t UB_RESERVE = 16 * 1024; // 固定面外系统余量（队列 descriptor/对齐圆整）
constexpr uint64_t VEC_ALIGN = 8;          // 8 对齐 + V 指令 count 下限
constexpr uint64_t TBL_SHARE_MIN_LC = 384; // opt3-E1：共享构建门控 L·C 下界（ctor 6C·L S 质量 > 单轮软屏障
                                           // 固定开销的保守估计界；B7 L·C=32 不走，B1-B6 416-2048 全走）
constexpr uint64_t SYNC_SLOT_BYTES = 32;   // opt3-E1：每核 barrier 槽 32B 扇区（fps bank 布局同款，tag 落槽首）
constexpr uint64_t TAG_WRAP_GUARD = 0x7FFF0000ULL; // opt3-E1：int32 tag 安全余量界（fps host 同款）
} // namespace

namespace optiling {
// opt3-E1：跨调用严格递增 tag 序（fps host g_tagSeq 同款）——workspace 脏页只可能携带旧 tag
// （< 本轮 syncTag）→ arrive/poll 轮询无假通过；静态计数器按 tiling 调用序单调，单进程内并发
// 安全（并发 launch 各得独立 workspace 缓冲，脏页仅来自更早 tiling 调用 = 更小 tag）。
static uint64_t g_tagSeq = 0;

static ge::graphStatus TilingForAttentionStep2WithRelPosValueV2(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep2WithRelPosValueV2TilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv(); // vector 核数动态获取，勿硬编码
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: get core num of AIV failed.");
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
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: invalid attr n_max=%ld.", (long)nMax);
        return ge::GRAPH_FAILED;
    }

    // shape/attr 解析与校验（类错值防御：attr 与张量形状失配提前失败）
    int64_t m = attnShape->GetOriginShape().GetDim(0);
    int64_t h = attnShape->GetOriginShape().GetDim(1);
    int64_t n = vShape->GetOriginShape().GetDim(0);
    int64_t hdim = vShape->GetOriginShape().GetDim(2);
    int64_t tableL = tableShape->GetOriginShape().GetDim(0);
    if (m < 0 || h <= 0 || n <= 0 || tableL < 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: invalid shapes m=%ld h=%ld n=%ld l=%ld.", (long)m,
            (long)h, (long)n, (long)tableL);
        return ge::GRAPH_FAILED;
    }
    // D4 冗余校验道：hdim ∈ {16, 32}（主报错 = 桥接 TORCH_CHECK "d != 16 and d != 32"；
    // 本道防御绕过桥接的直调 aclnn 路径，⛔ 禁止静默兜底成错误结果）
    if (hdim != HDIM_16 && hdim != HDIM_32) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: hdim(%ld) must be 16 or 32 (d != 16 and d != 32).",
            (long)hdim);
        return ge::GRAPH_FAILED;
    }
    if (attnShape->GetOriginShape().GetDimNum() != 2 || vShape->GetOriginShape().GetDimNum() != 3 ||
        tableShape->GetOriginShape().GetDimNum() != 4) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: attn/v/table must be 2D/3D/4D.");
        return ge::GRAPH_FAILED;
    }
    if (vShape->GetOriginShape().GetDim(1) != h || tableShape->GetOriginShape().GetDim(1) != h ||
        tableShape->GetOriginShape().GetDim(2) != hdim || tableShape->GetOriginShape().GetDim(3) != 3) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: attn/v/table h or hdim mismatch (attn h=%ld, v "
                        "dim1=%ld, table dims=%ldx%ldx%ld).",
            (long)h, (long)vShape->GetOriginShape().GetDim(1), (long)tableShape->GetOriginShape().GetDim(1),
            (long)tableShape->GetOriginShape().GetDim(2), (long)tableShape->GetOriginShape().GetDim(3));
        return ge::GRAPH_FAILED;
    }
    if (offsShape->GetOriginShape().GetDim(0) != n + 1) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: index0_offsets dim0(%ld) must equal N+1 (%ld).",
            (long)offsShape->GetOriginShape().GetDim(0), (long)(n + 1));
        return ge::GRAPH_FAILED;
    }

    // ── 核分配（全核均匀化，opt1-C1）──
    // 基线公式 avgTaskNum=AlignUp8(DivCeil(n,coreNum)) 的 AlignUp8 抬升在小 N 场景压塌核数：
    // B6 N=32 → DivCeil=1→AlignUp8=8 → 4/32 核、B7 N=64 → 8/32 核（基线 Block Num 实测 +
    // op_host L106-108 源码锚；B6:B3 同 M=4096 wall 差 6.8×）。opt1 改全核均摊（v1 C1 同族）：
    // usedCore=min(coreNum,n) → avg=DivCeil(n,usedCore) → 回导 usedCore=DivCeil(n,avg)
    // （每核 ≥1 任务、无空转核，与 kernel InitTask 公式一一对应；n≥1 时 usedCore≥1 恒成立）。
    // fwd 无 GM 原子（D3-1 段内单写者直写）→ 核数不影响 fwd 数值序，全核无条件。
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), static_cast<uint64_t>(n));
    uint64_t avgTaskNum = DivCeil(static_cast<uint64_t>(n), usedCoreNum);
    usedCoreNum = DivCeil(static_cast<uint64_t>(n), avgTaskNum);
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: usedCoreNum is 0 (n=%ld).", (long)n);
        return ge::GRAPH_FAILED;
    }
    uint64_t tailTaskNum = static_cast<uint64_t>(n) - (usedCoreNum - 1) * avgTaskNum;

    // ── mChunk 推导（UB 预算表；opt1-C2' 分模式面积账）──
    // 固定面（fwd，float 元素计，两模式公共）：offs (avgTaskNum+1)*4B
    //   + vQue 双缓冲 2C + result_c + tmp(tsum_c 复用槽) 2C = 4C floats
    // fallback 模式另有 tblQue 双缓冲 18C → 22C（基线同式）；
    // resident 模式（opt1-C2'）追加整表反交错 L*3C + 逐行提取暂存 3C（tblQue 让出）。
    // host 决策门槛：L≥1 且 M > 2L（反交错代价 L×(1 MTE2+6C S) < 收益 M×(4C S+3 MTE2) 的保守化）
    //   且整表+暂存适配 UB 余量；两路径值域 bitwise 一致，模式为纯性能开关。
    uint64_t cTotal = static_cast<uint64_t>(h) * static_cast<uint64_t>(hdim);
    uint64_t offsBytes = (avgTaskNum + 1) * sizeof(int32_t);
    uint64_t fixedBytes = offsBytes + (2 + 1 + 1) * cTotal * sizeof(float); // vQue 2C + result/tmp 2C
    uint64_t residentBytes = (tableL * 3 + 3) * cTotal * sizeof(float);     // 整表 L*3C + 暂存 3C
    uint64_t tblResident = 0;
    if (tableL >= 1 && static_cast<uint64_t>(m) > 2 * tableL &&
        ubSize > UB_RESERVE + fixedBytes + residentBytes) {
        tblResident = 1; // resident：无 tblQue（fallback 才需要 18C），整表常驻
    } else {
        fixedBytes += (2 * 3 * 3) * cTotal * sizeof(float); // fallback：tblQue 双缓冲 18C → 22C（基线同式）
    }
    // 每任务流式面（fwd）：attnChunk mChunk*h*4B + idx1Chunk mChunk*4B + relChunk mChunk*12B
    //                     + aexpChunk mChunk*C*4B（opt2-D2：chunk 级 attn 展开矩阵，BroadCast 源/乘法因子面）
    uint64_t perMBytes = static_cast<uint64_t>(h) * sizeof(float) + 2 * sizeof(int32_t) + 3 * sizeof(int32_t) +
                         cTotal * sizeof(float);
    if (ubSize <= UB_RESERVE + fixedBytes) {
        AD_DRIVING_LOGE("AttentionStep2WithRelPosValueV2 tiling: fixed face %lu bytes does not fit UB %lu "
                        "(reserve %lu).",
            fixedBytes, ubSize, UB_RESERVE);
        return ge::GRAPH_FAILED;
    }
    uint64_t mChunkBudget = (ubSize - UB_RESERVE - fixedBytes) / perMBytes;
    mChunkBudget = mChunkBudget / VEC_ALIGN * VEC_ALIGN; // AlignDown8
    if (mChunkBudget == 0) {
        mChunkBudget = VEC_ALIGN; // 大行单边流式兜底（每轮 8 边仍正确，count 面不受影响）
    }
    // mChunk = min(AlignUp8(n_max), 预算)（n_max 为 Attr 可得；段长超限时段内多轮 chunk，Q4 用例）
    uint64_t nCap = AlignUp(static_cast<uint64_t>(nMax), VEC_ALIGN);
    if (nCap == 0) {
        nCap = mChunkBudget; // M=0（全空段）n_max=0：kernel 不消费 mChunk，保持字段非零防御类错值
    }
    uint64_t mChunk = std::min(nCap, mChunkBudget);

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0); // 单路径 kernel（无 TILING_KEY_IS 分支，规避尾裸 else 陷阱）

    // ── opt3-E1：workspace 共享反交错表门控 ──
    // ctor 6C·L S-op/核 逐核冗余（profiling/opt2 PMU：fwd scalar 0.70-0.91 主导，B4 ctor ≈77us/98.6us）
    // → 行分区构建写 workspace + 单轮软屏障 + 全表 MTE2 回装，S 均摊 /usedCore。门控：
    // tblResident（仅 resident 路径受益）∧ usedCoreNum≥2（单核无均摊意义，C1g 域 n≤8 自动排除）
    // ∧ L·C≥TBL_SHARE_MIN_LC（屏障固定开销 > ctor 收益的小表域保持本地路径，B7 L·C=32 不走）。
    // 三路径 tDeint 逐位一致（构建均为同一 6C S 提取，仅执行位置不同）→ 纯性能开关零数值影响。
    uint64_t tblBytes = tableL * 3 * cTotal * sizeof(float); // opt3-E1：反交错整表面 = L*3C*4B（不含提取暂存）
    uint64_t tblShare = 0;
    uint64_t syncTag = 0;
    uint64_t syncOffset = 0;
    if (tblResident == 1 && usedCoreNum >= 2 && tableL * cTotal >= TBL_SHARE_MIN_LC) {
        tblShare = 1;
        syncOffset = tblBytes;
        syncTag = (g_tagSeq++) + 1; // +1：0 = 未到达歧义值（脏零页防御，fps 同款）
        if (syncTag >= TAG_WRAP_GUARD) {
            g_tagSeq = 0; // int32 安全余量兜底（fps host 同款；实测调用量远小于该界）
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
    AD_DRIVING_LOGI("AttentionStep2WithRelPosValueV2 tiling: usedCoreNum=%lu, n=%lu, m=%lu, avgTaskNum=%lu, "
                    "tailTaskNum=%lu, hdim=%ld, h=%ld, c=%lu, tableL=%ld, mChunk=%lu, tblResident=%lu, "
                    "tblShare=%lu, syncTag=%lu, syncOffset=%lu.",
        usedCoreNum, (unsigned long)n, (unsigned long)m, avgTaskNum, tailTaskNum, (long)hdim, (long)h,
        (unsigned long)cTotal, (long)tableL, mChunk, (unsigned long)tblResident, (unsigned long)tblShare,
        (unsigned long)syncTag, (unsigned long)syncOffset);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    // opt3-E1：用户区追加 = 反交错表区 L*3C*4B + sync 槽区 usedCoreNum*32B（仅 tblShare 时）。
    // ⛔ kernel 收到的 workspace 实参 = 用户区基址（已扣系统区，fps host L118 wrapper 实证）——
    // kernel 侧表区偏移 0、sync 区偏移 syncOffset，均从 0 起编址。
    currentWorkspace[0] = sysWorkspaceSize;
    if (tblShare == 1) {
        currentWorkspace[0] += tblBytes + usedCoreNum * SYNC_SLOT_BYTES;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAttentionStep2WithRelPosValueV2(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto vShape = context->GetRequiredInputShape(INPUT_V);
    CHECK_NULLPTR(vShape);
    // InferShapeContext 返回 gert::Shape*（raw shape，无 GetOriginShape），GetDim 直取
    if (vShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    if (vShape->GetDim(2) != HDIM_16 && vShape->GetDim(2) != HDIM_32) { // D4：out=v 透传 + hdim 校验
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    *outShape = {vShape->GetDim(0), vShape->GetDim(1), vShape->GetDim(2)}; // (N, h, hdim) = v 透传
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep2WithRelPosValueV2(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep2WithRelPosValueV2 : public OpDef {
  public:
    explicit AttentionStep2WithRelPosValueV2(const char *name) : OpDef(name) {
        this->Input("attn") // (M, h) float32 softmax 权重
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v") // (N, h, hdim) float32 value 张量
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0_offsets") // (N+1,) int32 CSR 段表（段 q = [offsets[q], offsets[q+1])）
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32 value 索引，可重复
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table") // (L, h, hdim, 3) float32 相对位置表
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rel_idx") // (M, 3) int32 三元组，可重复
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_max").AttrType(REQUIRED).Int();

        this->Output("output") // (N, h, hdim) float32 聚合输出（shape = v 透传）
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
            .ExtendCfgInfo("opFile.value", "attention_step2_with_rel_pos_value_v2"); // kernel 文件名锚定

        this->AICore().SetTiling(optiling::TilingForAttentionStep2WithRelPosValueV2);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep2WithRelPosValueV2)
    .InferShape(InferShapeForAttentionStep2WithRelPosValueV2)
    .InferDataType(InferDataTypeForAttentionStep2WithRelPosValueV2);

OP_ADD(AttentionStep2WithRelPosValueV2);
} // namespace ops
