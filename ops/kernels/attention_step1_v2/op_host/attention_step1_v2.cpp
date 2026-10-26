/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step1_v2 fwd 算子注册（OpDef + Tiling 策略；语义：
 * attn[m,h] = Σ_i q[q_idx,h,i] * k[index1[m],h,i]，段 q = [offsets[q], offsets[q+1])，fwd/bwd 成对 D1 裁决 B）。
 * 宏/签名照搬同仓先例：bev_pool_v3.cpp（OpDef/Tiling/InferShape 形态）
 * + attention_step2.cpp（aicoreConfig support_aclnn + opFile.value + GetCoreNumAiv 动态核数）。
 * 硬约束落实：hdim∈{16,32} / n_max≤1024 host 校验拒绝不静默（D4）；TilingKey 0=hdim16 / 1=hdim32；
 * N_q = len(index0_offsets)-1 语义锚，q/k dim0 与 M 一致性校验（OpDef 节）。
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "attention_step1_v2_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t INPUT_Q = 0;       // (N_q, h, hdim) float32
constexpr size_t INPUT_K = 1;       // (N_k, h, hdim) float32
constexpr size_t INPUT_INDEX1 = 2;  // (M,) int32，值域 [0, N_k) 可重复
constexpr size_t INPUT_OFFSETS = 3; // (N_q+1,) int32 累积偏移
constexpr size_t OUTPUT_ATTN = 0;   // (M, h) float32
constexpr size_t ATTR_NMAX_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr uint64_t VEC_ALIGN = 8;           // V 指令 count 8 对齐（chunkSize AlignDown8）
constexpr uint64_t CHUNK_CAP = 1024;        // Tiling 策略 chunk 上限
constexpr uint64_t CHUNK_FLOOR = 16;        // 保守下限兜底（v1 全宽行单位工作量×8，floor 64 会超 UB 预算）
constexpr uint64_t RESERVE_UB = 10 * 1024;  // 队列 descriptor/系统余量（bev_pool_v3 L22 先例）
// fwd 每 chunk 行 UB 字节数（kernel InitBuffer 一一对应，per-q 全宽布局 + 出向压缩）：
//   kBlockQue 双缓冲 2*cDim*4 + prod cDim*4 + idx1Que 双缓冲 2*4 + resultQue(attn 32B slot) 2*h*8*4
//   + compactBuf（opt2 attn 压缩出向 [chunk,h] 连续）h*4
constexpr uint64_t FWD_UB_PER_ROW(uint64_t h, uint64_t d) { return 12 * h * d + 68 * h + 8; }
// fwd 固定 UB：query 全宽行 cDim*4 + offsets 2*4 + 余量
constexpr uint64_t FWD_UB_STATIC(uint64_t h, uint64_t d) { return 4 * h * d + 1024; }
} // namespace

namespace optiling {
static ge::graphStatus TilingForAttentionStep1V2(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep1V2TilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv(); // vector 核数动态获取，勿硬编码
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto qShape = context->GetRequiredInputShape(INPUT_Q);
    auto kShape = context->GetRequiredInputShape(INPUT_K);
    auto index1Shape = context->GetRequiredInputShape(INPUT_INDEX1);
    auto offsetsShape = context->GetRequiredInputShape(INPUT_OFFSETS);
    if (qShape == nullptr || kShape == nullptr || index1Shape == nullptr || offsetsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (qShape->GetOriginShape().GetDimNum() != 3 || kShape->GetOriginShape().GetDimNum() != 3 ||
        index1Shape->GetOriginShape().GetDimNum() != 1 || offsetsShape->GetOriginShape().GetDimNum() != 1) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: invalid dims q=%u k=%u index1=%u offsets=%u.",
            qShape->GetOriginShape().GetDimNum(), kShape->GetOriginShape().GetDimNum(),
            index1Shape->GetOriginShape().GetDimNum(), offsetsShape->GetOriginShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nMaxPtr = attrsPtr->GetInt(ATTR_NMAX_IDX);
    auto mPtr = attrsPtr->GetInt(ATTR_M_IDX);
    CHECK_NULLPTR(nMaxPtr);
    CHECK_NULLPTR(mPtr);
    int64_t nMax = *nMaxPtr;
    int64_t m = *mPtr;
    if (nMax < 0 || m < 0) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: invalid attrs n_max=%ld m=%ld.", (long)nMax, (long)m);
        return ge::GRAPH_FAILED;
    }
    // D4：n_max > 1024 host 拒绝（Python assert n_max <= 1024 的 NPU 对应物，不静默兜底）
    if (nMax > 1024) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: n_max(%ld) exceeds hard limit 1024.", (long)nMax);
        return ge::GRAPH_FAILED;
    }
    // D4：hdim ∈ {16, 32} 双模板硬约束（源码 throw "d != 16 and d != 32" 的 host 对应物）
    uint64_t nQ = offsetsShape->GetOriginShape().GetDim(0) - 1;
    uint64_t mIndex1 = index1Shape->GetOriginShape().GetDim(0);
    uint64_t h = qShape->GetOriginShape().GetDim(1);
    uint64_t hdim = qShape->GetOriginShape().GetDim(2);
    if (hdim != 16 && hdim != 32) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: hdim %lu not in {16, 32} (d != 16 and d != 32).",
            (unsigned long)hdim);
        return ge::GRAPH_FAILED;
    }
    // shape 交叉校验（OpDef 节：M == index1 dim0；q/k dim0 == N_q，不静默）
    if (static_cast<uint64_t>(m) != mIndex1) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: attr m(%ld) != index1 dim0(%lu).", (long)m,
            (unsigned long)mIndex1);
        return ge::GRAPH_FAILED;
    }
    if (qShape->GetOriginShape().GetDim(0) != nQ || kShape->GetOriginShape().GetDim(0) != nQ) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: q dim0(%lu)/k dim0(%lu) != N_q(%lu) (offsets len - 1).",
            (unsigned long)qShape->GetOriginShape().GetDim(0), (unsigned long)kShape->GetOriginShape().GetDim(0),
            (unsigned long)nQ);
        return ge::GRAPH_FAILED;
    }
    if (kShape->GetOriginShape().GetDim(1) != h || kShape->GetOriginShape().GetDim(2) != hdim) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: k dims (%lu,%lu) mismatch q head/hdim (%lu,%lu).",
            (unsigned long)kShape->GetOriginShape().GetDim(1), (unsigned long)kShape->GetOriginShape().GetDim(2),
            (unsigned long)h, (unsigned long)hdim);
        return ge::GRAPH_FAILED;
    }

    // 核分配（任务 = q_idx 全宽（覆盖全 h），taskNum = nQ；per-(q,h) → per-q 消除 h× 重复 gather
    // 与 per-m 固定开销，kernel ProcessTask 一一对应）
    uint64_t taskNum = nQ;
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), taskNum);
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep1V2 tiling: usedCoreNum is 0 (nQ=%lu h=%lu).", (unsigned long)nQ,
            (unsigned long)h);
        return ge::GRAPH_FAILED;
    }
    uint64_t avgTaskNum = taskNum / usedCoreNum;
    uint64_t tailTaskNum = taskNum % usedCoreNum;

    // chunkSize（公式按 v1 buffer 布局落地，kernel InitBuffer 一一对应）
    uint64_t nMaxCap = (nMax > 0) ? static_cast<uint64_t>(nMax) : CHUNK_CAP;
    uint64_t chunk = FloorAlign((ubSize - RESERVE_UB - FWD_UB_STATIC(h, hdim)) / FWD_UB_PER_ROW(h, hdim), VEC_ALIGN);
    chunk = std::min(chunk, std::min(nMaxCap, CHUNK_CAP));
    if (chunk < CHUNK_FLOOR) {
        chunk = CHUNK_FLOOR; // 保守下限兜底（段长小于 chunk 时 seg=min(chunk, end-m0) 自然收缩）
    }
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(hdim == 16 ? 0 : 1); // D4：TilingKey 0=hdim16 / 1=hdim32 双模板分发

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(taskNum);
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_nQ(nQ);
    tiling.set_mTotal(mIndex1);
    tiling.set_headNum(h);
    tiling.set_headDim(hdim);
    tiling.set_nMax(static_cast<uint64_t>(nMax));
    tiling.set_chunkSize(chunk);
    tiling.set_cDim(h * hdim);
    AD_DRIVING_LOGI("AttentionStep1V2 tiling: usedCoreNum=%lu, taskNum=%lu, avgTaskNum=%lu, tailTaskNum=%lu, "
                    "nQ=%lu, m=%lu, h=%lu, hdim=%lu, n_max=%ld, chunk=%lu.",
        usedCoreNum, taskNum, avgTaskNum, tailTaskNum, nQ, mIndex1, h, hdim, (long)nMax, chunk);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAttentionStep1V2(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto mPtr = attrs->GetInt(ATTR_M_IDX);
    CHECK_NULLPTR(mPtr);
    auto qShape = context->GetRequiredInputShape(INPUT_Q);
    auto index1Shape = context->GetRequiredInputShape(INPUT_INDEX1);
    auto offsetsShape = context->GetRequiredInputShape(INPUT_OFFSETS);
    CHECK_NULLPTR(qShape);
    CHECK_NULLPTR(index1Shape);
    CHECK_NULLPTR(offsetsShape);
    if (*mPtr < 0 || qShape->GetDimNum() != 3 || index1Shape->GetDim(0) != static_cast<int64_t>(*mPtr) ||
        qShape->GetDim(0) != offsetsShape->GetDim(0) - 1) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(OUTPUT_ATTN);
    CHECK_NULLPTR(outShape);
    *outShape = {*mPtr, qShape->GetDim(1)}; // (M, h)
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep1V2(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_ATTN, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep1V2 : public OpDef {
  public:
    explicit AttentionStep1V2(const char *name) : OpDef(name) {
        this->Input("q") // (N_q, h, hdim) float32 query
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k") // (N_k, h, hdim) float32 key
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32 key 索引，可重复（bwd 写冲突热点）
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0_offsets") // (N_q+1,) int32 每 query 的 m 段累积偏移
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_max").AttrType(REQUIRED).Int(); // 上限断言 ≤1024（D4）
        this->Attr("m").AttrType(REQUIRED).Int();     // 一致性校验 + 输出 shape 权威

        this->Output("attn") // (M, h) float32 注意力权重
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
            .ExtendCfgInfo("opFile.value", "attention_step1_v2"); // kernel 文件名锚定（attention_step2 先例）

        this->AICore().SetTiling(optiling::TilingForAttentionStep1V2);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep1V2).InferShape(InferShapeForAttentionStep1V2).InferDataType(InferDataTypeForAttentionStep1V2);

OP_ADD(AttentionStep1V2);
} // namespace ops
