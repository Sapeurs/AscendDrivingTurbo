/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step1_v2_grad bwd AscendC kernel（AIV，Kernel 框架伪代码 bwd 落地 + opt1 重构）。
 * 语义真值（参考实现同构，零漂移）：
 *   grad_q[q_idx,h,i] = Σ_{m∈seg(q)} grad_out[m,h] * k[index1[m],h,i]   （D3 裁决②：UB 向量累加，
 *     m 升序固定累加序；单写者直写）
 *   grad_k[index1[m],h,i] += grad_out[m,h] * q[q_idx,h,i]               （D3 裁决①：SetAtomicAdd<float>
 *     全局原子散射，作用域仅包住散射 DataCopy 循环，bev_pool_v3 op_kernel CopyOut L165-170 先例）
 * 任务切分（v0 per-(q,h) → per-q 全宽）：单任务 = q_idx 覆盖全 h（cDim=h*hdim 全宽连续），
 *   直击基线 L1/L2 瓶颈：
 *   ① L1 标量/小 op 向量化：v0 逐行 2×Muls(count-D, S 标量 ×2h/行) → v1 逐 hh GetValue+Duplicate 展开
 *      gob（h 次 count-D Dup，S 标量 ×h/行）+ Mul/Add 全部 count=cDim 大 op（指令数 3h→h+3/行）。
 *   ② L2 per-m 固定开销：k 行 gather h× 重复 → 每 m 单次 cDim 全宽读（MTE2 流量/issue ÷h）；
 *      grad_out 逐行 4B slot 读（seg issue）→ 整段 slab 单 issue；grad_q 直写单 issue（原 h 次）；
 *      grad_k 散射 cDim 全宽（issue ÷h，字节不变）。
 *   数值恒等：prod=Mul(k,gob) 与 v0 逐元素同乘积（fp32 乘法同值）；Add 按 m 升序与 v0 逐行
 *      Muls+Add 完全同序 → grad_q 与 v0/golden 逐位一致（实证基线）；scat=Mul(gob,q) 乘法交换律
 *      同值；grad_k 原子散射序不定（宽容差，语义不变）。
 *   go 展开原语选择（实测）：多 repeat WholeReduceSum（srcRepStride<8）与 BroadCast
 *      LastDim 分支（h∈{2,4}）均 507035 trap → 全部回退仓内实证原语（GetValue/Duplicate/Mul/Add）。
 * 结构（硬约束）：TQue<VECIN/VECOUT,2> 双缓冲流水线；索引/offsets/query TBuf 块载 +
 *   PipeBarrier<PIPE_ALL>。宏/签名照搬同仓先例；TilingKey 0/1 双模板（守卫一致）。
 * ⛔ 零 GlobalTensor 标量访问；散射目标 GM 地址 = idx*cDim（C=h*D 恒 32B 对齐，
 *   长度 cDim*4 32B 对齐 → SetAtomicAdd + DataCopy 直散合法，D3）。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
} // namespace

template <uint64_t D> class AttentionStep1V2GradKernel {
  public:
    __aicore__ inline AttentionStep1V2GradKernel() = delete;

    __aicore__ inline ~AttentionStep1V2GradKernel() = default;

    __aicore__ inline AttentionStep1V2GradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR index1, GM_ADDR index0Offsets,
        GM_ADDR q, GM_ADDR k, GM_ADDR gradQ, GM_ADDR gradK, const AttentionStep1V2GradTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.headNum), cDim_(tiling.cDim),
          chunk_(tiling.chunkSize) {
        InitTask(tiling);
        InitGM(gradOut, index1, index0Offsets, q, k, gradQ, gradK);
        InitBuffer();
    }

    __aicore__ inline void Process() {
        // 任务区间遍历（InitTask avg/tail 公式与 host 一一对应）；任务=q_idx（v1 全宽），守卫模板无关
        for (uint64_t task = taskStartIdx_; task < taskEndIdx_; ++task) {
            ProcessTask(task);
        }
    }

  private:
    __aicore__ inline void InitTask(const AttentionStep1V2GradTilingData &tiling) {
        uint64_t avgTaskNum = tiling.avgTaskNum;
        uint64_t tailTaskNum = tiling.tailTaskNum;
        if (static_cast<uint64_t>(blkIdx_) < tailTaskNum) {
            taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * (avgTaskNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgTaskNum + 1;
        } else {
            taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * avgTaskNum + tailTaskNum;
            taskEndIdx_ = taskStartIdx_ + avgTaskNum;
        }
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR index1, GM_ADDR index0Offsets, GM_ADDR q, GM_ADDR k,
        GM_ADDR gradQ, GM_ADDR gradK) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        offsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0Offsets));
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        gradQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradQ));
        gradKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradK));
    }

    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(offsetsBuf_, 2 * sizeof(int32_t));
        pipe_->InitBuffer(queryBuf_, cDim_ * sizeof(float));             // query 全宽行 [cDim]
        pipe_->InitBuffer(accBuf_, cDim_ * sizeof(float));               // grad_q UB 累加器（D3②）
        pipe_->InitBuffer(gobBuf_, cDim_ * sizeof(float));               // grad_out 行广播 [h, D]（单行复用）
        pipe_->InitBuffer(prodBuf_, cDim_ * sizeof(float));              // 单行乘积中转（逐行 Mul→Add）
        pipe_->InitBuffer(idx1Que_, DOUBLE_BUFFER, chunk_ * sizeof(int32_t));
        pipe_->InitBuffer(kBlockQue_, DOUBLE_BUFFER, chunk_ * cDim_ * sizeof(float));
        pipe_->InitBuffer(goQue_, DOUBLE_BUFFER, chunk_ * hHead_ * sizeof(float));      // grad_out slab [chunk, h]
        pipe_->InitBuffer(resultQue_, DOUBLE_BUFFER, chunk_ * cDim_ * sizeof(float));   // 散射行 [chunk, cDim]
    }

    // 单任务 = q_idx（全 h）：双梯度流完整（grad_q 累加直写 + grad_k 原子散射，无遗漏）
    __aicore__ inline void ProcessTask(uint64_t qIdx) {
        int64_t cDim = static_cast<int64_t>(cDim_);
        int64_t h = static_cast<int64_t>(hHead_);

        auto offUb = offsetsBuf_.Get<int32_t>();
        DataCopyPad(offUb, offsetsGm_[static_cast<int64_t>(qIdx)], {1, 2 * sizeof(int32_t), 0, 0, 0},
            {true, 0, 0, 0});
        auto qUb = queryBuf_.Get<float>();
        DataCopyPad(qUb, qGm_[static_cast<int64_t>(qIdx) * cDim],
            {1, static_cast<uint32_t>(cDim * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>(); // TBuf 裸载 → S/V 读前显式同步
        int64_t start = static_cast<int64_t>(offUb.GetValue(0));
        int64_t end = static_cast<int64_t>(offUb.GetValue(1));
        // 段边界守卫（模板无关）：与 fwd kernel 逐字一致
        if (start < 0) {
            start = 0;
        }
        if (end > static_cast<int64_t>(mTotal_)) {
            end = static_cast<int64_t>(mTotal_);
        }
        if (end < start) {
            end = start;
        }

        auto gradAcc = accBuf_.Get<float>();
        Duplicate(gradAcc, 0.0f, static_cast<uint32_t>(cDim)); // D3②：累加器清零（空段 → 0 直写全覆盖 ✓）
        auto gob = gobBuf_.Get<float>();
        auto prod = prodBuf_.Get<float>();

        for (int64_t m0 = start; m0 < end; m0 += static_cast<int64_t>(chunk_)) {
            int64_t seg = end - m0;
            if (seg > static_cast<int64_t>(chunk_)) {
                seg = static_cast<int64_t>(chunk_);
            }

            // ---- index1 段块载入 ----
            auto idxUb = idx1Que_.AllocTensor<int32_t>();
            DataCopyPad(idxUb, index1Gm_[m0], {1, static_cast<uint32_t>(seg * sizeof(int32_t)), 0, 0, 0},
                {true, 0, 0, 0});
            idx1Que_.EnQue(idxUb);
            idxUb = idx1Que_.DeQue<int32_t>();

            // ---- k 行 gather（全宽 cDim 行，每 m 仅 1 次；pad 行不消费：j<seg 循环天然排除）----
            auto kUb = kBlockQue_.AllocTensor<float>();
            for (int64_t j = 0; j < seg; ++j) {
                int64_t kIdx = static_cast<int64_t>(idxUb.GetValue(j)); // UB 标量读
                DataCopyPad(kUb[static_cast<uint64_t>(j) * cDim_], kGm_[kIdx * cDim],
                    {1, static_cast<uint32_t>(cDim * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
            kBlockQue_.EnQue(kUb);
            kUb = kBlockQue_.DeQue<float>();

            // ---- grad_out 整段 slab 连续载入（单 issue，[seg, h] 连续 GM 区间；TQue 内建 MTE2→V 同步）----
            auto goUb = goQue_.AllocTensor<float>();
            DataCopyPad(goUb, gradOutGm_[m0 * h], {1, static_cast<uint32_t>(seg * h * sizeof(float)), 0, 0, 0},
                {true, 0, 0, 0});
            goQue_.EnQue(goUb);
            goUb = goQue_.DeQue<float>();

            // ---- 逐 m 行向量计算（count=cDim 大 op；g 经 GetValue+Duplicate 展开 [h,1]→[h,D]）----
            // ⛔ BroadCast LastDim 分支实测 h∈{2,4} 507035 trap（其内部 gather 子路径 shape 依赖）
            //    → 改用仓内实证原语：逐 hh GetValue + Duplicate(count=D ≥ 16 ✓)
            auto scat = resultQue_.AllocTensor<float>();
            for (int64_t j = 0; j < seg; ++j) {
                for (int64_t hh = 0; hh < h; ++hh) {
                    float g = goUb.GetValue(static_cast<uint64_t>(j) * hHead_ + hh); // UB 标量读
                    Duplicate(gob[static_cast<uint64_t>(hh) * D], g, static_cast<uint32_t>(D));
                }
                Mul(prod, kUb[static_cast<uint64_t>(j) * cDim_], gob, static_cast<uint32_t>(cDim)); // count=cDim ✓
                Add(gradAcc, gradAcc, prod, static_cast<uint32_t>(cDim)); // UB 原地累加，m 升序同 v0 逐行序
                Mul(scat[static_cast<uint64_t>(j) * cDim_], gob, qUb, static_cast<uint32_t>(cDim)); // 外积行
            }
            resultQue_.EnQue(scat);
            scat = resultQue_.DeQue<float>(); // V→MTE3 同步（TQue 内建）
            // ⛔ D3 作用域纪律：SetAtomicAdd 仅包住散射 DataCopy 循环（bev_pool_v3 L165-170 先例），
            //   V 计算与 grad_q 直写必须在作用域外；index1 重复 → 同址原子累加（宽容差）
            SetAtomicAdd<float>();
            for (int64_t j = 0; j < seg; ++j) {
                int64_t kIdx = static_cast<int64_t>(idxUb.GetValue(j));
                DataCopy(gradKGm_[kIdx * cDim], scat[static_cast<uint64_t>(j) * cDim_],
                    static_cast<uint32_t>(cDim)); // GM 32B 对齐 + 长度 cDim*4 32B 对齐 → DataCopy 直散
            }
            SetAtomicNone();
            resultQue_.FreeTensor(scat);
            goQue_.FreeTensor(goUb);
            kBlockQue_.FreeTensor(kUb);
            idx1Que_.FreeTensor(idxUb);
        }

        // ---- grad_q 单写者直写（含空段：gradAcc 恒 0 亦直写，全覆盖 ✓ D5）----
        PipeBarrier<PIPE_ALL>(); // V(Duplicate/Muls/Add) → MTE3 直写同步（attention_step2_grad L456 先例）
        DataCopyPad(gradQGm_[static_cast<int64_t>(qIdx) * cDim], gradAcc,
            {1, static_cast<uint32_t>(cDim * sizeof(float)), 0, 0, 0});
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, qGm_, kGm_, gradQGm_, gradKGm_;
    GlobalTensor<int32_t> index1Gm_, offsetsGm_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> idx1Que_;    // index1 段块双缓冲
    TQue<TPosition::VECIN, DOUBLE_BUFFER> kBlockQue_;  // k 全宽行 gather 块双缓冲
    TQue<TPosition::VECIN, DOUBLE_BUFFER> goQue_;      // grad_out slab [chunk, h] 双缓冲
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> resultQue_; // grad_k 散射行双缓冲（V→MTE3 同步载体）
    TBuf<TPosition::VECCALC> offsetsBuf_, queryBuf_, accBuf_, gobBuf_, prodBuf_;
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, cDim_, chunk_;
};

extern "C" __global__ __aicore__ void attention_step1_v2_grad(GM_ADDR grad_out, GM_ADDR index1,
    GM_ADDR index0_offsets, GM_ADDR q, GM_ADDR k, GM_ADDR grad_q, GM_ADDR grad_k, GM_ADDR workspace,
    GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    (void)workspace; // 本算子无用户 workspace（入口签名保留）
    // D4：TilingKey 0=hdim16 / 1=hdim32 双模板分发；两分支守卫/结构逐字一致
    if (TILING_KEY_IS(0)) {
        AttentionStep1V2GradKernel<16> kernel(
            &pipe, grad_out, index1, index0_offsets, q, k, grad_q, grad_k, tilingData);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        AttentionStep1V2GradKernel<32> kernel(
            &pipe, grad_out, index1, index0_offsets, q, k, grad_q, grad_k, tilingData);
        kernel.Process();
    }
}
