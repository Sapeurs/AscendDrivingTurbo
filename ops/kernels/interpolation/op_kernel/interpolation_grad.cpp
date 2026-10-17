/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * InterpolationGrad AscendC kernel (Vector/AIV_ONLY, 单实例无 TilingKey).
 * 语义基准: Pointcept pointops interpolation_cuda_kernel backward（atomicAdd 散射累加:
 * grad_input[m',c] = Σ_{(n,i): idx[n,i]=m'} grad_out[n,c] * weight[n,i]）。
 * - D1 忠实形态: kernel 零权重计算（weight 由 torch 侧算好传入）→ TL-1 结构性消除
 *   （本文件无任何 Div/Reciprocal/归一化除法, T4 G4 静态守卫锚）
 * - D5 原子策略: SetAtomicAdd<float>() 首次 GM 写之前开启 + DataCopy 原子行加 +
 *   SetAtomicNone() 全部累加搬运发射后关闭（仓内实锚 bev_pool_v3_grad.cpp:274/:279 同构;
 *   api-atomic §3.3 单一作用域）; gradInGm 已由桥接 at::zeros 预零化（api-atomic §3.2
 *   前置条件「GM 不会自动清零」）; dtype 严格 float32（api-atomic §5.2）。
 *   确定性: float 原子累加顺序不定 = CUDA atomicAdd 同型（规格 §7, OD-2 双侧披露, T6 容差对拍）
 * - 无效索引（D3 安全超集, 与 fwd 同一谓词 OD-63）: valid(idx) = (0 <= idx) && (idx < mTotal),
 *   无效 (n,i) 跳过散射（不写 grad_input）; m==0 时全 idx 必无效 → 零散射（grad_input 保持预零）
 * - 核内行归属: 按查询点 (n) 维切核, 每核对自己的 (n,i) 对散射——同一 grad_input 行可被多核
 *   多 (n,i) 命中 → 必须原子（这正是 atomicAdd 散射语义本身, design §一 D5）
 * - 分核(D7)/尾块 clamp 与 fwd 同款（OD-63 边界守卫逐路径一致）
 * - GM 读一律 DataCopyPad（OD-8, GM→UB 4 参）; 原子行加走 UB→GM DataCopy 3 参——严格 32B 对齐
 *   主路径（c%8==0 契约: GM 行偏移 row*c*4B ≡ 0 mod 32、行宽 c*4B ≡ 0 mod 32、UB tmp TPipe 基址
 *   天然 32B 对齐; 黑名单纪律满足, bev_pool_v3_grad.cpp:277 同构先例）; 所有 GetValue/SetValue
 *   仅作用于 UB LocalTensor（GlobalTensor 标量访问禁忌, T4 G4 grep 0 锚）
 * - V 指令 count 恒 = c（≥8, OD-34）; 主数据流 gradQue TQue<VECIN,2> 双缓冲（OD-36, 1:1 配对
 *   OD-32）; idx/w 整 chunk 常驻小块 TBuf<VECCALC> 块载 + 显式 PipeBarrier（OD-36 允许路线,
 *   与 fwd 同款, design §5.2）; 缩放行 tmp 走 TBuf + PipeBarrier<PIPE_ALL>（V→MTE3→V,
 *   scatter_mean_normal.h:136 先例）
 * - T8 轮2: 原子写事务聚合（冗余搬运消除）——同 chunk 内同目标行贡献先在 UB 槽内累加
 *   （MAX_SLOTS=32 线性查槽; rr*k=48 最坏, 槽满溢出对走原直写兜底——任意分布正确性, OD-63
 *   同谓词）, chunk 末单次 V→MTE3 屏障后逐槽原子写回; C5 合成分布 288→18 原子写/核（16×）。
 *   累加顺序变化落入 bwd 既有非确定披露（规格 §7/OD-2, 1e-5 容差不变）
 * - UB 预算 149632B ≈ 146KB/178KB @ k=128, c=512, R=16（32c 槽 + gradQue 双缓冲 + idx/w）
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t ROW_CHUNK = 16;  // 核内行 chunk（调优挂 tiling.reserve1, T8 消费; 与 fwd 同款）
constexpr uint32_t DBUF = 2;
constexpr uint32_t MAX_SLOTS = 32;  // T8 轮2: 聚合槽上限（rr*k=48 最坏; 槽满溢出走直写兜底）
} // namespace

class InterpolationGradKernel {
  public:
    __aicore__ inline InterpolationGradKernel() = delete;

    __aicore__ inline ~InterpolationGradKernel() = default;

    __aicore__ inline InterpolationGradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR idx, GM_ADDR weight,
        GM_ADDR gradIn, const InterpolationGradTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx())
    {
        nTotal_ = tiling.nTotal;
        mTotal_ = tiling.mTotal;
        cTotal_ = static_cast<uint32_t>(tiling.cTotal);
        k_ = static_cast<uint32_t>(tiling.k);
        nPerCore_ = tiling.nPerCore;
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight));
        gradInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradIn));
        InitBuffer();
    }

    __aicore__ inline void Process() {
        uint64_t coreStart = static_cast<uint64_t>(blkIdx_) * nPerCore_;
        if (coreStart > nTotal_) {
            coreStart = nTotal_;
        }
        uint64_t coreEnd = coreStart + nPerCore_;
        if (coreEnd > nTotal_) {
            coreEnd = nTotal_; // 末核自然截断（nTail 冗余字段互证）
        }
        // 首次 GM 写之前开启（api-atomic §3.3; SetAtomicNone 前 GM 写全为原子累加）;
        // GM 读（MTE2 DataCopyPad）不受原子配置影响（bev_pool_v3_grad CopyOut 阶段同款语义）
        SetAtomicAdd<float>();
        for (uint64_t chunk = coreStart; chunk < coreEnd; chunk += ROW_CHUNK) {
            uint32_t rr = static_cast<uint32_t>(coreEnd - chunk);
            rr = rr > ROW_CHUNK ? ROW_CHUNK : rr; // 尾块 clamp（边界处理①, 与 fwd 同款）
            ProcessChunk(chunk, rr);
        }
        SetAtomicNone(); // 全部累加搬运发射后关闭（仓内实锚 bev_pool_v3_grad.cpp:279/:237 同构）
    }

  private:
    __aicore__ inline void InitBuffer() {
        // 构造期一次性资源规划（OD-32）; 行值 32B 整除同 fwd
        pipe_->InitBuffer(gradQue_, DBUF, ROW_CHUNK * cTotal_ * sizeof(float)); // 主数据流双缓冲
        pipe_->InitBuffer(idxTBuf_, ROW_CHUNK * k_ * sizeof(int32_t)); // idx 整 chunk 块载（§5.2 预算锚）
        pipe_->InitBuffer(wTBuf_, ROW_CHUNK * k_ * sizeof(float));     // weight 整 chunk 块载（同上）
        pipe_->InitBuffer(tmpBuf_, cTotal_ * sizeof(float));           // 单行缩放临时（跨 (r,i) 复用）
        pipe_->InitBuffer(slotAccTBuf_, MAX_SLOTS * cTotal_ * sizeof(float)); // T8 轮2: 聚合槽（跨 chunk 复用）
        pipe_->InitBuffer(slotRowTBuf_, MAX_SLOTS * sizeof(int32_t));         // T8 轮2: 槽→目标行映射
    }

    __aicore__ inline void ProcessChunk(uint64_t chunk, uint32_t rr) {
        auto idxUb = idxTBuf_.Get<int32_t>();
        auto wUb = wTBuf_.Get<float>();
        auto tmp = tmpBuf_.Get<float>();
        auto slotAcc = slotAccTBuf_.Get<float>();
        auto slotRow = slotRowTBuf_.Get<int32_t>();
        // idx/w TBuf 跨 chunk 复用: 上 chunk 标量读(S)毕方可靠 MTE2 覆写（OD-23; 首 chunk 无害;
        // 兼护 slotAcc/slotRow 上 chunk MTE3 读毕——PIPE_ALL 全管线序）
        PipeBarrier<PIPE_ALL>();
        auto gradUb = gradQue_.AllocTensor<float>(); // TQue 节奏（非裸 Alloc, OD-32）
        DataCopyPad(gradUb, gradOutGm_[chunk * cTotal_],
            {1, static_cast<uint32_t>(rr * cTotal_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0}); // GM→UB 4 参
        gradQue_.EnQue(gradUb);
        gradUb = gradQue_.DeQue<float>(); // MTE2→V 排队同步
        DataCopyPad(idxUb, idxGm_[chunk * k_], {1, static_cast<uint32_t>(rr * k_ * sizeof(int32_t)), 0, 0, 0},
            {true, 0, 0, 0}); // TBuf 块载（同 fwd）
        DataCopyPad(wUb, weightGm_[chunk * k_], {1, static_cast<uint32_t>(rr * k_ * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        // MTE2→S/V: idx/w TBuf 消费前置（gradUb 已经 TQue DeQue 同步, OD-23）
        PipeBarrier<PIPE_ALL>();
        // T8 轮2 聚合段: 同目标行贡献累入 UB 槽（新槽 Muls 首贡献 / 旧槽 Muls+Add / 槽满溢出直写兜底）
        uint32_t cnt = 0;
        for (uint32_t r = 0; r < rr; ++r) {
            for (uint32_t i = 0; i < k_; ++i) {
                int32_t row = idxUb.GetValue(r * k_ + i); // UB 标量读（TBuf 块载后经屏障, 4B 对齐合规）
                if (!IsValidRow(row)) { // D3 同一谓词（OD-63 fwd/bwd 一致）; 无效对零散射
                    continue;
                }
                uint32_t s = cnt;
                for (uint32_t j = 0; j < cnt; ++j) { // 线性查槽（cnt ≤ MAX_SLOTS, 实测分布 ≤k 量级）
                    if (slotRow.GetValue(j) == row) {
                        s = j;
                        break;
                    }
                }
                if (s < cnt) { // 旧槽: 累加
                    Muls(tmp, gradUb[r * cTotal_], wUb.GetValue(r * k_ + i), cTotal_); // V count=c≥8（OD-34）
                    Add(slotAcc[s * cTotal_], slotAcc[s * cTotal_], tmp, cTotal_);
                } else if (cnt < MAX_SLOTS) { // 新槽: Muls 首贡献入槽（免零初始化）
                    slotRow.SetValue(cnt, row);
                    Muls(slotAcc[cnt * cTotal_], gradUb[r * cTotal_], wUb.GetValue(r * k_ + i), cTotal_);
                    ++cnt;
                } else { // 槽满溢出兜底: 原子直写（任意分布正确性; 与基线路径同构）
                    Muls(tmp, gradUb[r * cTotal_], wUb.GetValue(r * k_ + i), cTotal_);
                    PipeBarrier<PIPE_ALL>(); // V→MTE3: tmp 写后读（OD-23）
                    // 原子行加: SetAtomicAdd 生效于 UB→GM DataCopy（bev_pool_v3_grad.cpp:277 同构;
                    // 行偏移/行宽 32B 对齐主路径——c%8==0 契约保证）
                    DataCopy(gradInGm_[static_cast<uint64_t>(row) * cTotal_], tmp, cTotal_);
                    PipeBarrier<PIPE_ALL>(); // MTE3→V: 下一 (r,i) 复用 tmp（OD-23）
                }
            }
        }
        // T8 轮2 写回段: V 全毕 → 单屏障 → 逐槽原子连发（事务数 288→cnt, C5 合成分布 cnt=3/chunk）
        PipeBarrier<PIPE_ALL>(); // V→MTE3: slotAcc 写后读（OD-23）
        for (uint32_t j = 0; j < cnt; ++j) {
            DataCopy(gradInGm_[static_cast<uint64_t>(slotRow.GetValue(j)) * cTotal_], slotAcc[j * cTotal_],
                cTotal_); // 原子行加连发（无逐对屏障, bev_pool_v3_grad.cpp:277 同构）
        }
        gradQue_.FreeTensor(gradUb); // → 下一 chunk 流水复用 gradQue
    }

    // D3 安全超集谓词（fwd/bwd 单一定义, OD-63）: 无效 idx 含 idx<0（未满位哨兵 -1）与 idx≥m
    // 越界上界防护——两者一律跳过散射（CUDA 载体该域为 UB, 双载体披露见 ops/interpolation.py）
    __aicore__ inline bool IsValidRow(int32_t row) const {
        return row >= 0 && static_cast<uint64_t>(row) < mTotal_;
    }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t nTotal_;
    uint64_t mTotal_;
    uint32_t cTotal_;
    uint32_t k_;
    uint64_t nPerCore_;

    GlobalTensor<float> gradOutGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> gradInGm_;

    TQue<TPosition::VECIN, DBUF> gradQue_;
    TBuf<TPosition::VECCALC> idxTBuf_;
    TBuf<TPosition::VECCALC> wTBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> slotAccTBuf_; // T8 轮2: 聚合槽累加器（32×c）
    TBuf<TPosition::VECCALC> slotRowTBuf_; // T8 轮2: 槽→目标行映射（32×int32）
};

extern "C" __global__ __aicore__ void interpolation_grad(GM_ADDR gradOut, GM_ADDR idx, GM_ADDR weight, GM_ADDR gradIn,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    InterpolationGradKernel kernel(&pipe, gradOut, idx, weight, gradIn, tilingData);
    kernel.Process();
}
