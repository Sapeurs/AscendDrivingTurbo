/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Interpolation AscendC kernel (Vector/AIV_ONLY, 单实例无 TilingKey).
 * 语义基准: Pointcept pointops interpolation_cuda_kernel forward（(idx, weight) → 加权聚合
 * 纯 gather 载体: out[n,c] = Σ_i weight[n,i] * feat[idx[n,i],c]）。
 * - D1 忠实形态: kernel 零权重计算（weight 由 torch 侧 IEEE 三步算好传入）→ TL-1 结构性消除
 *   （本文件无任何 Div/Reciprocal/归一化除法, T4 G4 静态守卫锚）
 * - k 项固定 i 升序累加（规格 §7 fwd 确定性; Muls+Add 两指令分离无 FMA 融合, design §七 R1）
 * - 无效索引（D3 安全超集, 与 bwd 同一谓词 OD-63）: valid(idx) = (0 <= idx) && (idx < mTotal),
 *   无效 (n,i) 跳过 gather 与累加; 全 invalid 行输出 0（Duplicate 零初始化后无累加, 整行仍全覆盖写）
 * - 分核(D7): 行维 n 均分 nPerCore; coreStart/End = clamp(blk*nPerCore, [0, n]), 尾块 Rr clamp
 *   （与 bwd 同款, OD-63 边界守卫逐路径一致）
 * - GM 数据访问一律 DataCopyPad（OD-8, GM→UB 输入 4 参 / UB→GM 输出 3 参）; 所有 GetValue/SetValue
 *   仅作用于 UB LocalTensor（GlobalTensor 标量访问禁忌, T4 G4 grep 0 锚）
 * - V 指令 count 恒 = c 或 Rr*c（c % 8 == 0 契约, ≥8 满足 OD-34）
 * - 主数据流 TQue<VECIN/VECOUT,2> 双缓冲（OD-36, 循环零裸 AllocTensor——全部构造期 InitBuffer,
 *   循环内 Alloc→EnQue→DeQue→Free 1:1 配对 OD-32）; idx/w 为整 chunk 常驻小块 → TBuf<VECCALC>
 *   构造期一次块载 + 显式 PipeBarrier（OD-36 允许路线, knn offBuf_/FPS candIdxBuf_ 仓内先例;
 *   design §5.1 B1 修正: 原 TQue<VECIN,2> 第二槽位全程空置白占 16KB 为越限根因）
 * - T8 轮3: MTE2/V 双缓冲重叠（预取深度 1——iter i 的 V 计算与 iter i+1 的 MTE2 gather 重叠,
 *   替代基线 per-i Alloc→DeQue→V→Free 全串行）+ 累加器并入 outQue（消 accBuf 与逐行 UB→UB
 *   出拷, V 直接累加进 VECOUT 缓冲）; 跨管线同步全部走 TQue EnQue/DeQue（OD-36 生产先例路线）
 * - 跨管线过渡显式 PipeBarrier<PIPE_ALL>（OD-23; UB→UB 拷贝两侧屏障同 pad_replicate_backward 先例）
 * - UB 预算 149504B ≈ 146KB/178KB @ k=128, c=512, R=16（design §5.1, featQue/outQue 双缓冲
 *   + tmp + idx/w; ROW_CHUNK 上调须由 tiling 期 reserve1 消费并按预算公式 4c(5R+1)+8Rk 重核 clamp）
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t ROW_CHUNK = 16; // 核内行 chunk（调优挂 tiling.reserve1, T8 消费）
constexpr uint32_t DBUF = 2;
} // namespace

class InterpolationKernel {
  public:
    __aicore__ inline InterpolationKernel() = delete;

    __aicore__ inline ~InterpolationKernel() = default;

    __aicore__ inline InterpolationKernel(TPipe *pipe, GM_ADDR feat, GM_ADDR idx, GM_ADDR weight, GM_ADDR out,
        const InterpolationTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx())
    {
        nTotal_ = tiling.nTotal;
        mTotal_ = tiling.mTotal;
        cTotal_ = static_cast<uint32_t>(tiling.cTotal);
        k_ = static_cast<uint32_t>(tiling.k);
        nPerCore_ = tiling.nPerCore;
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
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
        for (uint64_t chunk = coreStart; chunk < coreEnd; chunk += ROW_CHUNK) {
            uint32_t rr = static_cast<uint32_t>(coreEnd - chunk);
            rr = rr > ROW_CHUNK ? ROW_CHUNK : rr; // 尾块 clamp（边界处理①, 与 bwd 同款）
            ProcessChunk(chunk, rr);
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        // 构造期一次性资源规划（OD-32: 循环内零裸 AllocTensor）; 全部行值 32B 整除
        // （c%8==0 → c*4B ≡ 0 mod 32; R·k·4B 同理）, TPipe 对齐无隐性开销
        pipe_->InitBuffer(idxTBuf_, ROW_CHUNK * k_ * sizeof(int32_t)); // idx 整 chunk 块载（§5.1 预算锚）
        pipe_->InitBuffer(wTBuf_, ROW_CHUNK * k_ * sizeof(float));     // weight 整 chunk 块载（同上）
        pipe_->InitBuffer(featQue_, DBUF, ROW_CHUNK * cTotal_ * sizeof(float)); // 每轮 i 复用（k 轮流水）
        pipe_->InitBuffer(tmpBuf_, cTotal_ * sizeof(float));             // 单行缩放临时（跨 (r,i) 复用）
        pipe_->InitBuffer(outQue_, DBUF, ROW_CHUNK * cTotal_ * sizeof(float)); // T8 轮3: 兼行累加器（消 accBuf）
    }

    __aicore__ inline void ProcessChunk(uint64_t chunk, uint32_t rr) {
        auto idxUb = idxTBuf_.Get<int32_t>();
        auto wUb = wTBuf_.Get<float>();
        auto tmp = tmpBuf_.Get<float>();
        // idx/w TBuf 跨 chunk 复用: 上 chunk 标量读(S)毕方可靠 MTE2 覆写（OD-23; 首 chunk 无害）
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(idxUb, idxGm_[chunk * k_], {1, static_cast<uint32_t>(rr * k_ * sizeof(int32_t)), 0, 0, 0},
            {true, 0, 0, 0}); // GM→UB 4 参, TBuf 块载
        DataCopyPad(wUb, weightGm_[chunk * k_], {1, static_cast<uint32_t>(rr * k_ * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        // TBuf 无队列自动同步: 载入毕方可 GetValue（MTE2→S/V, OD-23）
        PipeBarrier<PIPE_ALL>();
        // T8 轮3: 行累加器直接落在 VECOUT 缓冲（消 accBuf + 逐行 UB→UB 出拷）; 零初始化语义不变
        auto outUb = outQue_.AllocTensor<float>(); // TQue 节奏（非裸 Alloc, OD-32）
        Duplicate(outUb, 0.0f, rr * cTotal_); // 行级零初始化 → 全 invalid 行输出 0（D3）; count=Rr*c≥8（OD-34）
        // MTE2/V 双缓冲重叠（预取深度 1, DBUF=2 背压自然限流——T8 轮3）:
        // 预取 i=0 → 循环内 [DeQue(i) → 发射 MTE2(i+1) → V 计算(i) → Free(i)]，
        // V(i) 与 MTE2(i+1) 跨管线重叠（基线为 per-i Alloc→DeQue→V→Free 全串行, MTE2/V 零重叠）
        auto featPf = featQue_.AllocTensor<float>();
        for (uint32_t r = 0; r < rr; ++r) {
            int32_t row = idxUb.GetValue(r * k_); // UB 标量读（TBuf 块载后经屏障, 4B 对齐合规）
            if (IsValidRow(row)) { // D3 谓词: 0 <= idx < mTotal（无效→不 gather 不累加）
                // GM→UB 4 参行搬运; 行偏移 row*c: c%8==0 → 32B 对齐（MTE2 主路径）
                DataCopyPad(featPf[r * cTotal_], featGm_[static_cast<uint64_t>(row) * cTotal_],
                    {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
        }
        featQue_.EnQue(featPf); // MTE2→V 首块入队
        for (uint32_t i = 0; i < k_; ++i) {
            auto featUb = featQue_.DeQue<float>(); // MTE2(i)→V 排队同步
            if (i + 1 < k_) { // 预取 i+1（占用另一槽位; 槽满则此处阻塞=自然背压, 无死锁:
                              // i 轮 alloc 的槽位在上一轮 Free 后必然空闲）
                auto featPf2 = featQue_.AllocTensor<float>();
                for (uint32_t r = 0; r < rr; ++r) {
                    int32_t row = idxUb.GetValue(r * k_ + i + 1);
                    if (IsValidRow(row)) { // 同一谓词（OD-63 守卫一致）
                        DataCopyPad(featPf2[r * cTotal_], featGm_[static_cast<uint64_t>(row) * cTotal_],
                            {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
                    }
                }
                featQue_.EnQue(featPf2);
            }
            for (uint32_t r = 0; r < rr; ++r) {
                int32_t row = idxUb.GetValue(r * k_ + i); // 同一谓词（OD-63 守卫一致）
                if (IsValidRow(row)) {
                    Muls(tmp, featUb[r * cTotal_], wUb.GetValue(r * k_ + i), cTotal_); // V count=c≥8（OD-34）
                    Add(outUb[r * cTotal_], outUb[r * cTotal_], tmp, cTotal_); // k 项固定 i 升序累加（规格 §7 fwd 确定性）
                }
            }
            featQue_.FreeTensor(featUb); // → 下一 i 流水复用 featQue
        }
        // V→MTE3: 累加毕方出队写 GM（TQue 排队同步, OD-36）
        outQue_.EnQue(outUb);
        outUb = outQue_.DeQue<float>(); // V→MTE3 序守卫
        DataCopyPad(outGm_[chunk * cTotal_], outUb, {1, static_cast<uint32_t>(rr * cTotal_ * sizeof(float)), 0, 0, 0});
        outQue_.FreeTensor(outUb);
        // idx/w TBuf 构造期常驻（无队列 Free; 覆写由下 chunk 首屏障保护）
    }

    // D3 安全超集谓词（fwd/bwd 单一定义, OD-63）: 无效 idx 含 idx<0（未满位哨兵 -1）与 idx≥m
    // 越界上界防护——两者贡献一律置零（CUDA 载体该域为 UB, 双载体披露见 ops/interpolation.py）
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

    GlobalTensor<float> featGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> outGm_;

    TBuf<TPosition::VECCALC> idxTBuf_;
    TBuf<TPosition::VECCALC> wTBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TQue<TPosition::VECIN, DBUF> featQue_;
    TQue<TPosition::VECOUT, DBUF> outQue_;
};

extern "C" __global__ __aicore__ void interpolation(GM_ADDR feat, GM_ADDR idx, GM_ADDR weight, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    InterpolationKernel kernel(&pipe, feat, idx, weight, out, tilingData);
    kernel.Process();
}
