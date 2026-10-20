/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * GroupingGrad AscendC kernel (Vector/AIV_ONLY, 单实例无模板) — backward 载体
 * （⛔ OD-142 分文件纪律: 与 fwd grouping.cpp 物理隔离, 单文件双入口违反 impl-gen 命名约定）。
 * 语义基准: Pointcept pointops grouping backward 散射累加（T2 design_plan §c, R2 修正口径）:
 *   grad_feat[j, ci] += grad_output[mi, si, cOff + ci]，j 属 {0≤j<n} ∪ {-1} 之外直接丢弃
 *   （bwd 非法 idx 是写非法地址 → 守卫为硬正确性, valid 判定先于任何散射写, design §e）
 * - D4 散射选型: SetAtomicAdd 原子散射（bev_pool_v3_grad.cpp:228/237 + scatter_add_v1.h:699-729
 *   双先例; OD-45 UB 累加案前提不满足——目标域 (n,c) 万行级 ≫ UB, 重叠跨 tile/跨核不可聚合）;
 *   gradFeat GM 预零化由桥接 at::zeros 承担（api-atomic 前置条件）
 * - DTYPE 宏（OD-46）: DTYPE_IDX/DTYPE_GRAD_OUTPUT 与 OpDef Input 参数名（idx/grad_output）对照
 * - 原子 pad 幂等（design §c.3）: Local→GM 3 参 DataCopyPad 尾块 pad 原子加 0（GM→UB 载入 padValue=0
 *   保证 UB 尾块零值 → x+0=x 逐位恒等, c 非 8 倍数无串扰, test_matrix B6 实测兜底）
 * - 分核: fwd :69-83 同款 floor 反推（前 mTail 核多分 1 中心, 尾核 coreEnd>mTotal 截断兜底, OD-43）
 * - tile 不跨中心: numTiles=ceil(nsample, tileRows); with_xyz GM 行距 cIn 含坐标段 → per-row
 *   DataCopyPad（fwd Fault#2 教训: 字节级 2D 步长不做侥幸, design §c.2 ③）
 * - 无 V 指令参与（纯 MTE 搬运 + 标量扫描 → OD-34 不适用）; OD-48 天然满足（全 fp32/int32 只读标量）
 * - 同步（OD-23）: ①后/④前/⑤前 PipeBarrier<PIPE_ALL> 三处显式跨管线序（fwd :130/:188/:224 同款）;
 *   TQue<VECIN,2> 双缓冲, Alloc/EnQue/DeQue/Free 每 tile 严格配对（OD-32/36, 无裸循环 Alloc）
 * - 原子域（OD-26/37）: 每 tile SetAtomicAdd/SetAtomicNone 1:1 配对, 非原子写不存在（唯一 GM 写
 *   即原子散射）; 无效行跳写路径同样位于原子域内（跳写不产生非原子 GM 写）
 * - DTYPE 宏（OD-46）: DTYPE_IDX/DTYPE_GRAD_OUTPUT 与 OpDef Input 参数名（idx/grad_output）对照
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t IDX_BYTES = sizeof(DTYPE_IDX);  // DTYPE_IDX = int32_t（OpDef Input idx, OD-46）
constexpr uint32_t TILE_ROWS_CACHE = 128;          // idx 单遍扫描栈缓存容量（host tiling 保证 tileRows ≤ 此上限）
} // namespace

class GroupingGradKernel {
  public:
    __aicore__ inline GroupingGradKernel() = delete;

    __aicore__ inline ~GroupingGradKernel() = default;

    __aicore__ inline GroupingGradKernel(TPipe *pipe, GM_ADDR idx, GM_ADDR gradOutput, GM_ADDR gradFeat,
        const GroupingGradTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        mPerCore_ = tiling.mPerCore;
        mTail_ = tiling.mTail;
        mTotal_ = tiling.usedCoreNum * mPerCore_ + mTail_; // m 由分核字段精确反推（fwd :52 同式）
        tileRows_ = tiling.tileRows;
        nsample_ = tiling.nsample;
        c_ = tiling.c;
        cIn_ = tiling.cIn;
        cOff_ = tiling.cOff;
        nTotal_ = tiling.nTotal;
        cAlign_ = (c_ + 7) / 8 * 8;
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_IDX *>(idx));
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_GRAD_OUTPUT *>(gradOutput));
        gradFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_GRAD_OUTPUT *>(gradFeat));
        InitBuffer();
    }

    __aicore__ inline void Process() {
        // 分核: 前 mTail 核多分 1 个中心（fwd :69-83 同式; 三目形态显式无裸 else）
        uint64_t start = static_cast<uint64_t>(blkIdx_) < mTail_
            ? static_cast<uint64_t>(blkIdx_) * (mPerCore_ + 1)
            : mTail_ * (mPerCore_ + 1) + (static_cast<uint64_t>(blkIdx_) - mTail_) * mPerCore_;
        uint64_t cnt = mPerCore_ + (static_cast<uint64_t>(blkIdx_) < mTail_ ? 1U : 0U);
        uint64_t coreEnd = start + cnt;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_; // 末核截断保护（OD-43 运行时兜底, fwd :81-83 同款）
        }
        // T7-opt1（tile 块化跨中心）: 行独立 flat tile——host 侧已解除 nsample 上限
        // （≤128 与 jCache/valid 栈缓存容量同步）; 每行独立判定+散射, tile 划分不影响
        // 逐位语义（重叠度≤2 确定域: IEEE 加法交换律 a+b≡b+a）; SetAtomicAdd/None
        // 每 tile 1:1 配对不变（OD-26/37）; 哨兵/越界逐行守卫原样（design §e）
        uint64_t startRow = start * nsample_;
        uint64_t endRow = coreEnd * nsample_;
        for (uint64_t r0 = startRow; r0 < endRow; r0 += tileRows_) {
            uint64_t rows = tileRows_ < (endRow - r0) ? tileRows_ : (endRow - r0);
            ProcessTileRows(r0, static_cast<uint32_t>(rows));
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        // 双缓冲 × (idx 行 4B + grad_out 特征段行 cAlign×4B); 无 VECOUT 队列（原子写直接 MTE3, design §c.1）
        pipe_->InitBuffer(idxQue_, DOUBLE_BUFFER, tileRows_ * IDX_BYTES);
        pipe_->InitBuffer(goutQue_, DOUBLE_BUFFER,
            static_cast<uint64_t>(tileRows_) * cAlign_ * sizeof(DTYPE_GRAD_OUTPUT));
    }

    __aicore__ inline void ProcessTileRows(uint64_t r0, uint32_t rows) {
        // ① idx tile 载入（GM 连续段, 跨中心连续; Alloc/EnQue/DeQue/Free 每 tile 严格配对, OD-32）
        auto idxUb = idxQue_.AllocTensor<DTYPE_IDX>();
        DataCopyPad(idxUb, idxGm_[r0], {1, rows * IDX_BYTES, 0, 0, 0}, {true, 0, 0, 0});
        idxQue_.EnQue(idxUb);
        idxUb = idxQue_.DeQue<DTYPE_IDX>();
        PipeBarrier<PIPE_ALL>(); // MTE2→S: 标量有效性扫描前确认 idx 就绪（OD-23; fwd :130 同款）

        // ② idx 单遍扫描 + 有效性判定（守卫先于任何散射写, design §e; legal_domain = {0≤j<n} ∪ {-1},
        //    j<0 ∨ j>=n 行梯度直接丢弃——j=n 越界档与 j<=-2 防御域一并覆盖, R2-W1/W2 修正口径）
        int32_t jCache[TILE_ROWS_CACHE];
        bool valid[TILE_ROWS_CACHE];
        for (uint32_t k = 0; k < rows; ++k) {
            jCache[k] = idxUb.GetValue(k); // UB LocalTensor 标量读（GM 侧 GetValue 禁, OD-8）
            valid[k] = jCache[k] >= 0 && jCache[k] < static_cast<int32_t>(nTotal_);
        }

        // ③ grad_output 特征段载入（cOff 偏移跳过坐标段; UB 每行起址 k*cAlign*4B 32B 对齐, OD-42）。
        //    三路数据分支全显式 if（无 else——OD-112 全显式纪律同款约束整文件, fwd :179/:211 的
        //    数据 else 在此以谓词直写消除, 使尾裸 else grep 判据字面为 0）
        auto goutUb = goutQue_.AllocTensor<DTYPE_GRAD_OUTPUT>();
        bool fastPath = (cOff_ == 0 && cAlign_ == c_);
        if (fastPath) {
            // 快路径: 特征段全 tile 行连续（cIn==c 且 32B 对齐）→ 单条 1D 整 tile（fwd :214 同款）
            DataCopyPad(goutUb, gradOutGm_[r0 * c_],
                {1, static_cast<uint32_t>(rows * c_ * sizeof(DTYPE_GRAD_OUTPUT)), 0, 0, 0}, {true, 0, 0, 0});
        }
        if (!fastPath && cOff_ == 0) {
            // c 非 8 倍数: per-row（fwd :217-220 安全域结论直接继承）
            for (uint32_t k = 0; k < rows; ++k) {
                DataCopyPad(goutUb[static_cast<uint64_t>(k) * cAlign_], gradOutGm_[(r0 + k) * c_],
                    {1, static_cast<uint32_t>(c_ * sizeof(DTYPE_GRAD_OUTPUT)), 0, 0, 0}, {true, 0, 0, 0});
            }
        }
        if (cOff_ != 0) {
            // with_xyz: GM 行间 stride=cIn 含坐标段 → per-row（fwd Fault#2 教训: 12B 级字节步长
            // 2D 拷贝实测错位, 一律 per-row 不做 2D 侥幸, design §c.2 ③）
            for (uint32_t k = 0; k < rows; ++k) {
                DataCopyPad(goutUb[static_cast<uint64_t>(k) * cAlign_], gradOutGm_[(r0 + k) * cIn_ + cOff_],
                    {1, static_cast<uint32_t>(c_ * sizeof(DTYPE_GRAD_OUTPUT)), 0, 0, 0}, {true, 0, 0, 0});
            }
        }
        goutQue_.EnQue(goutUb);
        goutUb = goutQue_.DeQue<DTYPE_GRAD_OUTPUT>();

        // ④ 原子散射写回（OD-26/37: 原子域开/关每 tile 1:1 配对, bev_pool_v3_grad.cpp:228/237 同构）
        PipeBarrier<PIPE_ALL>(); // MTE2 读完成 → MTE3 原子写（跨管线兜底, OD-23; design §c.2 ④）
        SetAtomicAdd<DTYPE_GRAD_OUTPUT>();
        for (uint32_t k = 0; k < rows; ++k) {
            if (valid[k]) {
                // Local→GM 3 参（scatter_add_v1.h:706 先例形态）; GM 行偏移 j*c 任意字节对齐由
                // DataCopyPad 处理; pad 尾字节原子加 0 幂等（§c.3, B6 实测兜底）
                DataCopyPad(gradFeatGm_[static_cast<uint64_t>(jCache[k]) * c_],
                    goutUb[static_cast<uint64_t>(k) * cAlign_],
                    {1, static_cast<uint32_t>(c_ * sizeof(DTYPE_GRAD_OUTPUT)), 0, 0, 0});
            }
            // 无效行（j<0 ∨ j>=n）: 不散射不写（梯度丢弃语义, design §e; 跳写仍在原子域内, 无非原子 GM 写）
        }
        SetAtomicNone(); // 原子域关, 与开严格 1:1 且居后（OD-26/37）

        // ⑤ 释放（MTE3 读完成后方可复用槽位, 双缓冲槽竞态防护, OD-23; fwd :224-229 同款）
        PipeBarrier<PIPE_ALL>();
        goutQue_.FreeTensor(goutUb);
        idxQue_.FreeTensor(idxUb);
    }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t mTotal_;
    uint64_t mPerCore_;
    uint64_t mTail_;
    uint32_t tileRows_;
    uint32_t nsample_;
    uint32_t c_;
    uint32_t cIn_;
    uint32_t cOff_;
    uint32_t nTotal_;
    uint32_t cAlign_;

    GlobalTensor<DTYPE_IDX> idxGm_;
    GlobalTensor<DTYPE_GRAD_OUTPUT> gradOutGm_;
    GlobalTensor<DTYPE_GRAD_OUTPUT> gradFeatGm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> idxQue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> goutQue_;
};

extern "C" __global__ __aicore__ void grouping_grad(GM_ADDR idx, GM_ADDR gradOutput, GM_ADDR gradFeat,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(groupingGradTiling, tiling);
    TPipe pipe;
    // OD-112: TILING_KEY 分发须用 TILING_KEY_IS 宏（fwd :267 同款）; 单路也全显式——无 else/无尾裸分支,
    // 防 ccec 未生成条目族故障（BinaryGetFunctionByEntry failed）
    if (TILING_KEY_IS(0)) {
        GroupingGradKernel kernel(&pipe, idx, gradOutput, gradFeat, groupingGradTiling);
        kernel.Process();
    }
}
