/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step1_v2 fwd AscendC kernel（AIV，Kernel 框架伪代码落地 + opt1 重构）。
 * 语义真值（参考实现同构，零漂移）：
 *   attn[m, h] = Σ_{i<hdim} q[q_idx, h, i] * k[index1[m], h, i]，段 q = [offsets[q_idx], offsets[q_idx+1])
 * 任务切分（v0 per-(q,h) → per-q 全宽）：单任务 = q_idx 覆盖全 h（cDim=h*hdim 全宽连续），
 *   消除 v0 三重 per-(q,h) 开销（基线 L1/L2 瓶颈）：
 *   ① k 行 gather h× 重复（每 (q,h) 任务各读一次同 k 行 → v1 每行仅 1 次 cDim 全宽读，MTE2 流量/issue 数 ÷h）；
 *   ② grad_out 式逐行小访问 → v1 无此问题（fwd 本就按行产出）；
 *   ③ V 侧 count-D 小 op（Bcast+Mul segA*D + 逐行 WholeReduceSum）→ v1 逐行 Mul(count=cDim)
 *      + 逐 (m,h) WholeReduceSum(repeat=1 循环，仓内实证形态)。
 *   q 行不再 BroadCast（逐行 Mul 直接以 qUb 全宽行作第二操作数，count=cDim 相等）。
 *   数值恒等：Mul/WholeReduceSum(count=D) 与 v0 逐元素同 op 同序 → attn 与 v0 逐位一致。
 *   守卫：start/end 钳制模板无关外层逐字一致；pad 行（[seg,segA)）v1 不再消费
 *   （Mul/Reduce 仅 j<seg / repeat=seg*h），无需 Duplicate 清零（v0 的 pad 清零随其 segA 消费模式一并删除）。
 * 归约形态（trap 规避修正）：多 repeat WholeReduceSum（srcRepStride=D/8<8）实测 507035 向量核异常
 *   ——本仓 reduce 全部先例为 repeat=1 循环（attention_step2_grad.cpp:234 等），故回退逐行循环形态
 *   （归约指令数与 v0 同，收益不受损：Mul 合并与 k gather 合并仍成立）。
 * attn 出向循环序（实测修正，v1 历史留痕）：hh 外层 / j 内层——连续 4B 写须跨 32B GM 扇区（v0 同款），
 *   hh 内层会 8 连写同扇区 → 串行 RMW 使 MTE3 吞吐减半（fwd 实测 0.84×/0.78× 吞吐根因）。
 *   （opt2 出向压缩后逐 4B 写消失，该循环序问题随之消亡，仅 v1 历史记录。）
 * ⛔ 全 kernel 零 GlobalTensor 标量访问——GM 访问仅 DataCopyPad（入 4 参/出 3 参），
 *   随机索引读经 UB LocalTensor.GetValue（bev_pool_v3 L138-139 先例）。
 * 出向（opt2 压缩 → opt3 GatherMask 化）：v1 逐 (m,h) 4B DataCopyPad 为结构性
 *   MTE3 瓶颈（opt1 实测 fwd mte3% 0.58~0.64）。v2 在 slot 归约后加 S 侧压缩：GetValue(slot 第 0 元素)
 *   → SetValue 写入 compact [chunk*h] 连续缓冲 → 每 chunk 单次 1D DataCopyPad 突发（mte3% 0.006~0.063
 *   结构性消除），但 S 压缩循环（seg*h GetValue + seg*h SetValue）成为新主导（opt2 实测 fwd scalar%
 *   0.541~0.556）。v3 将整窗压缩迁移到 V 管线 GatherMask：每 8 slot（64 float，GATHER_CHUNK 同
 *   dot_prod_with_idx_grad.cpp 实证窗口）一次调用，uint32 位图掩码 0x01010101（每 8 float 选第 0 元素）
 *   提取到 compact 连续 8 float（dst 每 rep 推进 32B 对齐，避开 op_host dot_prod_with_idx.cpp:64
 *   注释的多 rep dst 非 32B 对齐 507035 陷阱——本实现单 rep 循环 + dst 32B 对齐双重规避）。原语出处：
 *   仓内上板实证 dot_prod_with_idx_grad.cpp:258（GatherMaskParams(1,1,8,0) 同参）；h=8 时 seg*h 恒
 *   8 的倍数 → 整窗精确切分；h≠8 尾数（total%8）保持 v2 S 循环 GetValue/SetValue 兜底（守卫与
 *   整窗路径模板无关逐字一致）。提取为 bit-exact 值传递（非算术变换）→ attn 与 v2 逐位一致。
 *   每 chunk S 标量 op 2*seg*h → seg*h/8 次 V GatherMask + 地址推进，scalar 管线主导期消除。
 *   同步纪律：slot DeQue 后 PipeBarrier<PIPE_ALL>（V→S/V 读 stage 可见）→ GatherMask(V 写
 *   compact)/S 兜底 → PipeBarrier<PIPE_ALL>（V/S→MTE3）→ 单突发直写；compact 跨 chunk 复用由下一
 *   chunk 的全管线屏障天然覆盖（上轮 MTE3 读完成先于下轮写入）。
 * 结构（硬约束）：TQue<VECIN/VECOUT,2> 双缓冲流水线；索引/offsets/query TBuf 块载 +
 *   PipeBarrier<PIPE_ALL>。宏/签名照搬同仓先例：GET_TILING_DATA /
 *   TPipe pipe 局部变量 / kernel 入口含 GM_ADDR workspace /
 *   KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)。TilingKey 分发（D4）：0→<16> / 1→<32>。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint64_t SLOT_FLOATS = 8; // attn 出向 slot：8 float = 32B（UB src 32B 对齐纪律）
// opt3 GatherMask 压缩参数（dot_prod_with_idx_grad.cpp 实证形态照搬：窗口 64 float = 8 slot，
// 每 32 元素 1 个 uint32 掩码字，每 8 float 选第 0 元素 → 位图 0x01010101）
constexpr uint64_t GATHER_WINDOW = 64;         // float/窗 = 8 slot
constexpr uint32_t GATHER_MASK_WORD = 0x01010101u;
} // namespace

template <uint64_t D> class AttentionStep1V2FwdKernel {
  public:
    __aicore__ inline AttentionStep1V2FwdKernel() = delete;

    __aicore__ inline ~AttentionStep1V2FwdKernel() = default;

    __aicore__ inline AttentionStep1V2FwdKernel(TPipe *pipe, GM_ADDR q, GM_ADDR k, GM_ADDR index1,
        GM_ADDR index0Offsets, GM_ADDR attn, const AttentionStep1V2TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.headNum), cDim_(tiling.cDim),
          chunk_(tiling.chunkSize) {
        InitTask(tiling);
        InitGM(q, k, index1, index0Offsets, attn);
        InitBuffer();
        BuildGatherMask();
    }

    __aicore__ inline void Process() {
        // 任务区间遍历（InitTask avg/tail 公式与 host 一一对应）；任务=q_idx（v1 全宽），守卫模板无关
        for (uint64_t task = taskStartIdx_; task < taskEndIdx_; ++task) {
            ProcessTask(task);
        }
    }

  private:
    __aicore__ inline void InitTask(const AttentionStep1V2TilingData &tiling) {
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

    __aicore__ inline void InitGM(GM_ADDR q, GM_ADDR k, GM_ADDR index1, GM_ADDR index0Offsets, GM_ADDR attn) {
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        offsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0Offsets));
        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attn));
    }

    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(offsetsBuf_, 2 * sizeof(int32_t));      // 2 元素对齐块（8B，pad 到 32B）
        pipe_->InitBuffer(queryBuf_, cDim_ * sizeof(float));      // query 全宽行 [cDim]，单任务复用
        pipe_->InitBuffer(prodBuf_, chunk_ * cDim_ * sizeof(float)); // [chunk, cDim] 乘积中间（reduce 源）
        pipe_->InitBuffer(idx1Que_, DOUBLE_BUFFER, chunk_ * sizeof(int32_t));
        pipe_->InitBuffer(kBlockQue_, DOUBLE_BUFFER, chunk_ * cDim_ * sizeof(float));
        pipe_->InitBuffer(resultQue_, DOUBLE_BUFFER, chunk_ * hHead_ * SLOT_FLOATS * sizeof(float)); // 32B slot/值
        pipe_->InitBuffer(compactBuf_, chunk_ * hHead_ * sizeof(float)); // opt2 attn 压缩出向 [chunk*h] 连续
        pipe_->InitBuffer(gatherMaskBuf_, 2 * sizeof(uint32_t));  // opt3 GatherMask 位图（64f=2 words）
    }

    // opt3 GatherMask 位图构造（dot_prod_with_idx_grad.cpp BuildMask 简化形态：常量 0x01010101，
    // 每 8 float 选第 0 元素；S SetValue 构造一次，与首个使用点之间的 PipeBarrier<PIPE_ALL> 覆盖同步）
    __aicore__ inline void BuildGatherMask() {
        gatherMask_ = gatherMaskBuf_.Get<uint32_t>();
        gatherMask_.SetValue(0, GATHER_MASK_WORD);
        gatherMask_.SetValue(1, GATHER_MASK_WORD);
        PipeBarrier<PIPE_ALL>(); // S(SetValue) → V(GatherMask 读掩码) 收尾（构造期一次性）
    }

    // 单任务 = q_idx（全 h）：载入 offsets/query（TBuf + PipeBarrier）→ 段内分块流水
    __aicore__ inline void ProcessTask(uint64_t qIdx) {
        int64_t cDim = static_cast<int64_t>(cDim_);
        int64_t h = static_cast<int64_t>(hHead_);

        auto offUb = offsetsBuf_.Get<int32_t>();
        DataCopyPad(offUb, offsetsGm_[static_cast<int64_t>(qIdx)], {1, 2 * sizeof(int32_t), 0, 0, 0},
            {true, 0, 0, 0});
        auto qUb = queryBuf_.Get<float>();
        DataCopyPad(qUb, qGm_[static_cast<int64_t>(qIdx) * cDim], {1, static_cast<uint32_t>(cDim * sizeof(float)),
                                                                   0, 0, 0},
            {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>(); // TBuf 裸载 → S/V 读前显式同步（禁裸读）
        int64_t start = static_cast<int64_t>(offUb.GetValue(0));
        int64_t end = static_cast<int64_t>(offUb.GetValue(1));
        // 段边界守卫（模板无关）：钳制到 [0, mTotal] 防 malformed offsets 越界；
        // 正常输入（offsets 单调连续覆盖 [0,M)）无影响；start==end 空段 → 循环体不执行
        if (start < 0) {
            start = 0;
        }
        if (end > static_cast<int64_t>(mTotal_)) {
            end = static_cast<int64_t>(mTotal_);
        }
        if (end < start) {
            end = start;
        }

        for (int64_t m0 = start; m0 < end; m0 += static_cast<int64_t>(chunk_)) {
            int64_t seg = end - m0;
            if (seg > static_cast<int64_t>(chunk_)) {
                seg = static_cast<int64_t>(chunk_);
            }

            // ---- index1 段块载入（TQue 内建 MTE2→V/S 同步）----
            auto idxUb = idx1Que_.AllocTensor<int32_t>();
            DataCopyPad(idxUb, index1Gm_[m0], {1, static_cast<uint32_t>(seg * sizeof(int32_t)), 0, 0, 0},
                {true, 0, 0, 0});
            idx1Que_.EnQue(idxUb);
            idxUb = idx1Que_.DeQue<int32_t>();

            // ---- k 行 gather（全宽 cDim 行，每 m 仅 1 次；随机索引读经 UB GetValue）----
            auto kUb = kBlockQue_.AllocTensor<float>();
            for (int64_t j = 0; j < seg; ++j) {
                int64_t kIdx = static_cast<int64_t>(idxUb.GetValue(j)); // UB 标量读
                DataCopyPad(kUb[static_cast<uint64_t>(j) * cDim_], kGm_[kIdx * cDim],
                    {1, static_cast<uint32_t>(cDim * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
            kBlockQue_.EnQue(kUb);
            kUb = kBlockQue_.DeQue<float>();

            // ---- V 计算：逐行 Mul(count=cDim，qUb 全宽行直接作操作数，无 BroadCast) ----
            auto prod = prodBuf_.Get<float>();
            for (int64_t j = 0; j < seg; ++j) {
                Mul(prod[static_cast<uint64_t>(j) * cDim_], kUb[static_cast<uint64_t>(j) * cDim_], qUb,
                    static_cast<uint32_t>(cDim)); // count=cDim ≥ 128 ✓
            }
            // ---- 逐行归约（repeat=1 循环，仓内唯一实证形态：v0 同款 + attention_step2_grad.cpp:234；
            //      多 repeat WholeReduceSum 的 srcRepStride<8 编码在本仓无先例且实测 507035 trap）
            //      → slot（和在第 0 元素）；归约 op/count 与 v0 逐位同 ----
            auto stage = resultQue_.AllocTensor<float>();
            for (int64_t j = 0; j < seg; ++j) {
                for (int64_t hh = 0; hh < h; ++hh) {
                    WholeReduceSum(stage[static_cast<uint64_t>(j * h + hh) * SLOT_FLOATS],
                        prod[static_cast<uint64_t>(j) * cDim_ + static_cast<uint64_t>(hh) * D],
                        static_cast<int32_t>(D), 1, 1, 1, 8);
                }
            }
            resultQue_.EnQue(stage);
            stage = resultQue_.DeQue<float>();
            PipeBarrier<PIPE_ALL>(); // V(reduce)→S/V 收尾同步（stage 读前显式同步；尾数 S 兜底路径依赖）

            // ---- attn 压缩出向（opt3 GatherMask 化，v2 S 循环 → V 整窗提取）----
            // 每 8 slot（64 float）一次 GatherMask 单 rep 调用（dot_prod_with_idx_grad.cpp:258 实证形态：
            // 单 rep 循环规避多 rep dst 非 32B 对齐 507035 陷阱；dst 每 rep 紧凑推进 8 float=32B 对齐）。
            // 位图 0x01010101：每 8 float 选第 0 元素；提取 = bit-exact 值传递，attn 与 v2 逐位一致。
            // h=8 时 total=seg*h 恒 8 倍数 → 全整窗；尾数（h≠8）保持 v2 S 循环兜底（守卫同族）。
            auto compact = compactBuf_.Get<float>();
            int64_t totalOut = seg * h;
            int64_t fullWins = totalOut / static_cast<int64_t>(GATHER_WINDOW / SLOT_FLOATS);
            uint64_t rsvdCnt = 0;
            for (int64_t w = 0; w < fullWins; ++w) {
                GatherMask(compact[static_cast<uint64_t>(w) * (GATHER_WINDOW / SLOT_FLOATS)],
                    stage[static_cast<uint64_t>(w) * GATHER_WINDOW], gatherMask_, false, 0,
                    GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            }
            for (int64_t r = fullWins * static_cast<int64_t>(GATHER_WINDOW / SLOT_FLOATS); r < totalOut; ++r) {                float v = stage[static_cast<uint64_t>(r) * SLOT_FLOATS].GetValue(0); // UB 标量读（尾数兜底）
                compact.SetValue(static_cast<uint64_t>(r), v); // UB 标量写（尾数兜底）
            }
            PipeBarrier<PIPE_ALL>(); // V(GatherMask 写 compact)→MTE3 同步
            DataCopyPad(attnGm_[m0 * h], compact,
                {1, static_cast<uint32_t>(seg * h * sizeof(float)), 0, 0, 0}); // 单突发：出 3 参形态
            resultQue_.FreeTensor(stage);
            kBlockQue_.FreeTensor(kUb);
            idx1Que_.FreeTensor(idxUb);
        }
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> qGm_, kGm_, attnGm_;
    GlobalTensor<int32_t> index1Gm_, offsetsGm_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> idx1Que_;    // index1 段块双缓冲
    TQue<TPosition::VECIN, DOUBLE_BUFFER> kBlockQue_;  // k 全宽行 gather 块 [chunk, cDim] 双缓冲
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> resultQue_; // attn 出向 32B slot 双缓冲（V→S 同步载体）
    TBuf<TPosition::VECCALC> offsetsBuf_, queryBuf_, prodBuf_;
    TBuf<TPosition::VECCALC> compactBuf_;              // opt2 attn 压缩出向 [chunk*h] 连续缓冲
    TBuf<TPosition::VECCALC> gatherMaskBuf_;           // opt3 GatherMask 位图（2 words）
    LocalTensor<uint32_t> gatherMask_;                 // opt3 位图缓存（构造期一次）
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, cDim_, chunk_;
};

extern "C" __global__ __aicore__ void attention_step1_v2(GM_ADDR q, GM_ADDR k, GM_ADDR index1,
    GM_ADDR index0_offsets, GM_ADDR attn, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    (void)workspace; // 本算子无用户 workspace（系统区由 host tiling 覆盖，入口签名保留）
    // D4：TilingKey 0=hdim16 / 1=hdim32 双模板分发；两分支守卫/结构逐字一致
    if (TILING_KEY_IS(0)) {
        AttentionStep1V2FwdKernel<16> kernel(&pipe, q, k, index1, index0_offsets, attn, tilingData);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        AttentionStep1V2FwdKernel<32> kernel(&pipe, q, k, index1, index0_offsets, attn, tilingData);
        kernel.Process();
    }
}
