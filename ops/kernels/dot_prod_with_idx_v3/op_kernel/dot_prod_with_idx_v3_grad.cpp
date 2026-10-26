/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * dot_prod_with_idx_v3_grad bwd kernel（Vector 类：四梯度散射累加；fwd 见 dot_prod_with_idx_v3.cpp）
 * 语义（零漂移基准 = 参考实现同构；头注全文见 fwd 文件）：
 *   bwd: grad_q[q_idx,hh,i]     += tq_scalar_i·g（UB 累加段末直写，非原子，D1）
 *        grad_k[k_idx,hh,i]     += tk_scalar_i·g（SetAtomicAdd+对齐 DataCopy d 块，bev 先例同款）
 *        grad_table_[qk][r_j,hh,i,j] += q/k[q_idx/k_idx,hh,i]·g（整行零填充原子 3d 块，D3 主路径 P0）
 * 文件拆分（修复轮拆分，照 v1 先例 dot_prod_with_idx_grad.cpp 分文件自持）：构建
 * 脚本（cmake/util/ascendc_impl_build.py write_adapt）按 op_file 逐 op 寻找
 * <op_file>.cpp——本文件名 = dot_prod_with_idx_v3_grad 即接入契约；op_host/tiling/aclnn 桥接零改动。
 * 本文件自持（v1 grad 先例同款）：无 fwd 符号依赖，kernel 常量均在类内。本 kernel 零匿名 namespace
 * 常量、零手工事件——队列事件承担全部跨管线同步。
 * R3 修复轮（507035/ADDR_MISALIGN 闭环，与 fwd 文件同批）：DataCopyPad 的 UB 端起始地址必须 32B
 * 对齐——原 idxQue 布局将 index_k 切片置于 idxBlk[3*b]（b=1 时偏移 12B）→ MTE2 指令级 ADDR_MISALIGN
 * （subErrType:4）。修复：index_k 固定槽位 kSlot_=RoundUp(3·chunkB,8)，缓冲区 +8 padding（v1 纪律）。
 *
 * opt1（CL-1 P0：bwd 标量管线主导 aiv_scalar_ratio 71.8-81.1%，profiling/baseline 实测）：
 *   tqh/tkh 的 S 标量提取（每 (m,hh) 4D 次 GetValue+SetValue，标量管线主靶点）→ 按模板 D 编译期分支：
 *   ① D=16（d3=48≤64 单 rep 窗口）：GatherMask 位图压缩抽取（v1 dot_prod_with_idx_grad.cpp GatherTJ
 *      生产先例逐位同款：MASK_J[j] 位图（bit k ⟺ k≡j mod 3）+ GatherMaskParams(1,1,8,0) 单 rep，
 *      kept=16=8 倍数——v1 上板二分实证的 select-count 8 倍数合法域）；三路对角和经 Axpy(dst,src,1.0f)
 *      归约（dst≠src 无原地），tqh_ 消费（Axpy accQ）后转作 k 侧 scratch（V 管线程序序保证，零新增
 *      缓冲）；每 (m,hh) S 操作数 4D+1 → 1（仅 g GetValue），6 GatherMask+4 Axpy 全 V 管线；
 *   ② D=32（d3=96>64 落 v1 实证 GatherMask 多 rep dst 非 32B 对齐 507035 禁区）：v0 S
 *      标量提取路径原样保留（单趟三元组和）；
 *   ③ 索引式 Gather(vgather) 路线本轮已实测否决：grad_q/grad_k NaN（读越槽未初始化 UB），grad_table
 *      全对——结合 dav_m300 GatherImplB32 vshrs(offset,2) 预缩放实证，c220 v1-vgather 偏移粒度为粗粒度
 *      （≥16B），无法表达 stride-3 元素抽取。
 *   UB 预算（B 变体终态）= bwd 78C+17d+2·chunkB·h+8·chunkB+24（rowQue 38C + outQue 2×19C + qRow/accQ 2C
 *   + pats/reps/tqh/tkh 17d）——op_host UbBudgetOk 已按 fwd/bwd 并集重推（W1 公式保留为 fwd 侧），
 *   UB_GATE_C_MAX 1050→550（防溢出保守收缩，bench/现实 workload C≤128 远在闸内）。同步纪律不变；
 *   单一路径：D16/D32 为模板编译期
 *   分支（D4 TilingKey 分发同构），merged 为既有运行时分支，尾块仅收缩 m 循环。
 *
 * opt2（第 2 轮：遗留② rowsT 链 + UB 流水提示；判型 = profiling/opt1 extract_table）：
 *   手段A（UB 流水）：移除 ComputeM per-(m,hh) 第二道 PipeBarrier<PIPE_ALL>（2 道/hh→1 道/hh）。
 *   D16：被保护复用（tqh/tkh/qRep/kRep）的读写全为 V 管线指令（GatherMask/Axpy/Muls/BroadCast/Mul
 *   同管线程序序自保证），屏障为纯开销；D32：S(hh+1) 提取对 V(hh-1) 读的 WAR 以 tqh/tkh 按 hh 奇偶
 *   乒乓双缓冲消除（+2D float UB，op_host UbBudgetOk bwd 判式 17d→19d），S(hh+1) 提取与 V(hh) 计算
 *   重叠执行。余下跨管线序：bar(S→V)（RAW：提取/g→V 消费；PIPE_ALL 语义兼 V(hh-1)→S(hh) 收尾序）
 *   + 既有队列事件（outQue DeQue 等 V 全完成保跨 m WAR）——零新增手工事件。
 *   手段B（遗留②）：非 merged rowsT 掩码乘链 12→8 V ops/hh：g 先原地折入 qRep_/kRep_（Muls in-place，
 *   v1 同函数 Muls(rowsT,rowsT,g) 先例）再逐 j 单次 Mul。位级论证：pat∈{0,1} → (q·g)·pat ≡ (q·pat)·g
 *   （pat=1 恒等；pat=0 双路 ±0 符号均 = sign(q)·sign(g)，|0-(-0)|=0 容差恒等）；grad_q 路径零触碰
 *   （位级 0.0 保持）。merged 分支不变（2 Muls 已最简）。
 *   硬约束遵守：D32 S 提取维持（GatherMask 多 rep 507035 + v1-vgather 粗粒度 ≥16B 双禁区）；
 *   c220 无标量 AtomicAdd（不引入）；UB_GATE_C_MAX=550 不变（重推后 C=550 双 d 分支仍 ≤46080）；
 *   fwd 零改动（对照组）。
 * opt3（第 3 轮/末轮：遗留递减成分裁决「继续挖」；判型 = profiling/opt2 extract_table——D32 bwd
 *   scalar% 84.9/88.9 唯一剩余瓶颈 = S 提取环 192 ops/(m,hh)）：
 *   手段C（D32 对角和抽取向量化 = 48/48 双窗单 rep GatherMask）：历史双禁区均不覆盖本形态——
 *   ① v1 实证禁区 = 「多 rep dst 非 32B 对齐 → 507035」：本路线每窗独立单 rep 调用（repeatTimes=1，
 *      与 D16 生产调用同形态），dst 偏移 0B/64B 全 32B 对齐、src 偏移 192B 倍数 32B 对齐；
 *   ② vgather 禁区（≥16B 粗粒度）不涉及（GatherMask 非 vgather）。
 *   每 (窗,j) kept=16（8 倍数合法域，v1 生产实证）；位图 48≡0 (mod 3) 两窗同相——BuildMask
 *   窗口常量化 kMaskBits=48（对 D16 输出数值恒等）；求和序 ((j0+j1)+j2) Axpy 链与 v2 标量 j 序逐位
 *   一致 → tqh/tkh 位级不变（grad_q 位级 0.0 保持）。per-(m,hh) D32：192 S ops → 12 GatherMask+
 *   4 Axpy 全 V 管线（S 仅余 g GetValue）；k 侧同构（Axpy(accQ) 消费 tqhC 后转 scratch，D16 先例
 *   同款）。UB 零新增（maskJ 缓冲 v2 起无条件分配）；op_host 零改动（UB_GATE_C_MAX=550 闸不变）；
 *   barrier/队列事件结构零改动；D16/D32 仍为编译期模板分支，无新
 *   运行时路径。fwd 零改动（对照组）——本轮继续维持。
 */
#include "kernel_operator.h"
using namespace AscendC;

// ============================ backward ============================
template <uint32_t D>
class DotProdWithIdxV3GradKernel {
  public:
    __aicore__ inline DotProdWithIdxV3GradKernel() = delete;
    __aicore__ inline ~DotProdWithIdxV3GradKernel() = default;

    __aicore__ inline DotProdWithIdxV3GradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR q, GM_ADDR indexQOffsets,
        GM_ADDR k, GM_ADDR indexK, GM_ADDR tableQ, GM_ADDR tableK, GM_ADDR relIdx, GM_ADDR gradQ, GM_ADDR gradK,
        GM_ADDR gradTableQ, GM_ADDR gradTableK, const DotProdWithIdxV3TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        InitTask(tiling);
        InitDims(tiling);
        InitGM(gradOut, q, indexQOffsets, k, indexK, tableQ, tableK, relIdx, gradQ, gradK, gradTableQ, gradTableK);
        InitBuffer(tiling);
        BuildRowPat();
    }

    __aicore__ inline void Process() {
        for (uint32_t u = taskStartIdx_; u < taskEndIdx_ && u < totalUnitNum_; ++u) {
            ProcessUnit(u);
        }
    }

  private:
    __aicore__ inline void InitTask(const DotProdWithIdxV3TilingData &tiling) {
        int32_t avgUnitNum = tiling.avgUnitNum;
        int32_t tailUnitNum = tiling.tailUnitNum;
        totalUnitNum_ = tiling.totalUnitNum;
        if (blkIdx_ < tailUnitNum) {
            taskStartIdx_ = blkIdx_ * (avgUnitNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgUnitNum + 1;
        } else {
            taskStartIdx_ = blkIdx_ * avgUnitNum + tailUnitNum;
            taskEndIdx_ = taskStartIdx_ + avgUnitNum;
        }
        if (taskEndIdx_ > totalUnitNum_) {
            taskEndIdx_ = totalUnitNum_;
        }
        if (taskStartIdx_ > taskEndIdx_) {
            taskStartIdx_ = taskEndIdx_;
        }
    }

    __aicore__ inline void InitDims(const DotProdWithIdxV3TilingData &tiling) {
        h_ = static_cast<uint32_t>(tiling.h);
        c_ = h_ * D;
        c3_ = 3 * c_;
        d3_ = 3 * D;
        chunkB_ = static_cast<uint32_t>(tiling.chunkB);
        // index_k 固定槽位（R3：UB 端 DataCopyPad 起址 32B 对齐——与 fwd 文件同批修复）
        kSlot_ = (3 * chunkB_ + 7) / 8 * 8;
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR q, GM_ADDR indexQOffsets, GM_ADDR k, GM_ADDR indexK,
        GM_ADDR tableQ, GM_ADDR tableK, GM_ADDR relIdx, GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradTableQ,
        GM_ADDR gradTableK) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        offsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indexQOffsets));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        indexKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indexK));
        tableQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tableQ));
        tableKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tableK));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(relIdx));
        gradQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradQ));
        gradKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradK));
        gradTableQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradTableQ));
        gradTableKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradTableK));
    }

    __aicore__ inline void InitBuffer(const DotProdWithIdxV3TilingData &tiling) {
        pipe_->InitBuffer(qRowBuf_, c_ * sizeof(float));
        pipe_->InitBuffer(accQBuf_, c_ * sizeof(float));           // grad_q 段内 UB 累加器（D1：d 稠密布局）
        pipe_->InitBuffer(offsBuf_, 8 * sizeof(int32_t));
        pipe_->InitBuffer(pat0Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(pat1Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(pat2Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(qRepBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(kRepBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(tqhBuf_, D * sizeof(float));             // v1-key2 同款 S 标量提取产物（D32）/ GM 抽取 dst（D16）
        pipe_->InitBuffer(tkhBuf_, D * sizeof(float));
        // opt2 手段A：tqh/tkh 乒乓第二槽（hh 奇偶交替；D32 跨 hh S/V WAR 消除，D16 同 V 管线冗余无害）
        pipe_->InitBuffer(tqh2Buf_, D * sizeof(float));
        pipe_->InitBuffer(tkh2Buf_, D * sizeof(float));
        // opt1：GatherMask 位图（仅 D16 消费；2 u32 = 64bit 窗口位图，v1 maskJ 同构）
        pipe_->InitBuffer(maskJ0Buf_, 2 * sizeof(uint32_t));
        pipe_->InitBuffer(maskJ1Buf_, 2 * sizeof(uint32_t));
        pipe_->InitBuffer(maskJ2Buf_, 2 * sizeof(uint32_t));
        // R3：idxQue index_k 槽位对齐化 + v1 纪律 +8 padding（fwd 文件同批；goQue/rowQue/outQue 本就 32B 倍数）
        pipe_->InitBuffer(idxQue_, 2, (kSlot_ + chunkB_ + 8) * sizeof(int32_t));
        pipe_->InitBuffer(goQue_, 2, tiling.chunkB * tiling.h * sizeof(float)); // grad_out 连续行块 b·h
        pipe_->InitBuffer(rowQue_, 2, (6 * c3_ + c_) * sizeof(float));
        // B 变体（warning③ A/B）：outT per-m 整行 [0,c)=kg + [c,19c)=表 6×c3（跨 h 合并原子块）
        pipe_->InitBuffer(outQue_, 2, (c_ + 6 * c3_) * sizeof(float));
        qRow_ = qRowBuf_.Get<float>();
        accQ_ = accQBuf_.Get<float>();
        offs_ = offsBuf_.Get<int32_t>();
        pat0_ = pat0Buf_.Get<float>();
        pat1_ = pat1Buf_.Get<float>();
        pat2_ = pat2Buf_.Get<float>();
        qRep_ = qRepBuf_.Get<float>();
        kRep_ = kRepBuf_.Get<float>();
        tqh_ = tqhBuf_.Get<float>();
        tkh_ = tkhBuf_.Get<float>();
        tqh2_ = tqh2Buf_.Get<float>();
        tkh2_ = tkh2Buf_.Get<float>();
        maskJ0_ = maskJ0Buf_.Get<uint32_t>();
        maskJ1_ = maskJ1Buf_.Get<uint32_t>();
        maskJ2_ = maskJ2Buf_.Get<uint32_t>();
        Duplicate(accQ_, 0.0f, c_); // 累加器清零（桥接侧 at::zeros 语义的 kernel 侧对应物）
    }

    __aicore__ inline void BuildRowPat() {
        Duplicate(pat0_, 0.0f, d3_);
        Duplicate(pat1_, 0.0f, d3_);
        Duplicate(pat2_, 0.0f, d3_);
        for (int32_t i = 0; i < static_cast<int32_t>(D); ++i) {
            pat0_.SetValue(3 * i + 0, 1.0f);
            pat1_.SetValue(3 * i + 1, 1.0f);
            pat2_.SetValue(3 * i + 2, 1.0f);
        }
        if constexpr (D == 16 || D == 32) {
            // opt1 D16 / opt3 扩展 D32：GatherMask 位图（48bit 窗口，双 D 位图恒等）
            BuildMask(0, maskJ0_);
            BuildMask(1, maskJ1_);
            BuildMask(2, maskJ2_);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 位图相位（v1 dot_prod_with_idx_grad.cpp BuildMask 数值修正版同构）：mask 位 k 置位 ⟺ k ≡ j (mod 3)
    // opt3：窗口常量化 kMaskBits=48——D16 d3=48 单窗（输出与 v2 逐位恒等）；D32 d3=96 拆 48/48
    // 双窗（48≡0 mod 3 两窗同相，位图复用），kept=16/窗 = 8 倍数合法域
    __aicore__ inline void BuildMask(int32_t j, LocalTensor<uint32_t> &mask) {
        constexpr int32_t kMaskWords = 2;  // 64bit 窗口位图
        constexpr int32_t kMaskBits = 48;  // 抽取窗口 = 48 元素（D16 单窗；D32 双窗各半）
        for (int32_t w = 0; w < kMaskWords; ++w) {
            int32_t bitLo = w * 32;
            uint32_t word = 0;
            if (bitLo < kMaskBits) {
                int32_t phase = (j + 3 - (2 * w) % 3) % 3; // 字内相对相位（(32w) mod 3 = (2w) mod 3）
                uint32_t keep = (kMaskBits - bitLo >= 32) ? 0xFFFFFFFFu : ((1u << (kMaskBits - bitLo)) - 1u);
                constexpr uint32_t kMaskJ[3] = {0x49249249u, 0x92492492u, 0x24924924u};
                word = kMaskJ[phase] & keep;
            }
            mask.SetValue(w, word);
        }
    }

    __aicore__ inline bool LoadSegment(uint32_t u, int32_t &start, int32_t &end) {
        DataCopyPad(offs_, offsetsGm_[u], {1, 2 * sizeof(int32_t), 0, 0, 0}, {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        start = offs_.GetValue(0);
        end = offs_.GetValue(1);
        return start < end; // 空段：不写 grad_q 行（桥接 zeros 兜底，对齐 CUDA L316 守卫跳过）
    }

    __aicore__ inline void PrefetchRow(int32_t m, uint32_t kIdx, uint32_t r1, uint32_t r2, uint32_t r3) {
        LocalTensor<float> rowBlk = rowQue_.AllocTensor<float>();
        DataCopy(rowBlk[0], tableQGm_[static_cast<uint64_t>(r1) * c3_], c3_);
        DataCopy(rowBlk[c3_], tableQGm_[static_cast<uint64_t>(r2) * c3_], c3_);
        DataCopy(rowBlk[2 * c3_], tableQGm_[static_cast<uint64_t>(r3) * c3_], c3_);
        DataCopy(rowBlk[3 * c3_], tableKGm_[static_cast<uint64_t>(r1) * c3_], c3_);
        DataCopy(rowBlk[4 * c3_], tableKGm_[static_cast<uint64_t>(r2) * c3_], c3_);
        DataCopy(rowBlk[5 * c3_], tableKGm_[static_cast<uint64_t>(r3) * c3_], c3_);
        DataCopy(rowBlk[6 * c3_], kGm_[static_cast<uint64_t>(kIdx) * c_], c_);
        rowQue_.EnQue(rowBlk);
    }

    // tqh/tkh 的 head-hh 切片基址（供抽取与 V 消费共用）
    __aicore__ inline void HeadSlices(LocalTensor<float> rowBlk, uint32_t hh, LocalTensor<float> (&tq)[3],
        LocalTensor<float> (&tk)[3], LocalTensor<float> &kRow) const {
        int32_t hh3Off = static_cast<int32_t>(hh * d3_);
        tq[0] = rowBlk[hh3Off];
        tq[1] = rowBlk[c3_ + hh3Off];
        tq[2] = rowBlk[2 * c3_ + hh3Off];
        tk[0] = rowBlk[3 * c3_ + hh3Off];
        tk[1] = rowBlk[4 * c3_ + hh3Off];
        tk[2] = rowBlk[5 * c3_ + hh3Off];
        kRow = rowBlk[6 * c3_ + static_cast<int32_t>(hh * D)];
    }

    __aicore__ inline void ProcessUnit(uint32_t u) {
        int32_t start = 0;
        int32_t end = 0;
        if (!LoadSegment(u, start, end)) {
            return; // 空段：accQ 保持零 → 不写 grad_q 行（桥接 zeros 语义一致）
        }
        DataCopy(qRow_, qGm_[static_cast<uint64_t>(u) * c_], c_);
        PipeBarrier<PIPE_ALL>();
        for (int32_t m0 = start; m0 < end; m0 += static_cast<int32_t>(chunkB_)) {
            int32_t b = (end - m0 < static_cast<int32_t>(chunkB_)) ? (end - m0) : static_cast<int32_t>(chunkB_);
            LocalTensor<int32_t> idxBlk = idxQue_.AllocTensor<int32_t>();
            DataCopyPad(idxBlk[0], relIdxGm_[3 * static_cast<int64_t>(m0)],
                {1, static_cast<uint32_t>(3 * b * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
            DataCopyPad(idxBlk[kSlot_], indexKGm_[m0], // R3：固定对齐槽位（原 idxBlk[3*b] 12B 错位 = trap 根因）
                {1, static_cast<uint32_t>(b * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
            idxQue_.EnQue(idxBlk);
            idxBlk = idxQue_.DeQue<int32_t>();
            // grad_out 连续行块（一次 pad 载 b 行，h 连续）
            LocalTensor<float> goBlk = goQue_.AllocTensor<float>();
            DataCopyPad(goBlk, gradOutGm_[static_cast<int64_t>(m0) * h_],
                {1, static_cast<uint32_t>(b * h_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            goQue_.EnQue(goBlk);
            goBlk = goQue_.DeQue<float>(); // MTE2 → S
            uint32_t kIdx[16];
            uint32_t r1[16];
            uint32_t r2[16];
            uint32_t r3[16];
            uint32_t kR1[16];
            uint32_t kR2[16];
            uint32_t kR3[16];
            for (int32_t t = 0; t < b; ++t) {
                kIdx[t] = idxBlk.GetValue(kSlot_ + t); // R3：index_k 固定槽位
                r1[t] = idxBlk.GetValue(3 * t + 0);
                r2[t] = idxBlk.GetValue(3 * t + 1);
                r3[t] = idxBlk.GetValue(3 * t + 2);
                kR1[t] = r1[t];
                kR2[t] = r2[t];
                kR3[t] = r3[t];
            }
            PrefetchRow(m0, kIdx[0], r1[0], r2[0], r3[0]);
            for (int32_t t = 0; t < b; ++t) {
                LocalTensor<float> rowBlk = rowQue_.DeQue<float>();
                if (t + 1 < b) {
                    PrefetchRow(m0 + t + 1, kIdx[t + 1], r1[t + 1], r2[t + 1], r3[t + 1]); // MTE2(t+1) ‖ 计算(t)
                }
                // B 变体：per-m 整行 outT（跨 h 合并原子块）——alloc 前置，ComputeM 仅 V 写切片
                LocalTensor<float> outM = outQue_.AllocTensor<float>();
                ComputeM(t, rowBlk, goBlk, outM, m0 + t, kIdx[t], r1[t], r2[t], r3[t]);
                rowQue_.FreeTensor(rowBlk);
                // per-m 整行原子写（MTE3 op 7h/m → 7/m，warning③ A/B；merged 三 j 同 GM 行满行写）
                bool merged = (kR1[t] == kR2[t]) && (kR2[t] == kR3[t]);
                outM = outQue_.DeQue<float>(); // V → MTE3（EnQue 在 ComputeM 尾，单次）
                SetAtomicAdd<float>();
                DataCopy(gradKGm_[static_cast<uint64_t>(kIdx[t]) * c_], outM[0], c_);
                if (merged) {
                    DataCopy(gradTableQGm_[static_cast<uint64_t>(kR1[t]) * c3_], outM[c_], c3_);
                    DataCopy(gradTableKGm_[static_cast<uint64_t>(kR1[t]) * c3_], outM[c_ + 3 * c3_], c3_);
                } else {
                    DataCopy(gradTableQGm_[static_cast<uint64_t>(kR1[t]) * c3_], outM[c_], c3_);
                    DataCopy(gradTableQGm_[static_cast<uint64_t>(kR2[t]) * c3_], outM[c_ + c3_], c3_);
                    DataCopy(gradTableQGm_[static_cast<uint64_t>(kR3[t]) * c3_], outM[c_ + 2 * c3_], c3_);
                    DataCopy(gradTableKGm_[static_cast<uint64_t>(kR1[t]) * c3_], outM[c_ + 3 * c3_], c3_);
                    DataCopy(gradTableKGm_[static_cast<uint64_t>(kR2[t]) * c3_], outM[c_ + 4 * c3_], c3_);
                    DataCopy(gradTableKGm_[static_cast<uint64_t>(kR3[t]) * c3_], outM[c_ + 5 * c3_], c3_);
                }
                SetAtomicNone();
                outQue_.FreeTensor(outM);
            }
            idxQue_.FreeTensor(idxBlk);
            goQue_.FreeTensor(goBlk);
        }
        PipeBarrier<PIPE_ALL>(); // V(accQ 累加) → MTE3 硬序
        DataCopy(gradQGm_[static_cast<uint64_t>(u) * c_], accQ_, c_);
        PipeBarrier<PIPE_ALL>(); // MTE3 读完成 → V 覆写 accQ 安全（v1 EVT_M3S 同粒度硬序）
        Duplicate(accQ_, 0.0f, c_); // 复用清零
    }

    // 单 m 全 h 头四梯度（B 变体：V 写 per-m 整行切片，原子写移至调用方 m 尾；抽取→PipeBarrier→V 同 v0）
    __aicore__ inline void ComputeM(int32_t t, LocalTensor<float> rowBlk, LocalTensor<float> goBlk,
        LocalTensor<float> outM, int32_t m, uint32_t kIdx, uint32_t r1, uint32_t r2, uint32_t r3) {
        (void)t;
        (void)m;
        (void)kIdx;
        (void)r1;
        (void)r2;
        (void)r3;
        bool merged = (r1 == r2) && (r2 == r3);
        uint32_t bcDstS[2] = {D, 3};
        uint32_t bcSrcS[2] = {D, 1};
        LocalTensor<float> kgRow = outM[0];
        LocalTensor<float> rowsT = outM[c_];
        for (uint32_t hh = 0; hh < h_; ++hh) {
            LocalTensor<float> tq[3];
            LocalTensor<float> tk[3];
            LocalTensor<float> kRow;
            HeadSlices(rowBlk, hh, tq, tk, kRow);
            float g = goBlk.GetValue(t * h_ + hh); // 本 m 的第 hh 个梯度（S 读）
            // opt2 手段A：tqh/tkh 按 hh 奇偶乒乓（D32 S 提取 ‖ V 计算跨 hh 重叠的 WAR 消除）
            LocalTensor<float> tqhC = (hh & 1u) ? tqh2_ : tqh_;
            LocalTensor<float> tkhC = (hh & 1u) ? tkh2_ : tkh_;
            // ---- 对角和抽取（tqh[i]=Σ_j tq_j[3i+j]，tkh 同构）----
            if constexpr (D == 16) {
                // opt1 D16：GatherMask 位图抽取（v1 GatherTJ 单 rep 先例同款）+ Axpy 归约（全 V 管线，
                // dst≠src 无原地）；tqh_ 经 Axpy(accQ) 消费后转作 k 侧 scratch（V 程序序，零新增缓冲）
                uint64_t rsvdCnt = 0;
                GatherMask(tqhC, tq[0], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tkhC, tq[1], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tqhC, tkhC, 1.0f, D);
                GatherMask(tkhC, tq[2], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tqhC, tkhC, 1.0f, D);
            } else {
                // opt3 手段C：D32 q 侧 48/48 双窗单 rep GatherMask（win0→[0,16)/win1→[16,32)，dst
                // 0B/64B 32B 对齐；求和序 ((j0+j1)+j2) 与 v2 标量 j 序逐位一致）；tkhC 作 j1/j2 scratch
                //（D16 先例同款）
                uint64_t rsvdCnt = 0;
                GatherMask(tqhC, tq[0], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tqhC[16], tq[0][48], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tkhC, tq[1], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tkhC[16], tq[1][48], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tqhC, tkhC, 1.0f, D);
                GatherMask(tkhC, tq[2], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tkhC[16], tq[2][48], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tqhC, tkhC, 1.0f, D);
            }
            // 本轮唯一 per-(m,hh) 硬序（v1 为两道，第二道已移除）：S(g/提取)→V(hh) RAW 放行 + 
            // V(hh-1)→S(hh) WAR 收尾（PIPE_ALL 双向；D16 的 WAR 侧本由同 V 管线程序序承担，冗余无害）
            PipeBarrier<PIPE_ALL>();
            // ---- ① grad_q：UB 段内累加（Axpy = acc += g·tqh，v0 先例；单核串行确定序）----
            Axpy(accQ_[static_cast<int32_t>(hh * D)], tqhC, g, D);
            if constexpr (D == 16) {
                // k 侧对角和（tkh_ ← tk0；tqh_ 转 scratch 承 tk1/tk2，Axpy(accQ) 已消费 tqh_）
                uint64_t rsvdCnt = 0;
                GatherMask(tkhC, tk[0], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tqhC, tk[1], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tkhC, tqhC, 1.0f, D);
                GatherMask(tqhC, tk[2], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tkhC, tqhC, 1.0f, D);
            } else {
                // opt3 手段C：D32 k 侧同构 48/48 双窗（tqhC 转 scratch，Axpy(accQ) 已消费）
                uint64_t rsvdCnt = 0;
                GatherMask(tkhC, tk[0], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tkhC[16], tk[0][48], maskJ0_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tqhC, tk[1], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tqhC[16], tk[1][48], maskJ1_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tkhC, tqhC, 1.0f, D);
                GatherMask(tqhC, tk[2], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                GatherMask(tqhC[16], tk[2][48], maskJ2_, false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                Axpy(tkhC, tqhC, 1.0f, D);
            }
            // ---- ② grad_k：kg 行切片 = tkh·g（m 尾单次 c 块原子写）----
            Muls(kgRow[static_cast<int32_t>(hh * D)], tkhC, g, D);
            // ---- ③④ 表梯度：整行零填充原子块的 per-hh 切片（qRep/kRep 展开 → rowPat_j 掩码 → g 缩放）----
            BroadCast<float, 2, 1>(qRep_, qRow_[static_cast<int32_t>(hh * D)], bcDstS, bcSrcS);
            BroadCast<float, 2, 1>(kRep_, kRow, bcDstS, bcSrcS);
            if (merged) {
                // 三 j 同 GM 行：满行 go·qRep（各 hh 切片拼成整行，m 尾单次原子写，v1 merged 先例）
                Muls(rowsT[static_cast<int32_t>(hh * d3_)], qRep_, g, d3_);
                Muls(rowsT[3 * c3_ + static_cast<int32_t>(hh * d3_)], kRep_, g, d3_);
            } else {
                // opt2 手段B：g 先原地折入 qRep_/kRep_（(q·g)·pat ≡ (q·pat)·g，pat∈{0,1} 位级恒等，
                // 零元素 ±0 符号双路一致），掩码乘链 12→8 V ops/hh（遗留②）
                Muls(qRep_, qRep_, g, d3_);
                Muls(kRep_, kRep_, g, d3_);
                for (int32_t j = 0; j < 3; ++j) {
                    LocalTensor<float> patJ = (j == 0) ? pat0_ : ((j == 1) ? pat1_ : pat2_);
                    Mul(rowsT[static_cast<int32_t>(j * c3_ + hh * d3_)], qRep_, patJ, d3_);
                    Mul(rowsT[static_cast<int32_t>((3 + j) * c3_ + hh * d3_)], kRep_, patJ, d3_);
                }
            }
            // opt2 手段A：v1 此处第二道 PipeBarrier<PIPE_ALL> 已移除——D16 被保护复用（tqh/tkh/qRep/
            // kRep）全为同 V 管线程序序；D32 的 S(hh+1) 写乒乓另一槽与 V(hh) 读无交叠，V(hh-1)→S(hh+1)
            // WAR 由上方 bar 的 PIPE_ALL 收尾语义承担；跨 m WAR 由 outQue DeQue（等 V 全完成）承担
        }
        outQue_.EnQue(outM); // V 写完 → MTE3 放行（全 kernel 唯一 EnQue 点）
    }

    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, qGm_, kGm_, tableQGm_, tableKGm_, gradQGm_, gradKGm_, gradTableQGm_, gradTableKGm_;
    GlobalTensor<int32_t> offsetsGm_, indexKGm_, relIdxGm_;

    TBuf<TPosition::VECCALC> qRowBuf_, accQBuf_, offsBuf_, pat0Buf_, pat1Buf_, pat2Buf_;
    TBuf<TPosition::VECCALC> qRepBuf_, kRepBuf_, tqhBuf_, tkhBuf_, tqh2Buf_, tkh2Buf_;
    TBuf<TPosition::VECCALC> maskJ0Buf_, maskJ1Buf_, maskJ2Buf_;
    LocalTensor<float> qRow_, accQ_, pat0_, pat1_, pat2_, qRep_, kRep_, tqh_, tkh_, tqh2_, tkh2_;
    LocalTensor<int32_t> offs_;
    LocalTensor<uint32_t> maskJ0_, maskJ1_, maskJ2_;
    TQue<TPosition::VECIN, 2> idxQue_, goQue_, rowQue_;
    TQue<TPosition::VECOUT, 2> outQue_;

    uint32_t taskStartIdx_ = 0, taskEndIdx_ = 0, totalUnitNum_ = 0;
    uint32_t h_ = 0, c_ = 0, c3_ = 0, d3_ = 0, chunkB_ = 16, kSlot_ = 48;
};

// bwd 入口（fwd/grad 分文件 = 修复轮拆分约定）
// TilingKey 分发（D4 模板特化 <16>/<32>）：key0=D16 / key1=D32；⛔ 无尾裸 else（grouping.cpp:262 机制注记）
extern "C" __global__ __aicore__ void dot_prod_with_idx_v3_grad(GM_ADDR grad_out, GM_ADDR q, GM_ADDR index_q_offsets,
    GM_ADDR k, GM_ADDR index_k, GM_ADDR table_q, GM_ADDR table_k, GM_ADDR rel_idx, GM_ADDR grad_q, GM_ADDR grad_k,
    GM_ADDR grad_table_q, GM_ADDR grad_table_k, GM_ADDR workspace, GM_ADDR tiling) {
    if (g_coreType == AIC) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        DotProdWithIdxV3GradKernel<16> kernel(&pipe, grad_out, q, index_q_offsets, k, index_k, table_q, table_k,
            rel_idx, grad_q, grad_k, grad_table_q, grad_table_k, tilingData);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        DotProdWithIdxV3GradKernel<32> kernel(&pipe, grad_out, q, index_q_offsets, k, index_k, table_q, table_k,
            rel_idx, grad_q, grad_k, grad_table_q, grad_table_k, tilingData);
        kernel.Process();
    }
}
