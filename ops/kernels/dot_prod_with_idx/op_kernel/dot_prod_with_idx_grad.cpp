/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * dot_prod_with_idx_grad bwd kernel（Vector 类：gather + 乘 + 双散射原子写）
 * 语义（零漂移基准 = shared/operator_spec.yaml:38-41）：
 *   grad_q[index[m], h, c]      += grad_out[m, h] · table[rel_idx[m, j], h, c, j]
 *   grad_table[r_j, h, c, j]    += grad_out[m, h] · q[index[m], h, c]      （r_j = rel_idx[m, j]）
 * grad_table 构造式（S1-c 修复基准）：gTab_row = go · q_rep_j · e_j（qRep BroadCast 零扩展布置，
 * e_j 通道指示向量）→ gTab_row[3c+j]=go·q[c]、其余通道 +0 恒等；⛔ tLocal/table 不进构造式。
 * T8 opt1（C1 读侧行块缓存）与 T9 opt2（C2 写侧 j 融合）原样保留。
 * T10 opt3（C4 h 维批量融合，bwd 专属）：任务空间 M*h → M（task = m，单任务处理单 m 全 h 头）——
 * ① 标量管线开销（go 载入/索引 GetValue/事件对/缓存管理/任务调度）按 h× 摊薄（v2 契约 S3 bwd
 *   scal_ratio=0.762 主靶）；② go 行单 m 单次连续 h 元素载入（v2 每头 1 标量载入）；
 * ③ key2（hdim3>64）t_j 提取单趟化：逐 j 三趟 SetValue（3×hdim 次 S 写 + 3 对 S_V/V_S）→ 单趟
 *   S 内三元组和 tJ[c]=t_0[3c]+t_1[3c+1]+t_2[3c+2]（hdim 次 GetValue×3+SetValue×1，事件对 6→2/头；
 *   求和次序变 → operator_spec determinism 容差覆盖）；key0 GatherTJ 路径与 v2 逐位同序保留；
 * ④ grad_q/grad_table 连续块原子写快速路径（hdim%8==0 时 UB 行距=GM 行距）：grad_q 每 m 1 次连续
 *   h·hdim pad 写（v2 h 次）、grad_table merged 每 m 1 次连续 h·hdim3（v2 h 次）/ 非 merged 每 m 3 次
 *   （v2 3h 次）；hdim%8≠0（TC8 pad 路径）回退逐头写，两路径守卫逐项一致 [OD-63]。
 * 硬约束：OD-8 / OD-15 / OD-23 / OD-27 / OD-34 / OD-36 / OD-63 同 fwd kernel 头注。
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr int32_t GATHER_CHUNK = 64;
constexpr int32_t MASK_WORDS_PER_CHUNK = 2;
constexpr uint32_t MASK_J0 = 0x49249249u;
constexpr uint32_t MASK_J1 = 0x92492492u;
constexpr uint32_t MASK_J2 = 0x24924924u;
constexpr uint32_t MASK_J[3] = {MASK_J0, MASK_J1, MASK_J2};
// 固定事件 ID（禁 FetchEventID 手工流水线，OD-36）：全 S 链自配对序列化（v2 终版同步设计原样沿用）
constexpr int32_t EVT_M2S = 0;   // MTE2_S：MTE2 载入完成 → S 流水读取可见（GetValue/再发 V 前必经）
constexpr int32_t EVT_SV = 1;    // S_V：S 侧就绪 → V 流水消费可见（行数据/掩码/e_j/tJ）
constexpr int32_t EVT_VS = 2;    // V_S：V 计算完成 → S 流水可见（V 写缓冲供 MTE3 读取前）
constexpr int32_t EVT_SM3 = 3;   // S_MTE3：S 写完成 → MTE3 读取可见（dq/gTab 标量路径）
constexpr int32_t EVT_M3S = 4;   // MTE3_S：MTE3 读完成 → S 流水可见（下一任务覆写行缓冲前）
} // namespace

class DotProdWithIdxGradKernel {
  public:
    __aicore__ inline DotProdWithIdxGradKernel() = delete;
    __aicore__ inline ~DotProdWithIdxGradKernel() = default;

    __aicore__ inline DotProdWithIdxGradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR q, GM_ADDR index, GM_ADDR table,
        GM_ADDR rel_idx, GM_ADDR gradQ, GM_ADDR gradTable, const DotProdWithIdxTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        InitTask(tiling);
        InitDims(tiling);
        InitGM(gradOut, q, index, table, rel_idx, gradQ, gradTable);
        InitBuffer(tiling);
        BuildPatterns();
    }

  private:
    __aicore__ inline void InitTask(const DotProdWithIdxTilingData &tiling) {
        int32_t avgTaskNum = tiling.avgTaskNum;
        int32_t tailTaskNum = tiling.tailTaskNum;
        totalTaskNum_ = tiling.totalTaskNum;
        if (blkIdx_ < tailTaskNum) {
            taskStartIdx_ = blkIdx_ * (avgTaskNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgTaskNum + 1;
        } else {
            taskStartIdx_ = blkIdx_ * avgTaskNum + tailTaskNum;
            taskEndIdx_ = taskStartIdx_ + avgTaskNum;
        }
        if (taskEndIdx_ > totalTaskNum_) {
            taskEndIdx_ = totalTaskNum_;
        }
        if (taskStartIdx_ > taskEndIdx_) {
            taskStartIdx_ = taskEndIdx_;
        }
        curMStart_ = 0;
        curMEnd_ = 0;
        idxLoaded_ = false;
    }

    __aicore__ inline void InitDims(const DotProdWithIdxTilingData &tiling) {
        n_ = tiling.n;
        m_ = tiling.m;
        h_ = tiling.h;
        hdim_ = tiling.hdim;
        hdim3_ = 3 * hdim_;
        hHdim_ = h_ * hdim_;
        hHdim3_ = h_ * hdim3_;
        alignH_ = AlignUp(hdim_, B32_DATA_NUM_PER_BLOCK);
        align3H_ = AlignUp(hdim3_, B32_DATA_NUM_PER_BLOCK);
        align64H3_ = (hdim3_ + 63) / 64 * 64;
        gatherReps_ = align64H3_ / 64;
        // 修复轮 3：mask 按 rep 配对扩展（maskWords ≥ 2*gatherReps，尾 rep 窗口越界防护）
        maskWords_ = 2 * gatherReps_;
        idxChunkM_ = tiling.idxChunkM;
        // [T10 opt3 C4] 任务空间 task = m：单核 m 段上界 = task 区间本身（v2 为 /h 解码）
        mEndM_ = taskEndIdx_ > taskStartIdx_ ? taskEndIdx_ - 1 : 0;
        // [T10 opt3] 连续块原子写快速路径判据：UB 行距 == GM 行距（hdim%8==0）时 (h,hdim)/(h,hdim3)
        // UB 块与 GM 块逐位同构，可单次 pad 写；否则回退逐头写（两路径守卫一致 [OD-63]）
        packedW_ = (alignH_ == hdim_) && (align3H_ == hdim3_);
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR q, GM_ADDR index, GM_ADDR table, GM_ADDR rel_idx,
        GM_ADDR gradQ, GM_ADDR gradTable) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
        tableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rel_idx));
        gradQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradQ));
        gradTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradTable));
    }

    __aicore__ inline void InitBuffer(const DotProdWithIdxTilingData &tiling) {
        // TBuf 持有者与 LocalTensor 异名（T4 Fault#1 缺陷②③修复：X = XHolder_.Get<T>() 唯一正确取用式）
        pipe_->InitBuffer(idxBufHolder_, (tiling.idxChunkM + 8) * sizeof(int32_t));
        pipe_->InitBuffer(relBufHolder_, (3 * tiling.idxChunkM + 8) * sizeof(int32_t));
        // [T8 opt1 C1 / T9 opt2 C2] 行块缓存（q keyed rIdx / table 3 槽 keyed rJ）；
        // [T10 opt3] go 行缓冲（h 元素）/ dq (h,alignH) / gTab0/1/2 (h,align3H)（单任务全 h 头批量构造）
        pipe_->InitBuffer(qBlkBuf_, static_cast<uint32_t>((h_ * alignH_ + 8) * sizeof(float)));
        pipe_->InitBuffer(tBlkBuf_, static_cast<uint32_t>((3 * h_ * align64H3_ + 24) * sizeof(float)));
        pipe_->InitBuffer(goLocalBuf_, (h_ + 8) * sizeof(float));
        pipe_->InitBuffer(tJBuf_, (alignH_ + 8) * sizeof(float));
        pipe_->InitBuffer(dqBuf_, static_cast<uint32_t>((h_ * alignH_ + 8) * sizeof(float)));
        pipe_->InitBuffer(qRepBuf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(goEjBuf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(gTab0Buf_, static_cast<uint32_t>((h_ * align3H_ + 8) * sizeof(float)));
        pipe_->InitBuffer(gTab1Buf_, static_cast<uint32_t>((h_ * align3H_ + 8) * sizeof(float)));
        pipe_->InitBuffer(gTab2Buf_, static_cast<uint32_t>((h_ * align3H_ + 8) * sizeof(float)));
        pipe_->InitBuffer(ej0Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(ej1Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(ej2Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(maskJ0Buf_, maskWords_ * sizeof(uint32_t));
        pipe_->InitBuffer(maskJ1Buf_, maskWords_ * sizeof(uint32_t));
        pipe_->InitBuffer(maskJ2Buf_, maskWords_ * sizeof(uint32_t));

        idxBuf_ = idxBufHolder_.Get<int32_t>();
        relBuf_ = relBufHolder_.Get<int32_t>();
        qBlk_ = qBlkBuf_.Get<float>();
        tBlk_ = tBlkBuf_.Get<float>();
        goLocal_ = goLocalBuf_.Get<float>();
        tJLocal_ = tJBuf_.Get<float>();
        dqLocal_ = dqBuf_.Get<float>();
        qRepLocal_ = qRepBuf_.Get<float>();
        goEjLocal_ = goEjBuf_.Get<float>();
        gTab0Local_ = gTab0Buf_.Get<float>();
        gTab1Local_ = gTab1Buf_.Get<float>();
        gTab2Local_ = gTab2Buf_.Get<float>();
        ej0_ = ej0Buf_.Get<float>();
        ej1_ = ej1Buf_.Get<float>();
        ej2_ = ej2Buf_.Get<float>();
        maskJ0_ = maskJ0Buf_.Get<uint32_t>();
        maskJ1_ = maskJ1Buf_.Get<uint32_t>();
        maskJ2_ = maskJ2Buf_.Get<uint32_t>();

        Duplicate(goLocal_, 0.0f, h_ + 8);
        Duplicate(tJLocal_, 0.0f, alignH_ + 8);
        Duplicate(dqLocal_, 0.0f, h_ * alignH_ + 8);
        Duplicate(qRepLocal_, 0.0f, align3H_ + 8);
        Duplicate(goEjLocal_, 0.0f, align3H_ + 8);
        Duplicate(gTab0Local_, 0.0f, h_ * align3H_ + 8);
        Duplicate(gTab1Local_, 0.0f, h_ * align3H_ + 8);
        Duplicate(gTab2Local_, 0.0f, h_ * align3H_ + 8);
        Duplicate(ej0_, 0.0f, align3H_ + 8);
        Duplicate(ej1_, 0.0f, align3H_ + 8);
        Duplicate(ej2_, 0.0f, align3H_ + 8);
    }

    // 核级一次构造：位图掩码（S SetValue，key0 GatherTJ 路径用）+ 通道指示向量 e_j
    __aicore__ inline void BuildPatterns() {
        BuildMask(0, maskJ0_);
        BuildMask(1, maskJ1_);
        BuildMask(2, maskJ2_);
        BuildEj(0, ej0_);
        BuildEj(1, ej1_);
        BuildEj(2, ej2_);
        PipeBarrier<PIPE_ALL>(); // S/V 构造收尾（OD-23）
        SetFlag<HardEvent::S_V>(EVT_SV); // S 写 → V 读方向事件（掩码/e_j 由 S SetValue 构造）
        WaitFlag<HardEvent::S_V>(EVT_SV);
    }

    // 修复轮 3 数值修正（v2 原样保留）：位图相位逐字漂移防护——mask 位 k 置位 ⟺ k ≡ j (mod 3)
    __aicore__ inline void BuildMask(int32_t j, LocalTensor<uint32_t> &mask) {
        for (int32_t w = 0; w < maskWords_; ++w) {
            int32_t bitLo = w * 32;
            uint32_t word = 0;
            if (bitLo < hdim3_) {
                int32_t phase = (j + 3 - (2 * w) % 3) % 3; // 字内相对相位（(32w) mod 3 = (2w) mod 3）
                uint32_t keep = (hdim3_ - bitLo >= 32) ? 0xFFFFFFFFu : ((1u << (hdim3_ - bitLo)) - 1u);
                word = MASK_J[phase] & keep;
            }
            mask.SetValue(w, word);
        }
    }

    __aicore__ inline void BuildEj(int32_t j, LocalTensor<float> &ej) {
        // ej[k] = (k ≡ j mod 3) ? 1.0f : 0.0f（核级一次，hdim 次 S 写摊销）
        for (int32_t c = 0; c < hdim_; ++c) {
            ej.SetValue(3 * c + j, 1.0f);
        }
    }

    __aicore__ inline void EnsureIndexChunk(uint32_t m) {
        if (idxLoaded_ && m >= curMStart_ && m < curMEnd_) {
            return;
        }
        uint32_t chunkLo = (m / idxChunkM_) * idxChunkM_;
        uint32_t chunkHi = (mEndM_ + 1 < chunkLo + idxChunkM_) ? (mEndM_ + 1) : (chunkLo + idxChunkM_);
        if (chunkHi <= chunkLo) {
            return;
        }
        // 同步设计（修复轮 3 沿用）：MTE2_S 方向事件对保证 S 流水 GetValue 可见
        DataCopyPad(idxBuf_, indexGm_[chunkLo], {1, uint32_t((chunkHi - chunkLo) * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(relBuf_, relIdxGm_[3 * static_cast<uint64_t>(chunkLo)],
            {1, uint32_t((chunkHi - chunkLo) * 3 * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVT_M2S);
        WaitFlag<HardEvent::MTE2_S>(EVT_M2S);
        PipeBarrier<PIPE_ALL>(); // MTE2 载入收尾（OD-23）
        curMStart_ = chunkLo;
        curMEnd_ = chunkHi;
        idxLoaded_ = true;
    }

    // [T8 opt1 C1 / T9 opt2 C2] q 行块缓存确保：miss 才发 h 行 DataCopyPad，hit 全跳过；同步由调用方
    // 合流事件对统一保证。ProcessTask/ProcessTaskScalar 共用本 helper，守卫逐路径一致 [OD-63]。
    __aicore__ inline void EnsureQBlock(uint32_t rIdx, bool &qMiss) {
        qMiss = !qCached_ || qCachedIdx_ != rIdx;
        if (qMiss) {
            for (uint32_t r = 0; r < h_; ++r) {
                DataCopyPad(qBlk_[static_cast<int32_t>(r * alignH_)],
                    qGm_[static_cast<uint64_t>(rIdx) * hHdim_ + static_cast<uint64_t>(r) * hdim_],
                    {1, uint32_t(hdim_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
            qCached_ = true;
            qCachedIdx_ = rIdx;
        }
    }

    // [T9 opt2 C2] table 行块缓存确保（j 槽位独立 keyed rJ）；[T10 opt3] merged 组态调用方仅载槽 0 并别名复用
    __aicore__ inline void EnsureTBlock(int32_t j, uint32_t rJ, bool &tMiss) {
        int32_t slotBase = j * static_cast<int32_t>(h_ * align64H3_ + 8);
        tMiss = !tCached_[j] || tCachedJ_[j] != rJ;
        if (tMiss) {
            for (uint32_t r = 0; r < h_; ++r) {
                DataCopyPad(tBlk_[slotBase + static_cast<int32_t>(r * align64H3_)],
                    tableGm_[static_cast<uint64_t>(rJ) * hHdim3_ + static_cast<uint64_t>(r) * hdim3_],
                    {1, uint32_t(hdim3_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
            tCached_[j] = true;
            tCachedJ_[j] = rJ;
        }
    }

    __aicore__ inline void GatherTJ(int32_t j, const LocalTensor<float> &tRow) {
        int32_t dstOff = 0;
        for (int32_t rep = 0; rep < gatherReps_; ++rep) {
            uint64_t rsvdCnt = 0;
            int32_t srcOff = rep * GATHER_CHUNK;
            int32_t srcHi = (srcOff + GATHER_CHUNK < hdim3_) ? (srcOff + GATHER_CHUNK) : hdim3_;
            LocalTensor<uint32_t> mask = (j == 0) ? maskJ0_ : ((j == 1) ? maskJ1_ : maskJ2_);
            GatherMask(tJLocal_[dstOff], tRow[srcOff], mask[rep * MASK_WORDS_PER_CHUNK], false, 0,
                GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            dstOff += SelCountInRange(srcOff, srcHi, j);
        }
    }

    __aicore__ inline int32_t SelCountInRange(int32_t lo, int32_t hiEx, int32_t j) const {
        if (hiEx <= lo) {
            return 0;
        }
        int32_t first = lo + ((j - lo % 3) + 3) % 3;
        if (first >= hiEx) {
            return 0;
        }
        return (hiEx - first + 2) / 3;
    }

    // 单任务（T10 opt3 C4：task = m，全 h 头批量）：go 行单次载入 + 行块缓存确保（合流事件对）→
    // 逐头 grad_q（dq = go·(t_0+t_1+t_2)）与 grad_table（merged 满行 / e_j 掩码三行）批量构造 →
    // 连续块原子写（packedW_ 快速路径）/ 逐头写（hdim%8≠0 回退）。
    __aicore__ inline void ProcessTask(uint32_t task, bool scalarTJ) {
        uint32_t m = task;
        EnsureIndexChunk(m);
        uint32_t rIdx = idxBuf_.GetValue(m - curMStart_);
        uint32_t r0 = relBuf_.GetValue(3 * (m - curMStart_) + 0);
        uint32_t r1 = relBuf_.GetValue(3 * (m - curMStart_) + 1);
        uint32_t r2 = relBuf_.GetValue(3 * (m - curMStart_) + 2);
        bool merged = (r0 == r1) && (r1 == r2); // L=1 / rel_idx 三元组同值 → grad_table 三 j 贡献同 GM 行
        // go 行单次连续载入（v2 每头 1 标量载入 → 每 m 1 次）
        DataCopyPad(goLocal_, gradOutGm_[static_cast<uint64_t>(m) * h_],
            {1, uint32_t(h_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        bool qMiss = false, tMiss0 = false, tMiss1 = false, tMiss2 = false;
        EnsureQBlock(rIdx, qMiss);
        EnsureTBlock(0, r0, tMiss0);
        if (merged) {
            tMiss1 = false; // 三 r 同值：单槽载入，通道差异由 GatherTJ(j)/e_j 掩码承担
            tMiss2 = false;
        } else {
            EnsureTBlock(1, r1, tMiss1);
            EnsureTBlock(2, r2, tMiss2);
        }
        SetFlag<HardEvent::MTE2_S>(EVT_M2S); // go 行 + 全部 miss 载入 → S 可见（合流单对，C2 同款）
        WaitFlag<HardEvent::MTE2_S>(EVT_M2S);
        PipeBarrier<PIPE_ALL>(); // MTE2 收尾（OD-23）
        SetFlag<HardEvent::S_V>(EVT_SV); // 行块经 S_V 链式放行 V 消费（MTE2→S→V 硬序，OD-23/36）
        WaitFlag<HardEvent::S_V>(EVT_SV);
        for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
            int32_t qOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t tSlot = static_cast<int32_t>(hIdx * align64H3_);
            int32_t dqOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t gOff = static_cast<int32_t>(hIdx * align3H_);
            LocalTensor<float> qRow = qBlk_[qOff];
            LocalTensor<float> tRow0 = tBlk_[tSlot];
            LocalTensor<float> tRow1 = merged ? tRow0 : tBlk_[tSlot + static_cast<int32_t>(h_ * align64H3_ + 8)];
            LocalTensor<float> tRow2 = merged ? tRow0 : tBlk_[tSlot + 2 * static_cast<int32_t>(h_ * align64H3_ + 8)];
            LocalTensor<float> dqRow = dqLocal_[dqOff];
            LocalTensor<float> gTab0Row = gTab0Local_[gOff];
            LocalTensor<float> gTab1Row = gTab1Local_[gOff];
            LocalTensor<float> gTab2Row = gTab2Local_[gOff];
            float goVal = goLocal_.GetValue(hIdx);
            // ---- grad_q 行：dq = go·(t_0 + t_1 + t_2)（key0 GatherTJ 三趟 V 路径与 v2 逐位同序；
            //      key2 单趟 S 三元组和后 Muls，事件对 6→2/头）----
            if (scalarTJ) {
                for (int32_t c = 0; c < hdim_; ++c) {
                    tJLocal_.SetValue(c, tRow0.GetValue(3 * c + 0) + tRow1.GetValue(3 * c + 1) + tRow2.GetValue(3 * c + 2));
                }
                PipeBarrier<PIPE_ALL>(); // S 写收尾（OD-23）
                SetFlag<HardEvent::S_V>(EVT_SV);
                WaitFlag<HardEvent::S_V>(EVT_SV);
                Muls(dqRow, tJLocal_, goVal, alignH_); // count=AlignUp8(hdim) ≥8 [OD-34]；pad 区 0·go
                SetFlag<HardEvent::V_S>(EVT_VS); // Muls(V) 读 tJLocal_ 完成 → S 可覆写 tJLocal_（跨流水 WAR，OD-23）
                WaitFlag<HardEvent::V_S>(EVT_VS);
            } else {
                GatherTJ(0, tRow0);
                Muls(dqRow, tJLocal_, goVal, alignH_); // dq = go·t_0（count ≥8 [OD-34]；pad 区 0·go）
                GatherTJ(1, tRow1);
                Axpy(dqRow, tJLocal_, goVal, alignH_); // dq += go·t_1（cloud_solve_inv.cpp:342 先例）
                GatherTJ(2, tRow2);
                Axpy(dqRow, tJLocal_, goVal, alignH_);
            }
            // ---- grad_table 行：merged → gTab = go·qRep 满行（每通道恰一次非零原子加）；
            //      非 merged → gTab_j = go·qRep·e_j 三行（BroadCast 共享，table 不进构造式 [S1-c]）----
            uint32_t dstS[2] = {hdim_, 3}; // BroadCast 放置型零扩展：qRep[3c+k] = q[c]（bev_pool_v3_grad.cpp:260 同款 API）
            uint32_t srcS[2] = {hdim_, 1};
            BroadCast<float, 2, 1>(qRepLocal_, qRow, dstS, srcS);
            if (merged) {
                Muls(gTab0Row, qRepLocal_, goVal, align3H_); // pad 区 0·go；3hdim 有效区外恒 0
            } else {
                Muls(goEjLocal_, ej0_, goVal, align3H_);
                Mul(gTab0Row, qRepLocal_, goEjLocal_, align3H_); // 仅 j=0 通道非零，其余通道 +0 恒等
                Muls(goEjLocal_, ej1_, goVal, align3H_);
                Mul(gTab1Row, qRepLocal_, goEjLocal_, align3H_);
                Muls(goEjLocal_, ej2_, goVal, align3H_);
                Mul(gTab2Row, qRepLocal_, goEjLocal_, align3H_);
            }
        }
        SetFlag<HardEvent::V_S>(EVT_VS); // V 计算完成 → S 可见（dq/gTab 供 MTE3 读取）
        WaitFlag<HardEvent::V_S>(EVT_VS);
        SetAtomicAdd<float>();
        // MTE3 DataCopyPad(GM,Local,params) 形参为 DataCopyParams（blockLen uint16_t，非 arch35）
        if (packedW_) {
            // 快速路径：UB 行距 == GM 行距（hdim%8==0）→ (h,hdim)/(h,hdim3) 块连续，单次 pad 写
            DataCopyPad(gradQGm_[static_cast<uint64_t>(rIdx) * hHdim_], dqLocal_,
                {1, static_cast<uint16_t>(h_ * hdim_ * sizeof(float)), 0, 0}); // index 重复跨任务冲突由原子加保证
            if (merged) {
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_], gTab0Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0}); // v2 为 h 次整行写
            } else {
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_], gTab0Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0}); // 整块原子写：非本任务通道 +0 恒等
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r1) * hHdim3_], gTab1Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r2) * hHdim3_], gTab2Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
            }
        } else {
            // 回退路径（hdim%8≠0，如 TC8 hdim=5）：UB 行距 > GM 行距 → 逐头写，守卫与快速路径一致 [OD-63]
            for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
                DataCopyPad(gradQGm_[static_cast<uint64_t>(rIdx) * hHdim_ + static_cast<uint64_t>(hIdx) * hdim_],
                    dqLocal_[static_cast<int32_t>(hIdx * alignH_)], {1, static_cast<uint16_t>(hdim_ * sizeof(float)), 0, 0});
                if (merged) {
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab0Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                } else {
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab0Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r1) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab1Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r2) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab2Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                }
            }
        }
        SetAtomicNone();
        SetFlag<HardEvent::MTE3_S>(EVT_M3S); // MTE3 读完成 → S 流水可见（下一任务覆写前硬序，替代 MTE3_V）
        WaitFlag<HardEvent::MTE3_S>(EVT_M3S);
    }

    // 全标量兜底任务（TilingKey=1）：task = m，守卫与主路径逐项一致 [OD-63]；C2 同构融合 + C4 批量
    __aicore__ inline void ProcessTaskScalar(uint32_t task) {
        uint32_t m = task;
        EnsureIndexChunk(m);
        uint32_t rIdx = idxBuf_.GetValue(m - curMStart_);
        uint32_t r0 = relBuf_.GetValue(3 * (m - curMStart_) + 0);
        uint32_t r1 = relBuf_.GetValue(3 * (m - curMStart_) + 1);
        uint32_t r2 = relBuf_.GetValue(3 * (m - curMStart_) + 2);
        bool merged = (r0 == r1) && (r1 == r2);
        DataCopyPad(goLocal_, gradOutGm_[static_cast<uint64_t>(m) * h_],
            {1, uint32_t(h_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        bool qMiss = false, tMiss0 = false, tMiss1 = false, tMiss2 = false;
        EnsureQBlock(rIdx, qMiss); // 缓存 helper 与主路径共用 [OD-63]
        EnsureTBlock(0, r0, tMiss0);
        if (merged) {
            tMiss1 = false;
            tMiss2 = false;
        } else {
            EnsureTBlock(1, r1, tMiss1);
            EnsureTBlock(2, r2, tMiss2);
        }
        SetFlag<HardEvent::MTE2_S>(EVT_M2S); // go + miss 载入 → S 可见（本路径全 S 消费）
        WaitFlag<HardEvent::MTE2_S>(EVT_M2S);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
            int32_t qOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t tSlot = static_cast<int32_t>(hIdx * align64H3_);
            int32_t dqOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t gOff = static_cast<int32_t>(hIdx * align3H_);
            LocalTensor<float> qRow = qBlk_[qOff];
            LocalTensor<float> tRow0 = tBlk_[tSlot];
            LocalTensor<float> tRow1 = merged ? tRow0 : tBlk_[tSlot + static_cast<int32_t>(h_ * align64H3_ + 8)];
            LocalTensor<float> tRow2 = merged ? tRow0 : tBlk_[tSlot + 2 * static_cast<int32_t>(h_ * align64H3_ + 8)];
            float goVal = goLocal_.GetValue(hIdx);
            for (int32_t c = 0; c < hdim_; ++c) {
                dqLocal_.SetValue(dqOff + c,
                    goVal * (tRow0.GetValue(3 * c + 0) + tRow1.GetValue(3 * c + 1) + tRow2.GetValue(3 * c + 2)));
            }
            if (merged) {
                for (int32_t k = 0; k < hdim3_; ++k) {
                    gTab0Local_.SetValue(gOff + k, goVal * qRow.GetValue(k / 3)); // 三 j 同 row：满行 go·q（k=3c+j → q[k/3]）
                }
            } else {
                for (int32_t k = 0; k < hdim3_; ++k) {
                    gTab0Local_.SetValue(gOff + k, 0.0f);
                    gTab1Local_.SetValue(gOff + k, 0.0f);
                    gTab2Local_.SetValue(gOff + k, 0.0f);
                }
                for (int32_t c = 0; c < hdim_; ++c) {
                    float prod = goVal * qRow.GetValue(c); // table 不进构造式 [S1-c]
                    gTab0Local_.SetValue(gOff + 3 * c + 0, prod);
                    gTab1Local_.SetValue(gOff + 3 * c + 1, prod);
                    gTab2Local_.SetValue(gOff + 3 * c + 2, prod);
                }
            }
        }
        PipeBarrier<PIPE_ALL>(); // S 写收尾 / 下一任务 MTE2 覆盖前缓冲释放（OD-23）
        SetFlag<HardEvent::S_MTE3>(EVT_SM3); // S 写 → MTE3 读方向事件（dq/gTab 由 S 构造，MTE3 读取）
        WaitFlag<HardEvent::S_MTE3>(EVT_SM3);
        SetAtomicAdd<float>();
        if (packedW_) {
            DataCopyPad(gradQGm_[static_cast<uint64_t>(rIdx) * hHdim_], dqLocal_,
                {1, static_cast<uint16_t>(h_ * hdim_ * sizeof(float)), 0, 0});
            if (merged) {
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_], gTab0Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
            } else {
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_], gTab0Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r1) * hHdim3_], gTab1Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
                DataCopyPad(gradTableGm_[static_cast<uint64_t>(r2) * hHdim3_], gTab2Local_,
                    {1, static_cast<uint16_t>(h_ * hdim3_ * sizeof(float)), 0, 0});
            }
        } else {
            for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
                DataCopyPad(gradQGm_[static_cast<uint64_t>(rIdx) * hHdim_ + static_cast<uint64_t>(hIdx) * hdim_],
                    dqLocal_[static_cast<int32_t>(hIdx * alignH_)], {1, static_cast<uint16_t>(hdim_ * sizeof(float)), 0, 0});
                if (merged) {
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab0Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                } else {
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r0) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab0Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r1) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab1Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                    DataCopyPad(gradTableGm_[static_cast<uint64_t>(r2) * hHdim3_ + static_cast<uint64_t>(hIdx) * hdim3_],
                        gTab2Local_[static_cast<int32_t>(hIdx * align3H_)], {1, static_cast<uint16_t>(hdim3_ * sizeof(float)), 0, 0});
                }
            }
        }
        SetAtomicNone();
        SetFlag<HardEvent::MTE3_S>(EVT_M3S); // MTE3 读完成 → S 可见（下一任务覆写行缓冲前硬序）
        WaitFlag<HardEvent::MTE3_S>(EVT_M3S);
    }

  public:
    // TilingKey=0 主路径（GatherTJ 提取 + 连续块原子写快速路径）/ TilingKey=2 降级（key2：tJ 单趟 S
    // 三元组和提取，hdim3>64 边界；其余同主路径）；守卫一致 [OD-63]
    // （定义置于类体内：ccec 禁止"类内声明→类内定义"重声明写法，T4 Fault#1 缺陷①修复）
    __aicore__ inline void Process(bool scalarTJ) {
        // 边界守卫②：task < totalTaskNum_ 双保险 [OD-63]
        for (uint32_t task = taskStartIdx_; task < taskEndIdx_ && task < totalTaskNum_; ++task) {
            ProcessTask(task, scalarTJ);
        }
    }

    // 全标量兜底（TilingKey=1）
    __aicore__ inline void ProcessScalar() {
        for (uint32_t task = taskStartIdx_; task < taskEndIdx_ && task < totalTaskNum_; ++task) {
            ProcessTaskScalar(task);
        }
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, qGm_, tableGm_, gradQGm_, gradTableGm_;
    GlobalTensor<int32_t> indexGm_, relIdxGm_;

    TBuf<TPosition::VECCALC> idxBufHolder_, relBufHolder_, qBlkBuf_, tBlkBuf_, goLocalBuf_, tJBuf_, dqBuf_;
    TBuf<TPosition::VECCALC> qRepBuf_, goEjBuf_, gTab0Buf_, gTab1Buf_, gTab2Buf_, ej0Buf_, ej1Buf_, ej2Buf_;
    TBuf<TPosition::VECCALC> maskJ0Buf_, maskJ1Buf_, maskJ2Buf_;
    LocalTensor<int32_t> idxBuf_, relBuf_;
    LocalTensor<float> qBlk_, tBlk_, goLocal_, tJLocal_, dqLocal_;
    LocalTensor<float> qRepLocal_, goEjLocal_, gTab0Local_, gTab1Local_, gTab2Local_, ej0_, ej1_, ej2_;
    LocalTensor<uint32_t> maskJ0_, maskJ1_, maskJ2_;
    bool qCached_ = false;                      // [T8 opt1 C1] q 行块缓存态（keyed 值比较，GM 数据核内不变）
    uint32_t qCachedIdx_ = 0;
    bool tCached_[3] = {false, false, false};   // [T9 opt2 C2] table 行块缓存 3 槽（j 槽位独立 keyed rJ）
    uint32_t tCachedJ_[3] = {0, 0, 0};

    uint32_t taskStartIdx_ = 0, taskEndIdx_ = 0, totalTaskNum_ = 0;
    uint64_t n_ = 0, m_ = 0, h_ = 0;
    uint32_t hdim_ = 0, hdim3_ = 0;
    uint64_t hHdim_ = 0, hHdim3_ = 0;
    uint32_t alignH_ = 0, align3H_ = 0, align64H3_ = 0, maskWords_ = 0, gatherReps_ = 0;
    bool packedW_ = false;                      // [T10 opt3] 连续块原子写快速路径判据（hdim%8==0）
    uint32_t idxChunkM_ = 1, curMStart_ = 0, curMEnd_ = 0, mEndM_ = 0;
    bool idxLoaded_ = false;
};

// 三路全显式 TilingKey 分发（grouping.cpp:262 机制注记：ccec 依 TILING_KEY_IS 为每个 key 生成独立
// kernelList 条目，运行时按 tilingKey 作 funcEntry 查找；尾裸 else 不产条目——scatter_minmax_v1 .o nm 实证）：
// key=0 主路径（GatherTJ 提取）/ key=1 全标量兜底 / key=2 tJ 单趟 S 提取降级；⛔ 无尾裸 else
extern "C" __global__ __aicore__ void dot_prod_with_idx_grad(GM_ADDR gradOut, GM_ADDR q, GM_ADDR index, GM_ADDR table,
    GM_ADDR rel_idx, GM_ADDR gradQ, GM_ADDR gradTable, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    DotProdWithIdxGradKernel kernel(&pipe, gradOut, q, index, table, rel_idx, gradQ, gradTable, tilingData);
    if (TILING_KEY_IS(0)) {
        kernel.Process(false);
    } else if (TILING_KEY_IS(1)) {
        kernel.ProcessScalar();
    } else if (TILING_KEY_IS(2)) {
        kernel.Process(true);
    }
}
