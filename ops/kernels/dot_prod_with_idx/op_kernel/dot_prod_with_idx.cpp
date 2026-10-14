/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * dot_prod_with_idx fwd kernel（Vector 类：gather + 乘累加 + 原子写）
 * 语义（零漂移基准 = shared/operator_spec.yaml:34-37）：
 *   output[m, h] = Σ_{c} Σ_{j=0..2} q[index[m], h, c] · table[rel_idx[m, j], h, c, j]
 * 任务空间 task = m（T10 opt3 C4 h 维批量融合；v2 为 (m*3+j)*h + hIdx）——单任务处理单 m 的全部 h 头：
 * ① 标量管线开销（索引 GetValue / 事件对 / 任务调度 / 行块缓存管理）按 3h× 摊薄（v2 契约 S3 fwd
 *   scal_ratio=0.701 主靶）；② output 原子写 v2 每(m,hIdx,j) 1 次单元素 → v3 每 m 1 次连续 h 元素
 *   pad 写（事务 3h→1；S2/S5/S4/S1 fwd mte3_ratio 0.35-0.43 主靶）；
 * ③ t_j 通道提取稠密化：GatherMask 位图压缩（v2 key0）与 UB 标量逐元素提取（v2 key2，hdim3>64 时
 *   每头 3×hdim 次 SetValue 的标量瓶颈）统一替换为全行稠密点积——qRep = BroadCast(q 行, (hdim,1)→
 *   (hdim,3))（放置型零扩展，grad kernel 先例），tMix = Σ_j e_j⊙tRow_j（merged 组态 r_0==r_1==r_2
 *   时 tMix = tRow_0 免掩码免 Add），output[m,hIdx] = Sum(qRep⊙tMix)。每头 3（merged）/8（非 merged）
 *   个 V 指令、零 GatherMask、零标量 SetValue 循环，任意 hdim 通用（v2 key0/2 边界 hdim3>64 约束随
 *   稠密化消除，TilingKey 分发结构保留）。加数集合与 v2 逐位相同（q·t_j 每乘积项恰出现一次，掩码外
 *   项 0·x=+0 恒等；pad 区由 Init Dup 0 恒零），求和树变 → operator_spec determinism 声明累加顺序
 *   本不确定，TOL_FWD 容差覆盖（T6 矩阵实证）。
 * 硬约束：OD-8（禁 GlobalTensor 标量访问，索引/数据全经 UB）/ OD-23（跨管线 PipeBarrier/事件同步）/
 * OD-27（宏与签名照搬 bev_pool_v3）/ OD-34（Vector count ≥8 且 8 对齐）/ OD-36（禁手工 FetchEventID
 * 流水线）/ OD-63（多路径守卫逐路径一致）。
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
// 固定事件 ID（禁 FetchEventID 手工流水线，OD-36）：全 S 链自配对序列化（v2 终版同步设计原样沿用，
// 仅使用上板实证安全的 5 个方向 MTE2_S/S_V/V_S/S_MTE3/MTE3_S；⛔ 弃用 V_MTE2/MTE2_V/V_MTE3/MTE3_V）
constexpr int32_t EVT_M2S = 0;   // MTE2_S：MTE2 载入完成 → S 流水读取可见（GetValue 前必经）
constexpr int32_t EVT_SV = 1;    // S_V：S 侧就绪 → V 流水消费可见（行数据/掩码）
constexpr int32_t EVT_VS = 2;    // V_S：V 计算完成 → S 流水可见（sumLocal_ 供 S 读取）
constexpr int32_t EVT_SM3 = 3;   // S_MTE3：S 写完成 → MTE3 读取可见（outLocal_ 标量路径）
constexpr int32_t EVT_M3S = 4;   // MTE3_S：MTE3 读完成 → S 流水可见（下一任务覆写行缓冲前）
} // namespace

class DotProdWithIdxKernel {
  public:
    __aicore__ inline DotProdWithIdxKernel() = delete;
    __aicore__ inline ~DotProdWithIdxKernel() = default;

    __aicore__ inline DotProdWithIdxKernel(TPipe *pipe, GM_ADDR q, GM_ADDR index, GM_ADDR table, GM_ADDR rel_idx,
        GM_ADDR output, const DotProdWithIdxTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        InitTask(tiling);
        InitDims(tiling);
        InitGM(q, index, table, rel_idx, output);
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
        // 边界守卫①：区间解码 + 上界钳制（每核闭区间即界内，Process 循环仍有 task < totalTaskNum 双守卫）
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
        idxChunkM_ = tiling.idxChunkM;
        // [T10 opt3 C4] 任务空间 task = m：单核 m 段上界 = task 区间本身（v2 为 /h3 解码）
        mEndM_ = taskEndIdx_ > taskStartIdx_ ? taskEndIdx_ - 1 : 0;
    }

    __aicore__ inline void InitGM(
        GM_ADDR q, GM_ADDR index, GM_ADDR table, GM_ADDR rel_idx, GM_ADDR output) {
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
        tableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rel_idx));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    }

    __aicore__ inline void InitBuffer(const DotProdWithIdxTilingData &tiling) {
        // 常驻 TBuf；Init 整段清零一次，任务内 DataCopyPad 仅覆盖有效区 → pad/恒零槽区恒 0
        // TBuf 持有者与 LocalTensor 异名（T4 Fault#1 缺陷②③修复：X = XHolder_.Get<T>() 唯一正确取用式）
        pipe_->InitBuffer(idxBufHolder_, (tiling.idxChunkM + 8) * sizeof(int32_t));
        pipe_->InitBuffer(relBufHolder_, (3 * tiling.idxChunkM + 8) * sizeof(int32_t));
        // [T8 opt1 C1] 行块缓存（q keyed rIdx / t keyed rJ 行距对齐）；[T10 opt3] t 块扩 3 槽
        // （单任务需同持 r_0/r_1/r_2 三行；merged 单槽载入），行距 align64H3_（256B 对齐）
        pipe_->InitBuffer(qBlkBuf_, static_cast<uint32_t>((h_ * alignH_ + 8) * sizeof(float)));
        pipe_->InitBuffer(tBlkBuf_, static_cast<uint32_t>((3 * h_ * align64H3_ + 24) * sizeof(float)));
        // [T10 opt3] 稠密化缓冲：qRep（放置型零扩展）/ acc/tmp（tMix 累加）/ prod（全行乘积）/
        // e_j 通道指示向量 / outLocal（单 m 全 h 头输出行）/ sumLocal（行和）
        pipe_->InitBuffer(qRepBuf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(accBuf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(prodBuf_, static_cast<uint32_t>((h_ * align3H_ + 8) * sizeof(float)));
        pipe_->InitBuffer(ej0Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(ej1Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(ej2Buf_, (align3H_ + 8) * sizeof(float));
        pipe_->InitBuffer(outBuf_, (h_ + 8) * sizeof(float));
        pipe_->InitBuffer(sumBuf_, 8 * sizeof(float));

        idxBuf_ = idxBufHolder_.Get<int32_t>();
        relBuf_ = relBufHolder_.Get<int32_t>();
        qBlk_ = qBlkBuf_.Get<float>();
        tBlk_ = tBlkBuf_.Get<float>();
        qRepLocal_ = qRepBuf_.Get<float>();
        accLocal_ = accBuf_.Get<float>();
        tmpLocal_ = tmpBuf_.Get<float>();
        prodLocal_ = prodBuf_.Get<float>();
        ej0_ = ej0Buf_.Get<float>();
        ej1_ = ej1Buf_.Get<float>();
        ej2_ = ej2Buf_.Get<float>();
        outLocal_ = outBuf_.Get<float>();
        sumLocal_ = sumBuf_.Get<float>();

        Duplicate(qRepLocal_, 0.0f, align3H_ + 8);
        Duplicate(accLocal_, 0.0f, align3H_ + 8);
        Duplicate(tmpLocal_, 0.0f, align3H_ + 8);
        Duplicate(prodLocal_, 0.0f, h_ * align3H_ + 8);
        Duplicate(ej0_, 0.0f, align3H_ + 8);
        Duplicate(ej1_, 0.0f, align3H_ + 8);
        Duplicate(ej2_, 0.0f, align3H_ + 8);
        Duplicate(outLocal_, 0.0f, h_ + 8);
        Duplicate(sumLocal_, 0.0f, 8);
    }

    // 核级一次构造：通道指示向量 e_j（Dup 0 [V] + 1.0 布点 [S]，hdim 次 S 写摊销）
    __aicore__ inline void BuildPatterns() {
        BuildEj(0, ej0_);
        BuildEj(1, ej1_);
        BuildEj(2, ej2_);
        PipeBarrier<PIPE_ALL>(); // S/V 构造收尾（OD-23）
        SetFlag<HardEvent::S_V>(EVT_SV); // S 写 → V 读方向事件（e_j 由 S SetValue 构造，Mul 于 V 消费）
        WaitFlag<HardEvent::S_V>(EVT_SV);
    }

    __aicore__ inline void BuildEj(int32_t j, LocalTensor<float> &ej) {
        // ej[3c+j'] = (j' == j) ? 1.0f : 0.0f（核级一次；pad 区 [hdim3_, align3H_) 恒 0）
        for (int32_t c = 0; c < hdim_; ++c) {
            ej.SetValue(3 * c + j, 1.0f);
        }
    }

    // 索引分块载入（UB 预算内按 idxChunkM 多趟；task=m 主序保证段内连续）
    // 同步设计（v2 沿用）：载入完成后以 MTE2_S 方向事件对保证 S 流水 GetValue 可见（跨管线一律
    // 事件 + PipeBarrier，OD-23；单缓冲索引仅 S 于标量程序序读取，下趟载入在全部读取完成后发出）
    __aicore__ inline void EnsureIndexChunk(uint32_t m) {
        if (idxLoaded_ && m >= curMStart_ && m < curMEnd_) {
            return;
        }
        uint32_t chunkLo = (m / idxChunkM_) * idxChunkM_;
        uint32_t chunkHi = (mEndM_ + 1 < chunkLo + idxChunkM_) ? (mEndM_ + 1) : (chunkLo + idxChunkM_);
        if (chunkHi <= chunkLo) {
            return;
        }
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

    // [T10 opt3] q 行块缓存确保（keyed rIdx）：miss 才发 h 行 DataCopyPad，hit 全跳过；同步由调用方
    // 合流事件对统一保证（本 helper 不发事件）。Process/ProcessScalar 共用本 helper，守卫逐路径一致 [OD-63]。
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

    // [T10 opt3] table 行块缓存确保（j 槽位独立 keyed rJ）：miss 才发 h 行 DataCopyPad；单任务需同时
    // 持有三行 → 3 槽（槽距 h*align64H3_+8）。merged 组态由调用方仅载槽 0 并别名复用。同步由调用方合流。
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

    // 单任务（T10 opt3 C4：task = m，全 h 头批量）：行块缓存确保（合流事件对）→ 逐头全行稠密点积
    // （qRep⊙tMix 行和）→ 单 m 单次连续 h 元素原子写。加数集合与 v2 逐位相同（求和树变，容差覆盖）。
    __aicore__ inline void ProcessTask(uint32_t task) {
        uint32_t m = task;
        EnsureIndexChunk(m);
        uint32_t rIdx = idxBuf_.GetValue(m - curMStart_);
        uint32_t r0 = relBuf_.GetValue(3 * (m - curMStart_) + 0);
        uint32_t r1 = relBuf_.GetValue(3 * (m - curMStart_) + 1);
        uint32_t r2 = relBuf_.GetValue(3 * (m - curMStart_) + 2);
        bool merged = (r0 == r1) && (r1 == r2); // L=1 / rel_idx 三元组同值 → tMix = tRow_0 免掩码
        bool qMiss = false, tMiss0 = false, tMiss1 = false, tMiss2 = false;
        EnsureQBlock(rIdx, qMiss);
        EnsureTBlock(0, r0, tMiss0);
        if (merged) {
            tMiss1 = false; // 三 r 同值：单槽载入，通道差异由 e_j 掩码承担（本任务不消费槽 1/2）
            tMiss2 = false;
        } else {
            EnsureTBlock(1, r1, tMiss1);
            EnsureTBlock(2, r2, tMiss2);
        }
        // go/行块缓存 miss 载入全部进 MTE2 队列后合流同步（MTE2_S 对等所有在飞 MTE2；C2 同款合流单对）
        SetFlag<HardEvent::MTE2_S>(EVT_M2S);
        WaitFlag<HardEvent::MTE2_S>(EVT_M2S);
        PipeBarrier<PIPE_ALL>(); // MTE2 收尾（OD-23）
        SetFlag<HardEvent::S_V>(EVT_SV); // 行块经 S_V 链式放行 V 消费（MTE2→S→V 硬序，OD-23/36）
        WaitFlag<HardEvent::S_V>(EVT_SV);
        for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
            int32_t qOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t tSlot = static_cast<int32_t>(hIdx * align64H3_);
            LocalTensor<float> qRow = qBlk_[qOff];
            LocalTensor<float> tRow0 = tBlk_[tSlot];
            LocalTensor<float> prodRow = prodLocal_[static_cast<int32_t>(hIdx * align3H_)];
            // BC 形参为 uint32_t[2] 引用（grad kernel 先例同款命名数组，⛔ braced-init 不匹配 ccec 重载）
            uint32_t bcDstS[2] = {hdim_, 3};
            uint32_t bcSrcS[2] = {hdim_, 1};
            BroadCast<float, 2, 1>(qRepLocal_, qRow, bcDstS, bcSrcS); // qRep[3c+k]=q[c]，pad 区恒 0
            if (merged) {
                Mul(prodRow, qRepLocal_, tRow0, align3H_); // 全行点积：tMix=tRow0，pad 区 0·x 恒等
            } else {
                LocalTensor<float> tRow1 = tBlk_[tSlot + static_cast<int32_t>(h_ * align64H3_ + 8)];
                LocalTensor<float> tRow2 = tBlk_[tSlot + 2 * static_cast<int32_t>(h_ * align64H3_ + 8)];
                // tMix = Σ_j e_j⊙tRow_j（掩码外通道 0·x=+0 恒等；dvr.cpp:231 自别名 Add 先例）
                Mul(accLocal_, ej0_, tRow0, align3H_);
                Mul(tmpLocal_, ej1_, tRow1, align3H_);
                Add(accLocal_, accLocal_, tmpLocal_, align3H_);
                Mul(tmpLocal_, ej2_, tRow2, align3H_);
                Add(accLocal_, accLocal_, tmpLocal_, align3H_);
                Mul(prodRow, qRepLocal_, accLocal_, align3H_);
            }
        }
        // 单次归约全 h 头（bev_pool_v3_grad.cpp:217 {step,channel,channel} outter>1 先例）：outLocal_ 为
        // V 写缓冲 → V_S 对放行 MTE3 原子读（⛔ S GetValue 读 V 数据——v2 不变量，S 读 V 写仅保证 MTE3 可见）
        // {outter, innerStride, count} 形参窄整型（bev_pool_v3_grad.cpp:217 static_cast 先例）
        Sum(outLocal_, prodLocal_, {static_cast<uint32_t>(h_), align3H_, hdim3_}); // h 个行和连续写入 outLocal_[0..h)
        SetFlag<HardEvent::V_S>(EVT_VS); // V 计算完成 → MTE3 读取可见（v2 主路径同款）
        WaitFlag<HardEvent::V_S>(EVT_VS);
        SetAtomicAdd<float>();
        // 单 m 单次连续 h 元素原子写（v2 为 3h 次单元素；index 无关，多任务同 m 不存在——任务空间即 m）
        DataCopyPad(outputGm_[static_cast<uint64_t>(m) * h_], outLocal_,
            {1, static_cast<uint16_t>(h_ * sizeof(float)), 0, 0});
        SetAtomicNone();
        SetFlag<HardEvent::MTE3_S>(EVT_M3S); // MTE3 读完成 → S 流水可见（下一任务覆写 outLocal_ 前硬序）
        WaitFlag<HardEvent::MTE3_S>(EVT_M3S);
    }

    // 全标量兜底任务（TilingKey=1）：task = m，守卫与主路径逐项一致 [OD-63]；
    // 每 (m,hIdx) 按 j 分三段部分和（与 v2 key1 逐 j 部分和同序）后合并，单次 h 元素原子写
    __aicore__ inline void ProcessTaskScalar(uint32_t task) {
        uint32_t m = task;
        EnsureIndexChunk(m);
        uint32_t rIdx = idxBuf_.GetValue(m - curMStart_);
        uint32_t r0 = relBuf_.GetValue(3 * (m - curMStart_) + 0);
        uint32_t r1 = relBuf_.GetValue(3 * (m - curMStart_) + 1);
        uint32_t r2 = relBuf_.GetValue(3 * (m - curMStart_) + 2);
        bool merged = (r0 == r1) && (r1 == r2);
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
        SetFlag<HardEvent::MTE2_S>(EVT_M2S); // miss 载入 → S 可见（本路径全 S 消费）
        WaitFlag<HardEvent::MTE2_S>(EVT_M2S);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
            int32_t qOff = static_cast<int32_t>(hIdx * alignH_);
            int32_t tSlot = static_cast<int32_t>(hIdx * align64H3_);
            LocalTensor<float> qRow = qBlk_[qOff];
            LocalTensor<float> tRow0 = tBlk_[tSlot];
            LocalTensor<float> tRow1 = merged ? tRow0 : tBlk_[tSlot + static_cast<int32_t>(h_ * align64H3_ + 8)];
            LocalTensor<float> tRow2 = merged ? tRow0 : tBlk_[tSlot + 2 * static_cast<int32_t>(h_ * align64H3_ + 8)];
            float val0 = 0.0f, val1 = 0.0f, val2 = 0.0f;
            for (int32_t c = 0; c < hdim_; ++c) {
                val0 += qRow.GetValue(c) * tRow0.GetValue(3 * c + 0);
                val1 += qRow.GetValue(c) * tRow1.GetValue(3 * c + 1);
                val2 += qRow.GetValue(c) * tRow2.GetValue(3 * c + 2);
            }
            outLocal_.SetValue(hIdx, (val0 + val1) + val2);
        }
        PipeBarrier<PIPE_ALL>(); // S 写收尾 / 下一任务 MTE2 覆盖前缓冲释放（OD-23）
        SetFlag<HardEvent::S_MTE3>(EVT_SM3); // S 写 → MTE3 读方向事件
        WaitFlag<HardEvent::S_MTE3>(EVT_SM3);
        SetAtomicAdd<float>();
        DataCopyPad(outputGm_[static_cast<uint64_t>(m) * h_], outLocal_,
            {1, static_cast<uint16_t>(h_ * sizeof(float)), 0, 0});
        SetAtomicNone();
        SetFlag<HardEvent::MTE3_S>(EVT_M3S); // MTE3 读完成 → S 可见（下一任务覆写 outLocal_ 前硬序）
        WaitFlag<HardEvent::MTE3_S>(EVT_M3S);
    }

  public:
    // TilingKey=0/2 主路径（稠密化后统一实现：v2 的 key0 GatherMask 提取与 key2 标量提取边界约束
    // 随全行稠密点积消除，两 key 行为一致；host 侧 key 公式保留仅为分发结构兼容）；守卫一致 [OD-63]
    // （定义置于类体内：ccec 禁止"类内声明→类内定义"重声明写法，T4 Fault#1 缺陷①修复）
    __aicore__ inline void Process() {
        // 边界守卫②：task < totalTaskNum_ 双保险 [OD-63]
        for (uint32_t task = taskStartIdx_; task < taskEndIdx_ && task < totalTaskNum_; ++task) {
            ProcessTask(task);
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
    GlobalTensor<float> qGm_, tableGm_, outputGm_;
    GlobalTensor<int32_t> indexGm_, relIdxGm_;

    TBuf<TPosition::VECCALC> idxBufHolder_, relBufHolder_, qBlkBuf_, tBlkBuf_;
    TBuf<TPosition::VECCALC> qRepBuf_, accBuf_, tmpBuf_, prodBuf_, ej0Buf_, ej1Buf_, ej2Buf_;
    TBuf<TPosition::VECCALC> outBuf_, sumBuf_;
    LocalTensor<int32_t> idxBuf_, relBuf_;
    LocalTensor<float> qBlk_, tBlk_, qRepLocal_, accLocal_, tmpLocal_, prodLocal_;
    LocalTensor<float> ej0_, ej1_, ej2_, outLocal_, sumLocal_;
    bool qCached_ = false;                      // [T8 opt1 C1] q 行块缓存态（keyed 值比较，GM 数据核内不变）
    uint32_t qCachedIdx_ = 0;
    bool tCached_[3] = {false, false, false};   // [T10 opt3] table 行块缓存 3 槽（j 槽位独立 keyed rJ）
    uint32_t tCachedJ_[3] = {0, 0, 0};

    uint32_t taskStartIdx_ = 0, taskEndIdx_ = 0, totalTaskNum_ = 0;
    uint64_t n_ = 0, m_ = 0, h_ = 0;
    uint32_t hdim_ = 0, hdim3_ = 0;
    uint64_t hHdim_ = 0, hHdim3_ = 0;
    uint32_t alignH_ = 0, align3H_ = 0, align64H3_ = 0;
    uint32_t idxChunkM_ = 1, curMStart_ = 0, curMEnd_ = 0, mEndM_ = 0;
    bool idxLoaded_ = false;
};

// 三路全显式 TilingKey 分发（grouping.cpp:262 机制注记：ccec 依 TILING_KEY_IS 为每个 key 生成独立
// kernelList 条目，运行时按 tilingKey 作 funcEntry 查找；尾裸 else 不产条目——scatter_minmax_v1 .o nm 实证）：
// key=0/2 主路径（稠密化后统一实现）/ key=1 全标量兜底；⛔ 无尾裸 else
extern "C" __global__ __aicore__ void dot_prod_with_idx(GM_ADDR q, GM_ADDR index, GM_ADDR table, GM_ADDR rel_idx,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    DotProdWithIdxKernel kernel(&pipe, q, index, table, rel_idx, output, tilingData);
    if (TILING_KEY_IS(0)) {
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        kernel.ProcessScalar();
    } else if (TILING_KEY_IS(2)) {
        kernel.Process();
    }
}
