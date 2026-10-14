/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * FarthestPointSampling AscendC kernel (Vector/AIV_ONLY).
 * 语义基准: Pointcept pointops farthest_point_sampling（spec.md 10 项语义）。
 * - 种子 = 云首点（spec ②）；增量 = min 平方 L2 并回写 tmp（spec ③⑤）
 * - 严格 > 更新、并列取更小索引（spec ④，两遍归约: Max 求值 + EQ 掩码 Select 后 Min 求索引）
 * - 输出 int32 全局点索引，不 gather 点（spec ⑥）
 * - 云间多核 round-robin，云内 chunk(2048) 流水；所有向量 count 恒为 CHUNK（>=8，OD-34）
 * - split 路径（coresPerCloud>1）：云内点维 P 核切分，每轮候选 (val,idxF) 经 SyncAll 硬件屏障后
 *   组内 64-lane 两遍归并（Max 求值 + EQ 掩码 Select 后 Min 求索引，spec ④ 同 legacy）；
 *   跨核数据全程 float（本机 AIV 禁 int32 向量 Sub/Or/Max/Min，T7 R1 二分 EXP-1~8 结论）
 * - GM 标量访问一律 DataCopyPad（OD-8）；tmp 读改写跨轮用 MTE3_MTE2 事件守卫（bev_pool_v3 先例）
 */
#include "kernel_operator.h"
using namespace AscendC;

// 兼容 CANN 8.x（仅 CompareScalar）与 CANN 9.0+（原生 Compares）
// CANN 8.x 的 cann_version.h 中 CANN_VERSION < 10^9，Compares 不存在，
// 用 CompareScalar（Level 2，5 参数签名完全一致）宏替代；
// CANN 9.0+ CANN_VERSION >= 10^9，宏不生效，直接调用原生 Compares 函数。
#if !defined(CANN_VERSION) || CANN_VERSION < 1000000000
#define Compares(dst, src, scalar, mode, count) CompareScalar(dst, src, scalar, mode, count)
#endif

namespace {
constexpr uint32_t CHUNK = 2048;        // 单 chunk 向量宽度（2 的幂；树归约 8 层后余 8 值标量收尾）
constexpr uint32_t TREE_TAIL = 8;       // 树归约向量步下限（count < 8 时停止，标量收尾）
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr float SEED_DIST = -1.0f;      // 无效/padding lane 的距离哨兵（严格 > 永不选中）
constexpr float IDX_NONE = 3.402823466e+38f; // 非并列 lane 的索引哨兵 FLT_MAX（Min 永不选中）
// 索引跟踪全程 float（dav_c220 Select 仅支持 half/float、Compare int32 仅支持 EQ）：
// 全局点索引 < 2^24 时 float 精确表示，转 int32 无舍入
constexpr uint32_t OFFSET_SLOT = 0;     // scalarBuf: 云边界 int32 暂存槽0（元素 [0,8)，32B 对齐）
constexpr uint32_t NEWOFF_SLOT = 8;     // scalarBuf: 云边界 int32 暂存槽1（元素 [8,16)，32B 对齐）
constexpr uint32_t IDXW_SLOT = 16;      // scalarBuf: idx 写出暂存槽2（元素 [16,24)，32B 对齐）
constexpr uint32_t CANDV_SLOT = 24;     // scalarBuf: 候选 (val,idxF) 写出槽3（元素 [24,26)，32B 对齐）
constexpr uint32_t CANDI_SLOT = 25;     // scalarBuf: 候选 (val,idxF) 写出槽3 后半（元素 25）
constexpr uint32_t SYNCS_SLOT = 32;     // scalarBuf: split 同步槽值写出（元素 [32,34)，32B 对齐）
constexpr uint32_t REF_SLOT = 0;        // refBuf: 参考点三坐标槽（x/y/z 各 32B 对齐，槽距 8 元素）
// split 路径（coresPerCloud>1）跨核归并宽度：P ≤ 48 < 64，padding lane val=-1/idx=FLT_MAX 永不选中；
// 尾部 Duplicate count = 64-P ≥ 16（P∈{2..48} 子集，最小 64-48=16），恒 >= 8 满足 OD-34 下限
constexpr uint32_t CAND_LANES = 64;
constexpr uint32_t SYNC_POLL_INTS = 256;  // offBuf：全量 new_offset 读入（cloudNum×int ≤ 96B，1KB 上限富余）
constexpr uint32_t CAND_RAW_FLOATS = 512; // split 候选读回区：P≤48 核 × 8 float（32B/核独占扇区，R3 P 放开非 2 幂）
constexpr uint32_t CAND_LANE_FLOATS = 64; // 归并 staging：64 lane（=CAND_LANES）
constexpr int32_t INIT_MAGIC = 0x5A5A0001;  // 启动握手（8×int32 同写，脏页撞不上）
constexpr int32_t EXIT_MAGIC = 0x5A5A0002;  // 退出握手（区分同 slot 的启动值）
// ⛔ MTE 搬运 UB 侧地址必须 32B 对齐（bev_pool_v3 全链 8 元素倍数同款约束），各槽按 8 元素步进
} // namespace

class FarthestPointSamplingKernel {
  public:
    __aicore__ inline FarthestPointSamplingKernel() = delete;

    __aicore__ inline ~FarthestPointSamplingKernel() = default;

    __aicore__ inline FarthestPointSamplingKernel(TPipe *pipe, GM_ADDR xyz, GM_ADDR offset, GM_ADDR newOffset,
        GM_ADDR tmp, GM_ADDR idx, GM_ADDR workspace, const FarthestPointSamplingTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        cloudNum_ = tiling.cloudNum;
        usedCoreNum_ = tiling.usedCoreNum;
        pointNum_ = tiling.pointNum;
        coresPerCloud_ = tiling.coresPerCloud;
        shiftAmt_ = tiling.shiftAmt;
        tagBase_ = tiling.tagBase;
        xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xyz));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offset));
        newOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(newOffset));
        tmpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmp));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        candGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + tiling.candOffset));
        InitBuffer();
        InitEvent();
    }

    __aicore__ inline void Process() {
        InitLaneIdx();
        SetFlag<HardEvent::S_V>(svEvtID_);
        WaitFlag<HardEvent::S_V>(svEvtID_);
        if (coresPerCloud_ <= 1) {
            for (uint32_t c = blkIdx_; c < cloudNum_; c += usedCoreNum_) {
                ProcessCloud(c);
            }
        } else {
            ProcessSplit();
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER, 3 * CHUNK * sizeof(float));
        pipe_->InitBuffer(tmpInQue_, DOUBLE_BUFFER, CHUNK * sizeof(float));
        pipe_->InitBuffer(tmpOutQue_, DOUBLE_BUFFER, CHUNK * sizeof(float));
        pipe_->InitBuffer(dBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(treeValA_, CHUNK * sizeof(float));
        pipe_->InitBuffer(treeValB_, CHUNK * sizeof(float));
        pipe_->InitBuffer(treeIdxA_, CHUNK * sizeof(int32_t));
        pipe_->InitBuffer(treeIdxB_, CHUNK * sizeof(int32_t));
        pipe_->InitBuffer(laneBuf_, CHUNK * sizeof(int32_t));
        pipe_->InitBuffer(maskBuf_, CHUNK * sizeof(uint8_t));
        pipe_->InitBuffer(scalarBuf_, 64 * sizeof(int32_t));
        pipe_->InitBuffer(refBuf_, 32 * sizeof(float));
        pipe_->InitBuffer(offBuf_, SYNC_POLL_INTS * sizeof(int32_t));
        pipe_->InitBuffer(candQue_, 1, CAND_RAW_FLOATS * sizeof(float));
        pipe_->InitBuffer(candValBuf_, CAND_LANE_FLOATS * sizeof(float));
        pipe_->InitBuffer(candIdxBuf_, CAND_LANE_FLOATS * sizeof(float));
    }

    __aicore__ inline void InitEvent() {
        svEvtID_ = pipe_->FetchEventID(HardEvent::S_V);
        mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S);
        smte3EvtID_ = pipe_->FetchEventID(HardEvent::S_MTE3);
    }

    __aicore__ inline void InitLaneIdx() {
        auto lane = laneBuf_.Get<float>();
        // R3: 2048 次标量 SetValue → CreateVecIndex（V 广播；0..2047 float 整数精确，语义不变）
        CreateVecIndex(lane, 0.0f, CHUNK);
    }

    __aicore__ inline void LoadRefPt(uint32_t old) {
        // 三坐标各占 32B 对齐槽（槽距 8 元素；⛔ MTE UB 侧地址必须 32B 对齐）
        auto ref = refBuf_.Get<float>();
        DataCopyPad(ref[REF_SLOT], xyzGm_[old], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(ref[REF_SLOT + 8], xyzGm_[pointNum_ + old], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(ref[REF_SLOT + 16], xyzGm_[pointNum_ * 2 + old], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        refX_ = ref.GetValue(REF_SLOT);
        refY_ = ref.GetValue(REF_SLOT + 8);
        refZ_ = ref.GetValue(REF_SLOT + 16);
    }

    __aicore__ inline void WriteIdxScalar(uint32_t slot, int32_t value) {
        auto scratch = scalarBuf_.Get<int32_t>();
        scratch.SetValue(IDXW_SLOT, value);
        SetFlag<HardEvent::S_MTE3>(smte3EvtID_);
        WaitFlag<HardEvent::S_MTE3>(smte3EvtID_);
        DataCopyPad(idxGm_[slot], scratch[IDXW_SLOT], {1, 4, 0, 0, 0});
    }

    // ==================== split 路径（coresPerCloud > 1，点维多核切分） ====================
    // 屏障 = 自研软屏障 SplitBarrier（⛔ SyncAll 硬件 FFTS 屏障本机实测 507035，EXP-T8-1a/1b 单变量二分；
    // 原语面 = DataCopyPad + MTE2_S/S_MTE3 事件对 + PipeBarrier + 标量 int32，全部本 kernel 已实证）。
    // 候选跨核传递全程 float（本机 AIV 禁 int32 向量 Sub/Or/Max/Min 与 int↔unsigned cast —— T7 R1 二分结论）。
    // 全核每轮必到（active 与否都写槽），槽值单调 = 轮次；轮末清零自家槽，跨调用无状态残留。

    // 云边界读取（与 legacy ProcessCloud 同语义：offset[c]=云尾开、new_offset[c]=m 尾开）
    __aicore__ inline void SplitReadBounds(uint32_t c, int32_t &startN, int32_t &endN, int32_t &startM,
        int32_t &endM) {
        auto scratch = scalarBuf_.Get<int32_t>();
        if (c == 0) {
            startN = 0;
            startM = 0;
            DataCopyPad(scratch[OFFSET_SLOT], offsetGm_[0], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            endN = scratch.GetValue(OFFSET_SLOT);
            DataCopyPad(scratch[NEWOFF_SLOT], newOffsetGm_[0], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            endM = scratch.GetValue(NEWOFF_SLOT);
        } else {
            DataCopyPad(scratch[OFFSET_SLOT], offsetGm_[c - 1], {1, 8, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            startN = scratch.GetValue(OFFSET_SLOT);
            endN = scratch.GetValue(OFFSET_SLOT + 1);
            DataCopyPad(scratch[NEWOFF_SLOT], newOffsetGm_[c - 1], {1, 8, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            startM = scratch.GetValue(NEWOFF_SLOT);
            endM = scratch.GetValue(NEWOFF_SLOT + 1);
        }
    }

    // maxR = max_c m_c（split 路径 b ≤ 24，CAND_LANES 槽足够）；各核独立计算，确定性一致
    __aicore__ inline int32_t SplitMaxRounds() {
        auto offUb = offBuf_.Get<int32_t>();
        DataCopyPad(offUb[0], newOffsetGm_[0], {1, static_cast<uint32_t>(cloudNum_ * 4), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        int32_t prev = 0;
        int32_t maxR = 0;
        for (uint32_t i = 0; i < cloudNum_; ++i) {
            int32_t mC = offUb.GetValue(i) - prev;
            if (mC > maxR) {
                maxR = mC;
            }
            prev = offUb.GetValue(i);
        }
        return maxR;
    }



    // ceil(nPts/p32) 免除法（⛔ AIV 标量除法 507035 trap）：估商 (nPts+p32-1)>>estShift
    // （host 保证 2^estShift ≤ p32 ⇒ 估商 ≥ 精确 ceil），再向下收缩至精确 ceil；
    // fixup 仅乘/比较（次数 ≤ nPts×(1/2^estShift − 1/p32)+2，单 launch 一次性标量开销）
    __aicore__ inline uint32_t SplitCeilDivFix(uint32_t nPts, uint32_t p32, uint32_t estShift) {
        uint32_t q = (nPts + p32 - 1) >> estShift;
        while (q > 1 && (q - 1) * p32 >= nPts) {
            --q;
        }
        return q;
    }

    // bank 基址（float 元素单位）：bank b ∈ {0,1,2(init)} 的 (c,rank) 组基址
    __aicore__ inline uint64_t bankBaseOf(uint32_t c, uint32_t bank) {
        return (static_cast<uint64_t>(c) * 3 + bank) * coresPerCloud_;
    }
    // ===== v3 屏障协议（== 语义 + 双 bank 交替 + 写前 guard + 负哨兵）=====
    // 槽 32B/核/bank（int32 视角 [0]=val bits [1]=idxF bits [2]=tag [3..8)=0），tag = 2r+o，o=(maxR+1)&1。
    // 历史：EXP-T8-6a 4B 共扇区 RMW 覆盖→死锁（故 32B 独占扇区）；EXP-T8-6c 本核 GM 自视失效
    // （轮询排除自身，自家候选由寄存器覆写）；EXP-T8-9 候选/tag 两条 MTE3 写无全局可见序
    // （融合单写）；EXP-T8-11 清零区=轮询区必有竞态（去清零，跨调用靠 tag 不可复用）；
    // EXP-T8-12 ≥ 语义丢慢轮数据、cache-hit 下 tiling blob 不刷新（host 每调用状态不可达）→ == 协议。
    __aicore__ inline void SplitArrive(uint64_t slotSelf, int32_t tag, float val, int32_t idx) {
        auto scratchF = scalarBuf_.Get<float>();
        auto scratchI = scalarBuf_.Get<int32_t>();
        scratchF.SetValue(CANDV_SLOT, val);
        scratchF.SetValue(CANDI_SLOT, static_cast<float>(idx)); // int32→float 标量 cast（signed 合法，R0 实证）
        scratchI.SetValue(CANDV_SLOT + 2, tag);
        for (uint32_t i = 3; i < 8; ++i) {
            scratchI.SetValue(CANDV_SLOT + i, 0);
        }
        SetFlag<HardEvent::S_MTE3>(smte3EvtID_);
        WaitFlag<HardEvent::S_MTE3>(smte3EvtID_);
        DataCopyPad(candGm_[slotSelf * 8], scratchF[CANDV_SLOT], {1, 32, 0, 0, 0});
        // 本核 MTE3 全排空（tmp 回写+候选写落内存后才开始轮询）
        PipeBarrier<PIPE_ALL>();
    }

    // 轮询组内 bank 上 tag == expect（排除自身；⛔ 自视失效）；收敛时 rawUb = 全组该 bank 新鲜内容
    __aicore__ inline LocalTensor<float> SplitPollEq(uint64_t bankBase, uint32_t rank, int32_t expect) {
        auto rawUb = candQue_.AllocTensor<float>();
        auto rawI = rawUb.ReinterpretCast<int32_t>();
        uint32_t iter = 0;
        while (iter < 10000000U) {
            DataCopyPad(rawUb[0], candGm_[bankBase * 8], {1, static_cast<uint32_t>(coresPerCloud_ * 32), 0, 0, 0},
                {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            bool all = true;
            for (uint32_t i = 0; i < coresPerCloud_; ++i) {
                if (i != rank && rawI.GetValue(i * 8 + 2) != expect) {
                    all = false;
                    break;
                }
            }
            ++iter;
            if (all) {
                break;
            }
        }
        candQue_.EnQue(rawUb);
        return candQue_.DeQue<float>(); // MTE2→V 序守卫
    }

    // guard：等待组内他人 tag >= minTag（⛔ 未启动核哨兵为 -1，恒小于正 tag，不会假通过）
    __aicore__ inline void SplitPollGe(uint64_t bankBase, uint32_t rank, int32_t minTag) {
        auto rawUb = candQue_.AllocTensor<float>();
        auto rawI = rawUb.ReinterpretCast<int32_t>();
        uint32_t iter = 0;
        while (iter < 10000000U) {
            DataCopyPad(rawUb[0], candGm_[bankBase * 8], {1, static_cast<uint32_t>(coresPerCloud_ * 32), 0, 0, 0},
                {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            bool all = true;
            for (uint32_t i = 0; i < coresPerCloud_; ++i) {
                if (i != rank && rawI.GetValue(i * 8 + 2) < minTag) {
                    all = false;
                    break;
                }
            }
            ++iter;
            if (all) {
                break;
            }
        }
        candQue_.FreeTensor(rawUb);
    }

    // inactive 轮消费空转（仅等 == poll，无归并）
    __aicore__ inline void SplitPollOnly(uint64_t bankBase, uint32_t rank, int32_t expect) {
        auto rawUb = SplitPollEq(bankBase, rank, expect);
        candQue_.FreeTensor(rawUb);
    }

    // 组内两遍归并：SplitPollEq 收敛数据 → 标量抽取 64 lane + 自家寄存器覆写 → Max/Min 两遍树
    __aicore__ inline void SplitPollAndReduce(LocalTensor<float> &rawUb, uint32_t rank, float ownVal,
        int32_t ownIdx, float &gVal, int32_t &gIdx) {
        auto valUb = candValBuf_.Get<float>();
        auto idxUb = candIdxBuf_.Get<float>();
        for (uint32_t i = 0; i < coresPerCloud_; ++i) {
            valUb.SetValue(i, rawUb.GetValue(i * 8));
            idxUb.SetValue(i, rawUb.GetValue(i * 8 + 1));
        }
        // 自家候选用寄存器值覆写（本核 GM 自视失效防护，EXP-T8-6c）
        valUb.SetValue(rank, ownVal);
        idxUb.SetValue(rank, static_cast<float>(ownIdx));
        uint32_t padOff = static_cast<uint32_t>(coresPerCloud_);
        uint32_t padCnt = CAND_LANES - padOff;
        // padding lane [P,64)：val=-1（永不选中）/idx=FLT_MAX（Min 永不选中）；count=64-P≥16≥8（OD-34）
        Duplicate(valUb[padOff], SEED_DIST, padCnt);
        Duplicate(idxUb[padOff], IDX_NONE, padCnt);
        candQue_.FreeTensor(rawUb);

        // pass1: Max 树（h=32→16→8；R3: 8 值标量收尾 → WholeReduceMax）
        LocalTensor<float> srcV = valUb;
        auto dstV = treeValA_.Get<float>();
        bool dstIsA = true;
        uint32_t h = CAND_LANES / 2;
        while (h >= TREE_TAIL) {
            Max(dstV[0], srcV[0], srcV[h], static_cast<int32_t>(h));
            srcV = dstV;
            dstV = dstIsA ? treeValB_.Get<float>() : treeValA_.Get<float>();
            dstIsA = !dstIsA;
            h = h / 2;
        }
        // R3: WholeReduceMax 尾部已回退（同 ProcessChunk 权衡）；恢复标量收尾
        // V→S 收尾守卫（同 legacy 模式）
        PipeBarrier<PIPE_ALL>();
        float bestVal = srcV.GetValue(0);
        for (uint32_t i = 1; i < TREE_TAIL; ++i) {
            float v = srcV.GetValue(i);
            if (v > bestVal) {
                bestVal = v; // 严格 >（值语义）
            }
        }

        // pass2: (val == bestVal) ? idxF : FLT_MAX 的 Min 树 → 并列最小索引（spec ④）
        auto maskUb = maskBuf_.Get<uint8_t>();
        Compares(maskUb, valUb, bestVal, CMPMODE::EQ, CAND_LANES);
        auto idxCand = treeIdxA_.Get<float>();
        Select(idxCand, maskUb, idxUb, IDX_NONE, SELMODE::VSEL_TENSOR_SCALAR_MODE, CAND_LANES);
        LocalTensor<float> srcI = idxCand;
        auto dstI = treeIdxB_.Get<float>();
        bool dstIsIdxB = true;
        h = CAND_LANES / 2;
        while (h >= TREE_TAIL) {
            Min(dstI[0], srcI[0], srcI[h], static_cast<int32_t>(h));
            srcI = dstI;
            dstI = dstIsIdxB ? treeIdxA_.Get<float>() : treeIdxB_.Get<float>();
            dstIsIdxB = !dstIsIdxB;
            h = h / 2;
        }
        PipeBarrier<PIPE_ALL>();
        float bestLocalF = srcI.GetValue(0);
        for (uint32_t i = 1; i < TREE_TAIL; ++i) {
            float v = srcI.GetValue(i);
            if (v < bestLocalF) {
                bestLocalF = v; // 并列取最小索引；其余 lane FLT_MAX 不影响
            }
        }
        gVal = bestVal;
        gIdx = static_cast<int32_t>(bestLocalF);
    }

    __aicore__ inline void ProcessSplit() {
        // ⛔ 除法/取模消除：AIV 标量单元除法实测 507035 trap（EXP-T8-3a）。
        // R3: P 放开任意值（host floor(coreNum/cloudNum)，mid 48/large 24）——c/rank 用
        // 比较+减法映射（启动期一次性，≤cloudNum 次），ceil 商 = estShift 估商 + fixup。
        uint32_t p32 = static_cast<uint32_t>(coresPerCloud_);
        uint32_t c = 0;
        while (blkIdx_ >= (c + 1) * p32) {
            ++c;
        }
        uint32_t rank = blkIdx_ - c * p32;
        // ===== v4 启动 init 屏障：workspace 为 recycled 脏页（EXP-T8-13 实证 299 假通过），所有
        // tag/guard 判据必须先与脏页隔断 —— 各核写 MAGIC 到 init bank，== 握手全员到齐后才进主循环 =====
        uint64_t initBank = bankBaseOf(c, 2);
        uint64_t selfInGroup = static_cast<uint64_t>(rank);
        SplitArrive(initBank + selfInGroup, INIT_MAGIC, 0.0f, 0);
        SplitPollOnly(initBank, rank, INIT_MAGIC);

        int32_t startN;
        int32_t endN;
        int32_t startM;
        int32_t endM;
        SplitReadBounds(c, startN, endN, startM, endM);
        // 种子 = 云首点（spec ②，仅 rank0 写，与 legacy 单写语义一致）
        if (rank == 0) {
            WriteIdxScalar(static_cast<uint32_t>(startM), startN);
        }
        int32_t old = startN;
        // 点维子区间（不相交；阈值保证每核非空，空区间退化为 val=-1 候选永不选中）
        uint32_t nPts = static_cast<uint32_t>(endN - startN);
        uint32_t chunkN = SplitCeilDivFix(nPts, p32, static_cast<uint32_t>(shiftAmt_));
        uint32_t subStart = static_cast<uint32_t>(startN) + rank * chunkN; // ⛔ 是 chunkN 不是 P（EXP-T8-10 教训）
        uint32_t subEnd = static_cast<uint32_t>(endN);
        uint32_t subEndLocal = subStart + chunkN;
        if (subEndLocal < subEnd) {
            subEnd = subEndLocal;
        }
        int32_t maxR = SplitMaxRounds();
        // bank 布局：bank b 的 (c,rank) 槽 = ((c*3+b)*P + rank) × 8 float；tag = r（init/exit 屏障已隔断脏页）
        float bestVal = SEED_DIST;
        int32_t bestIdx = static_cast<int32_t>(subStart);
        for (int32_t r = 1; r <= maxR; ++r) {
            uint32_t bank = static_cast<uint32_t>(r & 1);
            uint64_t bankBase = bankBaseOf(c, bank);
            uint64_t slotSelf = bankBase + selfInGroup;
            if (r >= 2) {
                // 写前 guard：bank(r&1) 上轮(r-2)数据可能仍被慢核 == 轮询，须待全员到达 r-1
                // （他人最新 tag 在 bank (r-1)&1 上，≥ r-1 ⇒ 其已过 poll(r-2)）
                SplitPollGe(bankBaseOf(c, 1 - bank), rank, r - 1);
            }
            bool active = startM + r < endM;
            if (active) {
                // 跨采样轮 tmp 读改写守卫（同 legacy：PipeBarrier 全排空）
                PipeBarrier<PIPE_ALL>();
                LoadRefPt(static_cast<uint32_t>(old));
                bestVal = SEED_DIST;
                bestIdx = static_cast<int32_t>(subStart);
                for (uint32_t k0 = subStart; k0 < subEnd; k0 += CHUNK) {
                    int32_t valid = static_cast<int32_t>(subEnd - k0);
                    valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
                    float chunkBestVal;
                    int32_t chunkBestLocal;
                    ProcessChunk(k0, valid, chunkBestVal, chunkBestLocal);
                    int32_t chunkBestIdx = static_cast<int32_t>(k0) + chunkBestLocal;
                    // 跨 chunk 归并: 严格 > 才更新，并列取更小索引（spec ④，禁 >=）
                    if (chunkBestVal > bestVal) {
                        bestVal = chunkBestVal;
                        bestIdx = chunkBestIdx;
                    } else if (chunkBestVal == bestVal && chunkBestIdx < bestIdx) {
                        bestIdx = chunkBestIdx;
                    }
                }
                SplitArrive(slotSelf, r, bestVal, bestIdx);
                auto rawUb = SplitPollEq(bankBase, rank, r);
                float gVal;
                int32_t gIdx;
                SplitPollAndReduce(rawUb, rank, bestVal, bestIdx, gVal, gIdx);
                if (rank == 0) {
                    WriteIdxScalar(static_cast<uint32_t>(startM + r), gIdx);
                }
                old = gIdx; // 各核独立归并结果确定性一致 → old 全组一致
            } else {
                SplitArrive(slotSelf, r, SEED_DIST, 0);
                SplitPollOnly(bankBase, rank, r);
            }
        }
        // 最终屏障轮 r*=maxR+1：guard（他人 ≥ maxR ⇒ 已过 poll(maxR-1)）后覆写 bank r*&1 安全；
        // 本核等全员到达 r* 才能进退出段（⛔ 否则 tag 静止致掉队者死等）
        int32_t rStar = maxR + 1;
        uint32_t bankS = static_cast<uint32_t>(rStar & 1);
        SplitPollGe(bankBaseOf(c, 1 - bankS), rank, maxR);
        SplitArrive(bankBaseOf(c, bankS) + selfInGroup, rStar, SEED_DIST, 0);
        SplitPollOnly(bankBaseOf(c, bankS), rank, rStar);
        // ===== 退出屏障（MAGIC2 on init bank）：全员已过最终轮 poll 后才清零双 bank，
        // ⛔ 否则快核清零与掉队者仍在进行的最终轮轮询竞态（EXP-T8-11 同款） =====
        SplitArrive(initBank + selfInGroup, EXIT_MAGIC, 0.0f, 0);
        SplitPollOnly(initBank, rank, EXIT_MAGIC);
        // 清零自家双 bank 槽（下调用 init 屏障后 tag 从 0 脏值隔断、bank 为 0 ≠ 任何 r≥1）
        auto scratchF = scalarBuf_.Get<float>();
        auto scratchI = scalarBuf_.Get<int32_t>();
        for (uint32_t i = 0; i < 8; ++i) {
            scratchI.SetValue(CANDV_SLOT + i, 0);
        }
        SetFlag<HardEvent::S_MTE3>(smte3EvtID_);
        WaitFlag<HardEvent::S_MTE3>(smte3EvtID_);
        DataCopyPad(candGm_[(bankBaseOf(c, 0) + selfInGroup) * 8], scratchF[CANDV_SLOT], {1, 32, 0, 0, 0});
        DataCopyPad(candGm_[(bankBaseOf(c, 1) + selfInGroup) * 8], scratchF[CANDV_SLOT], {1, 32, 0, 0, 0});
    }

    __aicore__ inline void ProcessCloud(uint32_t c) {
        int32_t startN;
        int32_t endN;
        int32_t startM;
        int32_t endM;
        auto scratch = scalarBuf_.Get<int32_t>();
        if (c == 0) {
            startN = 0;
            startM = 0;
            DataCopyPad(scratch[OFFSET_SLOT], offsetGm_[0], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            endN = scratch.GetValue(OFFSET_SLOT);
            DataCopyPad(scratch[NEWOFF_SLOT], newOffsetGm_[0], {1, 4, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            endM = scratch.GetValue(NEWOFF_SLOT);
        } else {
            DataCopyPad(scratch[OFFSET_SLOT], offsetGm_[c - 1], {1, 8, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            startN = scratch.GetValue(OFFSET_SLOT);
            endN = scratch.GetValue(OFFSET_SLOT + 1);
            DataCopyPad(scratch[NEWOFF_SLOT], newOffsetGm_[c - 1], {1, 8, 0, 0, 0}, {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            startM = scratch.GetValue(NEWOFF_SLOT);
            endM = scratch.GetValue(NEWOFF_SLOT + 1);
        }

        // 种子 = 云首点（spec ②，对齐 cu:39 无条件写）
        WriteIdxScalar(static_cast<uint32_t>(startM), startN);
        int32_t old = startN;

        for (int32_t j = startM + 1; j < endM; ++j) {
            // 跨采样轮 tmp 读改写守卫（OD-45③: MTE3 写 GM→MTE2 读 GM 用 PipeBarrier 全排空，
            // ⛔ SetFlag/WaitFlag 跨管线在本机 AIV 实测挂死 diag6 对照）
            PipeBarrier<PIPE_ALL>();
            LoadRefPt(static_cast<uint32_t>(old));
            float bestVal = SEED_DIST;
            int32_t bestIdx = startN;
            for (uint32_t k0 = static_cast<uint32_t>(startN); k0 < static_cast<uint32_t>(endN); k0 += CHUNK) {
                int32_t valid = static_cast<int32_t>(endN - k0);
                valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
                float chunkBestVal;
                int32_t chunkBestLocal;
                ProcessChunk(k0, valid, chunkBestVal, chunkBestLocal);
                int32_t chunkBestIdx = static_cast<int32_t>(k0) + chunkBestLocal;
                // 跨 chunk 归并: 严格 > 才更新，并列取更小索引（spec ④，禁 >=）
                if (chunkBestVal > bestVal) {
                    bestVal = chunkBestVal;
                    bestIdx = chunkBestIdx;
                } else if (chunkBestVal == bestVal && chunkBestIdx < bestIdx) {
                    bestIdx = chunkBestIdx;
                }
            }
            WriteIdxScalar(static_cast<uint32_t>(j), bestIdx);
            old = bestIdx;
        }
    }

    // 单 chunk: GM(xyzT/tmp) → UB → 距离/min/有效掩码 → (max 值, 并列最小索引) 树归约 → tmp 回写
    // xyzT 为 (3, n) 转置布局（python 侧 t().contiguous()），三坐标各自 1D 连续搬运（⛔ 2D 跨块
    // DataCopyPad 的 srcStride 在本机 MTE2 上实测不生效——fps_drivingskill 案例同结论，故取转置布局）
    __aicore__ inline void ProcessChunk(uint32_t k0, int32_t valid, float &chunkBestVal, int32_t &chunkBestLocal) {
        auto lane = laneBuf_.Get<float>();
        auto maskUb = maskBuf_.Get<uint8_t>();
        auto dUb = dBuf_.Get<float>();

        // ---- MTE2: 三坐标分量数组（各 1D 连续）+ tmp 快照 ----
        LocalTensor<float> xyzUb = xyzQue_.AllocTensor<float>();
        DataCopyPad(xyzUb[0], xyzGm_[k0], {1, static_cast<uint32_t>(valid * 4), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK], xyzGm_[pointNum_ + k0], {1, static_cast<uint32_t>(valid * 4), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK * 2], xyzGm_[pointNum_ * 2 + k0], {1, static_cast<uint32_t>(valid * 4), 0, 0, 0},
            {true, 0, 0, 0});
        xyzQue_.EnQue(xyzUb);
        xyzUb = xyzQue_.DeQue<float>();
        LocalTensor<float> tmpIn = tmpInQue_.AllocTensor<float>();
        DataCopyPad(tmpIn[0], tmpGm_[k0], {1, static_cast<uint32_t>(valid * 4), 0, 0, 0}, {true, 0, 0, 0});
        tmpInQue_.EnQue(tmpIn);
        tmpIn = tmpInQue_.DeQue<float>();

        // ---- V: d = (x-x1)^2 + (y-y1)^2 + (z-z1)^2（与 golden 同序同精度，无 FMA）----
        LocalTensor<float> xSeg = xyzUb[0];
        LocalTensor<float> ySeg = xyzUb[CHUNK];
        LocalTensor<float> zSeg = xyzUb[CHUNK * 2];
        Duplicate(dUb, refX_, CHUNK);
        Sub(dUb, xSeg, dUb, CHUNK);
        Mul(dUb, dUb, dUb, CHUNK);
        auto wUb = treeValA_.Get<float>();
        Duplicate(wUb, refY_, CHUNK);
        Sub(wUb, ySeg, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK);
        Duplicate(wUb, refZ_, CHUNK);
        Sub(wUb, zSeg, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK);

        // ---- V: d2 = min(d, tmpIn)；无效 lane 置 -1（永不选中，spec ③④）----
        LocalTensor<float> tUb = tmpOutQue_.AllocTensor<float>();
        Min(tUb, dUb, tmpIn, CHUNK);
        Compares(maskUb, lane, static_cast<float>(valid), CMPMODE::LT, CHUNK);
        Select(tUb, maskUb, tUb, SEED_DIST, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
        xyzQue_.FreeTensor(xyzUb);
        tmpInQue_.FreeTensor(tmpIn);

        // ---- pass1: Max 树求 chunk 最大值（8 层 ping-pong；R3: 8 值标量收尾 → WholeReduceMax）----
        LocalTensor<float> srcV = tUb;
        auto dstV = treeValA_.Get<float>();
        bool dstIsA = true;
        uint32_t h = CHUNK / 2;
        while (h >= TREE_TAIL) {
            Max(dstV[0], srcV[0], srcV[h], static_cast<int32_t>(h));
            srcV = dstV;
            dstV = dstIsA ? treeValB_.Get<float>() : treeValA_.Get<float>();
            dstIsA = !dstIsA;
            h = h / 2;
        }
        // R3: WholeReduceMax 尾部已回退（split 路径每轮模式切换开销实测 > 8 值标量循环收益，
        // mid +4.2%，见 compare_r3 §权衡）；恢复标量收尾。V→S 守卫: PipeBarrier 全排空（OD-45③）
        PipeBarrier<PIPE_ALL>();
        float bestVal = srcV.GetValue(0);
        for (uint32_t i = 1; i < TREE_TAIL; ++i) {
            float v = srcV.GetValue(i);
            if (v > bestVal) {
                bestVal = v; // 严格 >（值语义，首现即最大值本身）
            }
        }

        // ---- pass2: (d2 == bestVal) ? laneIdx : FLT_MAX 的 Min 树 → 并列最小索引（spec ④，float 精确）----
        Compares(maskUb, tUb, bestVal, CMPMODE::EQ, CHUNK);
        auto idxCand = treeIdxA_.Get<float>();
        Select(idxCand, maskUb, lane, IDX_NONE, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
        LocalTensor<float> srcI = idxCand;
        auto dstI = treeIdxB_.Get<float>();
        bool dstIsIdxB = true;
        h = CHUNK / 2;
        while (h >= TREE_TAIL) {
            Min(dstI[0], srcI[0], srcI[h], static_cast<int32_t>(h));
            srcI = dstI;
            dstI = dstIsIdxB ? treeIdxA_.Get<float>() : treeIdxB_.Get<float>();
            dstIsIdxB = !dstIsIdxB;
            h = h / 2;
        }
        PipeBarrier<PIPE_ALL>();
        float bestLocalF = srcI.GetValue(0);
        for (uint32_t i = 1; i < TREE_TAIL; ++i) {
            float v = srcI.GetValue(i);
            if (v < bestLocalF) {
                bestLocalF = v; // 并列 lane 索引取最小；其余 lane 为 FLT_MAX 不影响
            }
        }
        chunkBestVal = bestVal;
        chunkBestLocal = static_cast<int32_t>(bestLocalF);

        // ---- MTE3: tmp 回写（仅 valid 个元素，无效 lane 不落 GM，spec ⑤）----
        tmpOutQue_.EnQue(tUb);
        tUb = tmpOutQue_.DeQue<float>();
        DataCopyPad(tmpGm_[k0], tUb[0], {1, static_cast<uint32_t>(valid * 4), 0, 0, 0});
        tmpOutQue_.FreeTensor(tUb);
    }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t cloudNum_;
    uint64_t usedCoreNum_;
    uint64_t pointNum_;
    uint64_t coresPerCloud_;
    uint64_t shiftAmt_;
    uint64_t tagBase_;

    GlobalTensor<float> xyzGm_;
    GlobalTensor<int32_t> offsetGm_;
    GlobalTensor<int32_t> newOffsetGm_;
    GlobalTensor<float> tmpGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> candGm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> tmpInQue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> tmpOutQue_;
    TBuf<TPosition::VECCALC> dBuf_;
    TBuf<TPosition::VECCALC> treeValA_;
    TBuf<TPosition::VECCALC> treeValB_;
    TBuf<TPosition::VECCALC> treeIdxA_;
    TBuf<TPosition::VECCALC> treeIdxB_;
    TBuf<TPosition::VECCALC> laneBuf_;    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;
    TBuf<TPosition::VECCALC> refBuf_;
    TBuf<TPosition::VECCALC> offBuf_;              // split: 全量 new_offset 读入 + 轮询区复用
    TQue<TPosition::VECIN, 1> candQue_;            // split: 候选原始读回区（每核 32B 独占扇区）
    TBuf<TPosition::VECCALC> candValBuf_;          // split: 归并 val staging（64 lane）
    TBuf<TPosition::VECCALC> candIdxBuf_;          // split: 归并 idx staging（64 lane）

    float refX_ = 0.0f;
    float refY_ = 0.0f;
    float refZ_ = 0.0f;

    TEventID svEvtID_;
    TEventID mte2SEvtID_;
    TEventID smte3EvtID_;
};

extern "C" __global__ __aicore__ void farthest_point_sampling(GM_ADDR xyz, GM_ADDR offset, GM_ADDR newOffset,
    GM_ADDR tmp, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(fpsTiling, tiling);
    TPipe pipe;
    FarthestPointSamplingKernel kernel(&pipe, xyz, offset, newOffset, tmp, idx, workspace, fpsTiling);
    kernel.Process();
}
