/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * collision_segment 算子 Kernel (V4 向量化)：对每个 (b, m, l, t) 计算 ego box
 * 到 polyline 各段的最小 SAT 距离。
 *
 * V4 设计：
 * - 输入 segPack 为 SoA 布局 [B, L, 5, N]（Python 预 pad 到 64 对齐），N=段数。
 * - 段循环全向量化：Adds/Muls/Add/Sub/Mul/Max/Min/Sqrt/Div/Compare/Select/ReduceMin。
 * - mask 组合用 Compare→Select(VSEL_TENSOR_TENSOR_MODE)→Min<float>。
 * - 预筛/相交应用用 Select（非算术掩码，避免 inf×0=NaN）。
 * - 角点投影用 Div，len2 预加 EPS 防零除。
 * - 所有 buffer 按 N_aligned = ceil(N/64)*64 分配。
 * - 流水线同步：MTE2→S, MTE2→V, S→MTE3, V→MTE2。
 * - latch 由 plugin 侧 at::cumsum 完成（不在 kernel 内）。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
constexpr float EPS = 1e-12f;
constexpr float SEG_LEN_MIN = 0.001f;
constexpr float CENTER_DIST_THRESHOLD = 10.0f;
constexpr float INF_SENTINEL = 3.4e38f;
} // namespace

class CollisionSegmentKernel {
  public:
    __aicore__ inline CollisionSegmentKernel() {}

    __aicore__ inline void Init(GM_ADDR ego, GM_ADDR polyline, GM_ADDR distance,
                                const CollisionSegmentTilingData *tilingData, TPipe *tmpPipe) {
        pipe_ = tmpPipe;
        uint32_t blockBytes = 32;
        dataAlign_ = blockBytes / sizeof(DTYPE_DISTANCE);

        B_ = tilingData->B; M_ = tilingData->M; L_ = tilingData->L;
        N_ = tilingData->N; T_ = tilingData->T;
        zeroCompatM_ = tilingData->zeroCompatM;
        defaultValue_ = tilingData->defaultValue;
        numLargeCores_ = tilingData->numLargeCores;
        numTasksPerLargeCore_ = tilingData->numTasksPerLargeCore;

        N_align_ = ((N_ + 63) / 64) * 64;
        if (N_align_ == 0) N_align_ = 64;

        uint32_t curBlockIdx = GetBlockIdx();
        if (curBlockIdx < numLargeCores_) {
            numTasksCurCore_ = numTasksPerLargeCore_;
            startOffset_ = numTasksPerLargeCore_ * curBlockIdx;
        } else {
            numTasksCurCore_ = numTasksPerLargeCore_ - 1;
            startOffset_ = numTasksPerLargeCore_ * numLargeCores_ +
                           numTasksCurCore_ * (curBlockIdx - numLargeCores_);
        }
        endOffset_ = startOffset_ + numTasksCurCore_;
        uint64_t totalTasks = static_cast<uint64_t>(B_) * M_ * L_ * T_;
        if (endOffset_ > totalTasks) endOffset_ = totalTasks;

        egoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_DISTANCE *>(ego),
                               static_cast<uint64_t>(B_) * M_ * T_ * 7);
        polylineGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_DISTANCE *>(polyline),
                                    static_cast<uint64_t>(B_) * L_ * 5 * N_);
        distanceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_DISTANCE *>(distance),
                                    totalTasks);

        cpInEgoParams_ = {1, static_cast<uint32_t>(7 * sizeof(DTYPE_DISTANCE)), 0, 0, 0};
        cpRowParams_ = {1, static_cast<uint32_t>(N_ * sizeof(DTYPE_DISTANCE)), 0, 0, 0};
        cpOutParams_ = {1, static_cast<uint32_t>(1 * sizeof(DTYPE_DISTANCE)), 0, 0, 0};
        cpPadExtParams_ = {false, 0, 0, 0};

        InitBuffer();
        GetLocalTensor();
    }

    __aicore__ inline void InitBuffer() {
        uint32_t na = N_align_ * sizeof(DTYPE_DISTANCE);
        pipe_->InitBuffer(egoBoxBuf_, dataAlign_ * sizeof(DTYPE_DISTANCE));
        pipe_->InitBuffer(segPackBuf_, 5 * na);
        pipe_->InitBuffer(resBuf_, dataAlign_ * sizeof(DTYPE_DISTANCE));
        pipe_->InitBuffer(axLBuf_, na);  pipe_->InitBuffer(ayLBuf_, na);
        pipe_->InitBuffer(bxLBuf_, na);  pipe_->InitBuffer(byLBuf_, na);
        pipe_->InitBuffer(segDxLBuf_, na); pipe_->InitBuffer(segDyLBuf_, na);
        pipe_->InitBuffer(len2Buf_, na);
        pipe_->InitBuffer(dA2Buf_, na);  pipe_->InitBuffer(dB2Buf_, na);
        pipe_->InitBuffer(resultBuf_, na);
        pipe_->InitBuffer(t1_, na); pipe_->InitBuffer(t2_, na);
        pipe_->InitBuffer(t3_, na); pipe_->InitBuffer(t4_, na);
        pipe_->InitBuffer(t5_, na); pipe_->InitBuffer(t6_, na);
        pipe_->InitBuffer(t7_, na); pipe_->InitBuffer(t8_, na);
        pipe_->InitBuffer(minCornerBuf_, na);
        pipe_->InitBuffer(zeroBuf_, na);   pipe_->InitBuffer(oneBuf_, na);
        pipe_->InitBuffer(epsBuf_, na);    pipe_->InitBuffer(infBuf_, na);
        pipe_->InitBuffer(segLenMinBuf_, na); pipe_->InitBuffer(centerDistBuf_, na);
        pipe_->InitBuffer(xMinBuf_, na);  pipe_->InitBuffer(xMaxBuf_, na);
        pipe_->InitBuffer(yMinBuf_, na);  pipe_->InitBuffer(yMaxBuf_, na);
        pipe_->InitBuffer(defaultBuf_, na);
        pipe_->InitBuffer(mask1_, N_align_); pipe_->InitBuffer(mask2_, N_align_);
        pipe_->InitBuffer(mask3_, N_align_);
        pipe_->InitBuffer(maskFloatBuf_, na);
        pipe_->InitBuffer(prefloatBuf_, na);
        pipe_->InitBuffer(scalarBuf_, dataAlign_ * sizeof(DTYPE_DISTANCE));
        pipe_->InitBuffer(reduceTmpBuf_, na);
    }

    __aicore__ inline void GetLocalTensor() {
        egoBoxLocalT_ = egoBoxBuf_.Get<DTYPE_DISTANCE>();
        segPack_ = segPackBuf_.Get<DTYPE_DISTANCE>();
        resLocalT_ = resBuf_.Get<DTYPE_DISTANCE>();
        axL_ = axLBuf_.Get<DTYPE_DISTANCE>();  ayL_ = ayLBuf_.Get<DTYPE_DISTANCE>();
        bxL_ = bxLBuf_.Get<DTYPE_DISTANCE>();  byL_ = byLBuf_.Get<DTYPE_DISTANCE>();
        segDxL_ = segDxLBuf_.Get<DTYPE_DISTANCE>(); segDyL_ = segDyLBuf_.Get<DTYPE_DISTANCE>();
        len2_ = len2Buf_.Get<DTYPE_DISTANCE>();
        dA2_ = dA2Buf_.Get<DTYPE_DISTANCE>();  dB2_ = dB2Buf_.Get<DTYPE_DISTANCE>();
        result_ = resultBuf_.Get<DTYPE_DISTANCE>();
        tmp1_ = t1_.Get<DTYPE_DISTANCE>(); tmp2_ = t2_.Get<DTYPE_DISTANCE>();
        tmp3_ = t3_.Get<DTYPE_DISTANCE>(); tmp4_ = t4_.Get<DTYPE_DISTANCE>();
        tmp5_ = t5_.Get<DTYPE_DISTANCE>(); tmp6_ = t6_.Get<DTYPE_DISTANCE>();
        tmp7_ = t7_.Get<DTYPE_DISTANCE>(); tmp8_ = t8_.Get<DTYPE_DISTANCE>();
        minCorner_ = minCornerBuf_.Get<DTYPE_DISTANCE>();
        zero_ = zeroBuf_.Get<DTYPE_DISTANCE>();   one_ = oneBuf_.Get<DTYPE_DISTANCE>();
        eps_ = epsBuf_.Get<DTYPE_DISTANCE>();     inf_ = infBuf_.Get<DTYPE_DISTANCE>();
        segLenMin_ = segLenMinBuf_.Get<DTYPE_DISTANCE>();
        centerDist_ = centerDistBuf_.Get<DTYPE_DISTANCE>();
        xMin_ = xMinBuf_.Get<DTYPE_DISTANCE>();  xMax_ = xMaxBuf_.Get<DTYPE_DISTANCE>();
        yMin_ = yMinBuf_.Get<DTYPE_DISTANCE>();  yMax_ = yMaxBuf_.Get<DTYPE_DISTANCE>();
        default_ = defaultBuf_.Get<DTYPE_DISTANCE>();
        mask1L_ = mask1_.Get<uint8_t>();  mask2L_ = mask2_.Get<uint8_t>();
        mask3L_ = mask3_.Get<uint8_t>();
        maskFloat_ = maskFloatBuf_.Get<DTYPE_DISTANCE>();
        prefloat_ = prefloatBuf_.Get<DTYPE_DISTANCE>();
        scalar_ = scalarBuf_.Get<DTYPE_DISTANCE>();
        reduceTmp_ = reduceTmpBuf_.Get<DTYPE_DISTANCE>();
    }

    __aicore__ inline void Process() {
        uint32_t na = N_align_;
        Duplicate<DTYPE_DISTANCE>(zero_, 0.0f, na);
        Duplicate<DTYPE_DISTANCE>(one_, 1.0f, na);
        Duplicate<DTYPE_DISTANCE>(eps_, EPS, na);
        Duplicate<DTYPE_DISTANCE>(inf_, INF_SENTINEL, na);
        Duplicate<DTYPE_DISTANCE>(segLenMin_, SEG_LEN_MIN, na);
        Duplicate<DTYPE_DISTANCE>(centerDist_, CENTER_DIST_THRESHOLD, na);
        Duplicate<DTYPE_DISTANCE>(default_, defaultValue_, na);
        Duplicate<DTYPE_DISTANCE>(segPack_, 0.0f, 5 * na);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        for (uint64_t task = startOffset_; task < endOffset_; ++task) {
            ProcessOneTask(task);
        }
    }

  private:
    __aicore__ inline void ComputeDistance(
        LocalTensor<DTYPE_DISTANCE> &axW, LocalTensor<DTYPE_DISTANCE> &ayW,
        LocalTensor<DTYPE_DISTANCE> &bxW, LocalTensor<DTYPE_DISTANCE> &byW,
        LocalTensor<DTYPE_DISTANCE> &validW,
        float egoX, float egoY, float halfL, float halfW, float cosT, float sinT, uint32_t na) {

        // ── 预筛 ──
        Sub<DTYPE_DISTANCE>(tmp1_, bxW, axW, na);
        Sub<DTYPE_DISTANCE>(tmp2_, byW, ayW, na);
        Mul<DTYPE_DISTANCE>(tmp3_, tmp1_, tmp1_, na);
        Mul<DTYPE_DISTANCE>(tmp4_, tmp2_, tmp2_, na);
        Add<DTYPE_DISTANCE>(tmp5_, tmp3_, tmp4_, na);
        Sqrt<DTYPE_DISTANCE>(tmp5_, tmp5_, na);
        Compare(mask1L_, tmp5_, segLenMin_, CMPMODE::GE, na);
        Select<DTYPE_DISTANCE, uint8_t>(maskFloat_, mask1L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);

        Add<DTYPE_DISTANCE>(tmp3_, axW, bxW, na);
        Muls<DTYPE_DISTANCE>(tmp3_, tmp3_, 0.5f, na);
        Add<DTYPE_DISTANCE>(tmp4_, ayW, byW, na);
        Muls<DTYPE_DISTANCE>(tmp4_, tmp4_, 0.5f, na);
        Adds<DTYPE_DISTANCE>(tmp3_, tmp3_, -egoX, na);
        Adds<DTYPE_DISTANCE>(tmp4_, tmp4_, -egoY, na);
        Mul<DTYPE_DISTANCE>(tmp5_, tmp3_, tmp3_, na);
        Mul<DTYPE_DISTANCE>(tmp6_, tmp4_, tmp4_, na);
        Add<DTYPE_DISTANCE>(tmp5_, tmp5_, tmp6_, na);
        Sqrt<DTYPE_DISTANCE>(tmp5_, tmp5_, na);
        Compare(mask2L_, tmp5_, centerDist_, CMPMODE::LT, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(maskFloat_, maskFloat_, tmp6_, na);
        Compare(mask2L_, validW, zero_, CMPMODE::NE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(maskFloat_, maskFloat_, tmp6_, na); // prefilterFloat

        // ── 旋转 ──
        Adds<DTYPE_DISTANCE>(tmp1_, axW, -egoX, na);
        Adds<DTYPE_DISTANCE>(tmp2_, ayW, -egoY, na);
        Muls<DTYPE_DISTANCE>(tmp3_, tmp1_, cosT, na);
        Muls<DTYPE_DISTANCE>(tmp4_, tmp2_, sinT, na);
        Add<DTYPE_DISTANCE>(axL_, tmp3_, tmp4_, na);
        Muls<DTYPE_DISTANCE>(tmp3_, tmp1_, -sinT, na);
        Muls<DTYPE_DISTANCE>(tmp4_, tmp2_, cosT, na);
        Add<DTYPE_DISTANCE>(ayL_, tmp3_, tmp4_, na);
        Adds<DTYPE_DISTANCE>(tmp1_, bxW, -egoX, na);
        Adds<DTYPE_DISTANCE>(tmp2_, byW, -egoY, na);
        Muls<DTYPE_DISTANCE>(tmp3_, tmp1_, cosT, na);
        Muls<DTYPE_DISTANCE>(tmp4_, tmp2_, sinT, na);
        Add<DTYPE_DISTANCE>(bxL_, tmp3_, tmp4_, na);
        Muls<DTYPE_DISTANCE>(tmp3_, tmp1_, -sinT, na);
        Muls<DTYPE_DISTANCE>(tmp4_, tmp2_, cosT, na);
        Add<DTYPE_DISTANCE>(byL_, tmp3_, tmp4_, na);
        Sub<DTYPE_DISTANCE>(segDxL_, bxL_, axL_, na);
        Sub<DTYPE_DISTANCE>(segDyL_, byL_, ayL_, na);
        Mul<DTYPE_DISTANCE>(tmp3_, segDxL_, segDxL_, na);
        Mul<DTYPE_DISTANCE>(tmp4_, segDyL_, segDyL_, na);
        Add<DTYPE_DISTANCE>(len2_, tmp3_, tmp4_, na);
        Adds<DTYPE_DISTANCE>(len2_, len2_, EPS, na);

        // ── 点-AABB 距离 ──
        Sub<DTYPE_DISTANCE>(tmp1_, xMin_, axL_, na);
        Max<DTYPE_DISTANCE>(tmp1_, tmp1_, zero_, na);
        Sub<DTYPE_DISTANCE>(tmp2_, axL_, xMax_, na);
        Max<DTYPE_DISTANCE>(tmp2_, tmp2_, zero_, na);
        Add<DTYPE_DISTANCE>(tmp3_, tmp1_, tmp2_, na);
        Mul<DTYPE_DISTANCE>(tmp1_, tmp3_, tmp3_, na);
        Sub<DTYPE_DISTANCE>(tmp4_, yMin_, ayL_, na);
        Max<DTYPE_DISTANCE>(tmp4_, tmp4_, zero_, na);
        Sub<DTYPE_DISTANCE>(tmp5_, ayL_, yMax_, na);
        Max<DTYPE_DISTANCE>(tmp5_, tmp5_, zero_, na);
        Add<DTYPE_DISTANCE>(tmp6_, tmp4_, tmp5_, na);
        Mul<DTYPE_DISTANCE>(tmp4_, tmp6_, tmp6_, na);
        Add<DTYPE_DISTANCE>(dA2_, tmp1_, tmp4_, na);
        Sub<DTYPE_DISTANCE>(tmp1_, xMin_, bxL_, na);
        Max<DTYPE_DISTANCE>(tmp1_, tmp1_, zero_, na);
        Sub<DTYPE_DISTANCE>(tmp2_, bxL_, xMax_, na);
        Max<DTYPE_DISTANCE>(tmp2_, tmp2_, zero_, na);
        Add<DTYPE_DISTANCE>(tmp3_, tmp1_, tmp2_, na);
        Mul<DTYPE_DISTANCE>(tmp1_, tmp3_, tmp3_, na);
        Sub<DTYPE_DISTANCE>(tmp4_, yMin_, byL_, na);
        Max<DTYPE_DISTANCE>(tmp4_, tmp4_, zero_, na);
        Sub<DTYPE_DISTANCE>(tmp5_, byL_, yMax_, na);
        Max<DTYPE_DISTANCE>(tmp5_, tmp5_, zero_, na);
        Add<DTYPE_DISTANCE>(tmp6_, tmp4_, tmp5_, na);
        Mul<DTYPE_DISTANCE>(tmp4_, tmp6_, tmp6_, na);
        Add<DTYPE_DISTANCE>(dB2_, tmp1_, tmp4_, na);

        // ── SAT 相交判定 ──
        Min<DTYPE_DISTANCE>(tmp1_, axL_, bxL_, na);
        Max<DTYPE_DISTANCE>(tmp2_, axL_, bxL_, na);
        Compare(mask2L_, tmp1_, xMax_, CMPMODE::LE, na);
        Select<DTYPE_DISTANCE, uint8_t>(prefloat_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Compare(mask2L_, tmp2_, xMin_, CMPMODE::GE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(prefloat_, prefloat_, tmp6_, na);

        Min<DTYPE_DISTANCE>(tmp1_, ayL_, byL_, na);
        Max<DTYPE_DISTANCE>(tmp2_, ayL_, byL_, na);
        Compare(mask2L_, tmp1_, yMax_, CMPMODE::LE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(prefloat_, prefloat_, tmp6_, na);
        Compare(mask2L_, tmp2_, yMin_, CMPMODE::GE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(prefloat_, prefloat_, tmp6_, na);

        Mul<DTYPE_DISTANCE>(tmp3_, ayL_, segDxL_, na);
        Mul<DTYPE_DISTANCE>(tmp4_, axL_, segDyL_, na);
        Sub<DTYPE_DISTANCE>(tmp5_, tmp3_, tmp4_, na);
        Muls<DTYPE_DISTANCE>(tmp3_, segDxL_, -halfW, na);
        Muls<DTYPE_DISTANCE>(tmp4_, segDyL_, halfL, na);
        Add<DTYPE_DISTANCE>(tmp6_, tmp3_, tmp4_, na);
        Muls<DTYPE_DISTANCE>(tmp3_, segDxL_, halfW, na);
        Add<DTYPE_DISTANCE>(tmp7_, tmp3_, tmp4_, na);
        Muls<DTYPE_DISTANCE>(tmp4_, segDyL_, -halfL, na);
        Muls<DTYPE_DISTANCE>(tmp8_, segDxL_, -halfW, na);
        Add<DTYPE_DISTANCE>(tmp8_, tmp8_, tmp4_, na);
        Add<DTYPE_DISTANCE>(tmp3_, tmp3_, tmp4_, na);
        Min<DTYPE_DISTANCE>(tmp1_, tmp6_, tmp7_, na);
        Min<DTYPE_DISTANCE>(tmp2_, tmp8_, tmp3_, na);
        Min<DTYPE_DISTANCE>(tmp1_, tmp1_, tmp2_, na);
        Max<DTYPE_DISTANCE>(tmp2_, tmp6_, tmp7_, na);
        Max<DTYPE_DISTANCE>(tmp4_, tmp8_, tmp3_, na);
        Max<DTYPE_DISTANCE>(tmp2_, tmp2_, tmp4_, na);
        Compare(mask2L_, tmp5_, tmp1_, CMPMODE::GE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(prefloat_, prefloat_, tmp6_, na);
        Compare(mask2L_, tmp5_, tmp2_, CMPMODE::LE, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp6_, mask2L_, one_, zero_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Min<DTYPE_DISTANCE>(prefloat_, prefloat_, tmp6_, na);

        // ── 角点距离（4 角点循环）──
        Duplicate<DTYPE_DISTANCE>(minCorner_, INF_SENTINEL, na);
        float cornerXArr[4] = {-halfL, -halfL, halfL, halfL};
        float cornerYArr[4] = {-halfW, halfW, -halfW, halfW};
        for (int i = 0; i < 4; ++i) {
            float cx = cornerXArr[i];
            float cy = cornerYArr[i];
            Adds<DTYPE_DISTANCE>(tmp1_, axL_, -cx, na);
            Adds<DTYPE_DISTANCE>(tmp2_, ayL_, -cy, na);
            Mul<DTYPE_DISTANCE>(tmp3_, tmp1_, segDxL_, na);
            Mul<DTYPE_DISTANCE>(tmp4_, tmp2_, segDyL_, na);
            Add<DTYPE_DISTANCE>(tmp5_, tmp3_, tmp4_, na);
            Muls<DTYPE_DISTANCE>(tmp5_, tmp5_, -1.0f, na);
            Div<DTYPE_DISTANCE>(tmp3_, tmp5_, len2_, na);
            Max<DTYPE_DISTANCE>(tmp3_, tmp3_, zero_, na);
            Min<DTYPE_DISTANCE>(tmp3_, tmp3_, one_, na);
            Mul<DTYPE_DISTANCE>(tmp6_, tmp3_, segDxL_, na);
            Add<DTYPE_DISTANCE>(tmp7_, axL_, tmp6_, na);
            Mul<DTYPE_DISTANCE>(tmp6_, tmp3_, segDyL_, na);
            Add<DTYPE_DISTANCE>(tmp8_, ayL_, tmp6_, na);
            Adds<DTYPE_DISTANCE>(tmp7_, tmp7_, -cx, na);
            Mul<DTYPE_DISTANCE>(tmp3_, tmp7_, tmp7_, na);
            Adds<DTYPE_DISTANCE>(tmp8_, tmp8_, -cy, na);
            Mul<DTYPE_DISTANCE>(tmp4_, tmp8_, tmp8_, na);
            Add<DTYPE_DISTANCE>(tmp3_, tmp3_, tmp4_, na);
            Min<DTYPE_DISTANCE>(minCorner_, minCorner_, tmp3_, na);
        }

        // ── 合并 ──
        Min<DTYPE_DISTANCE>(tmp1_, dA2_, dB2_, na);
        Min<DTYPE_DISTANCE>(tmp1_, tmp1_, minCorner_, na);
        Max<DTYPE_DISTANCE>(tmp1_, tmp1_, zero_, na);
        Sqrt<DTYPE_DISTANCE>(tmp1_, tmp1_, na);

        Compare(mask2L_, prefloat_, zero_, CMPMODE::GT, na);
        Select<DTYPE_DISTANCE, uint8_t>(result_, mask2L_, zero_, tmp1_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
        Compare(mask1L_, maskFloat_, zero_, CMPMODE::GT, na);
        Select<DTYPE_DISTANCE, uint8_t>(tmp3_, mask1L_, result_, default_,
                                        SELMODE::VSEL_TENSOR_TENSOR_MODE, na);
    }

    __aicore__ inline void ProcessOneTask(uint64_t task) {
        uint32_t t = static_cast<uint32_t>(task % T_);
        uint64_t tmpL = task / T_;
        uint32_t l = static_cast<uint32_t>(tmpL % L_);
        uint64_t tmpM = tmpL / L_;
        uint32_t m = static_cast<uint32_t>(tmpM % M_);
        uint32_t b = static_cast<uint32_t>(tmpM / M_);
        uint32_t na = N_align_;

        // Load ego + segPack (all MTE2 first)
        uint64_t egoBase = (static_cast<uint64_t>(b) * M_ + m) * T_ + t;
        DataCopyPad(egoBoxLocalT_, egoGm_[egoBase * 7], cpInEgoParams_, cpPadExtParams_);
        uint64_t polyBase = (static_cast<uint64_t>(b) * L_ + l) * 5 * N_;
        LocalTensor<DTYPE_DISTANCE> axW = segPack_;
        LocalTensor<DTYPE_DISTANCE> ayW = segPack_[na];
        LocalTensor<DTYPE_DISTANCE> bxW = segPack_[2 * na];
        LocalTensor<DTYPE_DISTANCE> byW = segPack_[3 * na];
        LocalTensor<DTYPE_DISTANCE> validW = segPack_[4 * na];
        DataCopyPad(axW, polylineGm_[polyBase], cpRowParams_, cpPadExtParams_);
        DataCopyPad(ayW, polylineGm_[polyBase + N_], cpRowParams_, cpPadExtParams_);
        DataCopyPad(bxW, polylineGm_[polyBase + 2 * N_], cpRowParams_, cpPadExtParams_);
        DataCopyPad(byW, polylineGm_[polyBase + 3 * N_], cpRowParams_, cpPadExtParams_);
        DataCopyPad(validW, polylineGm_[polyBase + 4 * N_], cpRowParams_, cpPadExtParams_);

        SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
        float egoX = egoBoxLocalT_.GetValue(0);
        float egoY = egoBoxLocalT_.GetValue(1);
        float halfL = egoBoxLocalT_.GetValue(3) * 0.5f;
        float halfW = egoBoxLocalT_.GetValue(4) * 0.5f;
        float cosT = egoBoxLocalT_.GetValue(5);
        float sinT = egoBoxLocalT_.GetValue(6);

        Duplicate<DTYPE_DISTANCE>(xMin_, -halfL, na);
        Duplicate<DTYPE_DISTANCE>(xMax_, halfL, na);
        Duplicate<DTYPE_DISTANCE>(yMin_, -halfW, na);
        Duplicate<DTYPE_DISTANCE>(yMax_, halfW, na);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

        ComputeDistance(axW, ayW, bxW, byW, validW, egoX, egoY, halfL, halfW, cosT, sinT, na);

        ReduceMin<DTYPE_DISTANCE>(scalar_, tmp3_, reduceTmp_, static_cast<int32_t>(na), false);
        float best = scalar_.GetValue(0);
        if (zeroCompatM_ > 0.0f) {
            best = (best - zeroCompatM_ > 0.0f) ? (best - zeroCompatM_) : 0.0f;
        }
        resLocalT_.SetValue(0, best);
        SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(distanceGm_[task], resLocalT_, cpOutParams_);
        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    }

  protected:
    TPipe *pipe_;
    GlobalTensor<DTYPE_DISTANCE> egoGm_, polylineGm_, distanceGm_;
    TBuf<TPosition::VECCALC> egoBoxBuf_, segPackBuf_, resBuf_;
    TBuf<TPosition::VECCALC> axLBuf_, ayLBuf_, bxLBuf_, byLBuf_;
    TBuf<TPosition::VECCALC> segDxLBuf_, segDyLBuf_, len2Buf_;
    TBuf<TPosition::VECCALC> dA2Buf_, dB2Buf_, resultBuf_;
    TBuf<TPosition::VECCALC> t1_, t2_, t3_, t4_, t5_, t6_, t7_, t8_;
    TBuf<TPosition::VECCALC> minCornerBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_, oneBuf_, epsBuf_, infBuf_;
    TBuf<TPosition::VECCALC> segLenMinBuf_, centerDistBuf_;
    TBuf<TPosition::VECCALC> xMinBuf_, xMaxBuf_, yMinBuf_, yMaxBuf_, defaultBuf_;
    TBuf<TPosition::VECCALC> mask1_, mask2_, mask3_;
    TBuf<TPosition::VECCALC> maskFloatBuf_, prefloatBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_, reduceTmpBuf_;

    LocalTensor<DTYPE_DISTANCE> egoBoxLocalT_, segPack_, resLocalT_;
    LocalTensor<DTYPE_DISTANCE> axL_, ayL_, bxL_, byL_;
    LocalTensor<DTYPE_DISTANCE> segDxL_, segDyL_, len2_;
    LocalTensor<DTYPE_DISTANCE> dA2_, dB2_, result_;
    LocalTensor<DTYPE_DISTANCE> tmp1_, tmp2_, tmp3_, tmp4_, tmp5_, tmp6_, tmp7_, tmp8_;
    LocalTensor<DTYPE_DISTANCE> minCorner_;
    LocalTensor<DTYPE_DISTANCE> zero_, one_, eps_, inf_;
    LocalTensor<DTYPE_DISTANCE> segLenMin_, centerDist_;
    LocalTensor<DTYPE_DISTANCE> xMin_, xMax_, yMin_, yMax_, default_;
    LocalTensor<DTYPE_DISTANCE> maskFloat_, prefloat_;
    LocalTensor<uint8_t> mask1L_, mask2L_, mask3L_;
    LocalTensor<DTYPE_DISTANCE> scalar_, reduceTmp_;

    uint32_t B_, M_, L_, N_, T_, dataAlign_, N_align_;
    uint32_t numLargeCores_;
    uint64_t numTasksPerLargeCore_, numTasksCurCore_, startOffset_, endOffset_;
    float zeroCompatM_, defaultValue_;
    DataCopyExtParams cpInEgoParams_, cpRowParams_, cpOutParams_;
    DataCopyPadExtParams<DTYPE_DISTANCE> cpPadExtParams_;
};

extern "C" __global__ __aicore__ void collision_segment(GM_ADDR ego_traj, GM_ADDR polyline, GM_ADDR mask,
                                                          GM_ADDR distance, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(0)) {
        CollisionSegmentKernel op;
        op.Init(ego_traj, polyline, distance, &tilingData, &pipe);
        op.Process();
    }
}
