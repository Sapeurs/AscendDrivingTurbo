/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
 
namespace AscendC {
 
static constexpr int32_t DVR_MAX_D = 1446;
static constexpr int32_t BATCH_SIZE = 128;
static constexpr int B = BATCH_SIZE;
 
static constexpr int32_t MAX_STEPS_IN_UB = 1446;
static constexpr int32_t CUM_PER_STEP = 8;
static constexpr int32_t OFF_CUMSD    = 0;
static constexpr int32_t OFF_CUMSDERR = 1;
static constexpr int32_t OFF_VX       = 2;
static constexpr int32_t OFF_VY       = 3;
static constexpr int32_t OFF_VZ       = 4;
static constexpr int32_t OFF_DELTA    = 5;
static constexpr int32_t TRAJ_STRIDE = MAX_STEPS_IN_UB * CUM_PER_STEP;
static constexpr int32_t PER_LANE_FLOATS = TRAJ_STRIDE + MAX_STEPS_IN_UB;
static constexpr int32_t PER_LANE_ALIGNED = ((PER_LANE_FLOATS + 7) / 8) * 8;
static constexpr int32_t PER_CORE_TRAJ_FLOATS = BATCH_SIZE * PER_LANE_ALIGNED;
static constexpr int32_t PER_CORE_ALIGNED_FLOATS =
    ((PER_CORE_TRAJ_FLOATS * sizeof(float) + 31) / 32) * 32 / sizeof(float);
 
// Final state layout (after trajectory section, per core)
static constexpr int32_t OFF_F_EXPNEG    = 0;
static constexpr int32_t OFF_F_CUMSDERR  = 1;
static constexpr int32_t OFF_F_MAXDVAL   = 2;
static constexpr int32_t OFF_F_STEPCOUNT = 3;
static constexpr int32_t OFF_F_BIDX      = 4;
static constexpr int32_t OFF_F_TIDX      = 5;
static constexpr int32_t OFF_F_VALIDF    = 6;
static constexpr int32_t FINAL_STATE_FLOATS = B * 7;
static constexpr int32_t PER_CORE_TOTAL_FLOATS = PER_CORE_ALIGNED_FLOATS + FINAL_STATE_FLOATS;
 
template<typename T>
class DVRRenderKernel {
public:
    __aicore__ inline DVRRenderKernel() = delete;
    __aicore__ inline ~DVRRenderKernel() = default;
 
    __aicore__ inline DVRRenderKernel(
        GM_ADDR sigma, GM_ADDR origin, GM_ADDR points, GM_ADDR tindex,
        GM_ADDR predDist, GM_ADDR gtDist, GM_ADDR pathBuf, GM_ADDR workspace,
        const DVRRenderTilingData* t, TPipe* pipe)
        : pipe_(pipe), blkIdx_(GetBlockIdx())
    {
        InitTask(t);
        InitGM(sigma, origin, points, tindex, predDist, gtDist, pathBuf);
        InitBuffer();
    }
 
    __aicore__ inline void Process()
    {
        int32_t startRay = taskStartIdx_ * static_cast<int32_t>(rayBatchSize_);
        int32_t endRay   = taskEndIdx_   * static_cast<int32_t>(rayBatchSize_);
        if (endRay > static_cast<int32_t>(totalRays_)) {
            endRay = static_cast<int32_t>(totalRays_);
        }
        for (int32_t bs = startRay; bs < endRay; bs += BATCH_SIZE) {
            int32_t actual = endRay - bs;
            if (actual > BATCH_SIZE) actual = BATCH_SIZE;
            int32_t localBatchIdx = (bs - startRay) / BATCH_SIZE;
            batchOffset_ = static_cast<uint64_t>(taskStartIdx_ + localBatchIdx) * PER_CORE_TOTAL_FLOATS;
            CopyIn(bs, actual);
            Compute(actual);
            CopyOut(actual, bs);
        }
    }
 
private:
    __aicore__ inline void InitTask(const DVRRenderTilingData* t)
    {
        N_ = t->N;  M_ = t->M;  T_ = t->T;
        gridH_ = t->gridH;  gridL_ = t->gridL;  gridW_ = t->gridW;
        maxD_ = t->maxD;
        totalRays_ = t->totalRays;
        rayBatchSize_ = t->rayBatchSize;
        // Load-balanced task split: blkIdx < tail → one extra task
        uint64_t avg = t->avgTaskNum;
        uint64_t tail = t->tailTaskNum;
        if (static_cast<uint64_t>(blkIdx_) < tail) {
            taskStartIdx_ = blkIdx_ * (avg + 1);
            taskEndIdx_   = taskStartIdx_ + avg + 1;
        } else {
            taskStartIdx_ = blkIdx_ * avg + tail;
            taskEndIdx_   = taskStartIdx_ + avg;
        }
    }
 
    __aicore__ inline void InitGM(
        GM_ADDR sigma, GM_ADDR origin, GM_ADDR points, GM_ADDR tindex,
        GM_ADDR predDist, GM_ADDR gtDist, GM_ADDR pathBuf)
    {
        sigmaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(sigma));
        originGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(origin));
        pointsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(points));
        tindexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tindex));
        predDistGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(predDist));
        gtDistGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gtDist));
        pathBufGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pathBuf));
    }
 
    __aicore__ inline void InitBuffer()
    {
        pipe_->InitBuffer(tindexBuf_,    B * sizeof(int32_t));
        pipe_->InitBuffer(pointsBuf_,     B * 3 * sizeof(float));
        pipe_->InitBuffer(coordBuf_,       6 * B * sizeof(float));   // vx,vy,vz,stepX,stepY,stepZ
        pipe_->InitBuffer(idxBuf_,        2 * B * sizeof(int32_t));  // bIdx, tIdx
        pipe_->InitBuffer(tmaxBuf_,       6 * B * sizeof(float));   // tMaxX..tDeltaZ
        pipe_->InitBuffer(stateBuf_,      7 * B * sizeof(float));    // cumSd,cumSdErr,lastD,predDist,maxDVal,gtDist,expNegCumSd
        pipe_->InitBuffer(originBuf_,      3 * B * sizeof(float));    // ox,oy,oz (dedicated, not overwritten by VecComputeTMax)
        pipe_->InitBuffer(maskBuf_,       4 * B * sizeof(float));    // activeF,wasInsideF,maxDSetF,validF
        pipe_->InitBuffer(scratchBuf_,   14 * B * sizeof(float));   // tMin,delta,sd,sigmaVal,insideF,curInsideF,
                                                                     // exitF,pdF,xMinF,yMinF,zMinF,f1,f2,f3
        pipe_->InitBuffer(constBuf_,      1 * B * sizeof(float));    // ones_ (precomputed 1.0)
        pipe_->InitBuffer(u8Buf_,         1 * B * sizeof(uint8_t));  // cmpMask
        pipe_->InitBuffer(halfBuf_,       3 * B * sizeof(half));     // h0(1.0),h1(scratch),h2(-1.0)
        pipe_->InitBuffer(outBuf_,        B * sizeof(float));
        pipe_->InitBuffer(stepCountBuf_,  B * sizeof(int32_t));     // per-lane trajectory step count
 
        cpInEvtId_  = pipe_->FetchEventID(HardEvent::MTE2_V);
        cpOutEvtId_ = pipe_->FetchEventID(HardEvent::V_MTE3);
        vMte2EvtId_ = pipe_->FetchEventID(HardEvent::V_MTE2);
        mte3EvtId_  = pipe_->FetchEventID(HardEvent::MTE3_V);
        vSEvtId_    = pipe_->FetchEventID(HardEvent::V_S);
        svEvtId_    = pipe_->FetchEventID(HardEvent::S_V);
 
        tindexLocal_ = tindexBuf_.Get<int32_t>();
        ptsLocal_    = pointsBuf_.Get<float>();
        outLocal_    = outBuf_.Get<float>();
 
        auto co = coordBuf_.Get<float>();
        vxF_ = co[0 * B]; vyF_ = co[1 * B]; vzF_ = co[2 * B];
        stepXF_ = co[3 * B]; stepYF_ = co[4 * B]; stepZF_ = co[5 * B];
 
        auto id = idxBuf_.Get<int32_t>();
        bIdxLocal_ = id[0 * B];
        tIdxLocal_ = id[1 * B];
 
        auto tm = tmaxBuf_.Get<float>();
        tMaxX_ = tm[0 * B]; tMaxY_ = tm[1 * B]; tMaxZ_ = tm[2 * B];
        tDeltaX_ = tm[3 * B]; tDeltaY_ = tm[4 * B]; tDeltaZ_ = tm[5 * B];
 
        auto st = stateBuf_.Get<float>();
        cumSd_ = st[0 * B]; cumSdErr_ = st[1 * B]; lastD_ = st[2 * B];
        predDist_ = st[3 * B]; maxDVal_ = st[4 * B]; gtDist_ = st[5 * B]; expNegCumSd_ = st[6 * B];
 
        auto og = originBuf_.Get<float>();
        ox_ = og[0 * B]; oy_ = og[1 * B]; oz_ = og[2 * B];
 
        auto mf = maskBuf_.Get<float>();
        activeF_ = mf[0 * B]; wasInsideF_ = mf[1 * B]; maxDSetF_ = mf[2 * B]; validF_ = mf[3 * B];
 
        auto sc = scratchBuf_.Get<float>();
        tMin_ = sc[0 * B]; delta_ = sc[1 * B]; sd_ = sc[2 * B]; sigmaVal_ = sc[3 * B];
        insideF_ = sc[4 * B]; curInsideF_ = sc[5 * B];
        exitF_ = sc[6 * B]; pdF_ = sc[7 * B];
        xMinF_ = sc[8 * B]; yMinF_ = sc[9 * B]; zMinF_ = sc[10 * B];
        f1_ = sc[11 * B]; f2_ = sc[12 * B]; f3_ = sc[13 * B];
 
        auto u8 = u8Buf_.Get<uint8_t>();
        cmpMask_ = u8[0 * B];
 
        auto h = halfBuf_.Get<half>();
        h0_ = h[0 * B]; h1_ = h[1 * B]; h2_ = h[2 * B];
 
        stepCount_ = stepCountBuf_.Get<int32_t>();
 
        // Precompute constant half tensors (reused every step)
        Duplicate(h0_, (half)1.0f, B);
        Duplicate(h2_, (half)-1.0f, B);
        // Precompute constant ones tensor (reused every step instead of Duplicate)
        ones_ = constBuf_.Get<float>();
        Duplicate(ones_, (T)1.0f, B);
    }
 
    // =========================================================================
    // CopyIn: load GM → UB, init per-lane state
    // =========================================================================
    __aicore__ inline void CopyIn(int32_t batchStart, int32_t actualBatch)
    {
        int32_t alignedN = AlignUp(actualBatch, B32_DATA_NUM_PER_BLOCK);
 
        SetFlag<HardEvent::V_MTE2>(vMte2EvtId_);
        WaitFlag<HardEvent::V_MTE2>(vMte2EvtId_);
 
        DataCopy(tindexLocal_, tindexGm_[batchStart], alignedN);
        DataCopy(ptsLocal_, pointsGm_[batchStart * 3], alignedN * 3);
 
        SetFlag<HardEvent::MTE2_V>(cpInEvtId_);
        WaitFlag<HardEvent::MTE2_V>(cpInEvtId_);
 
        // Init masks and accumulators
        Duplicate(activeF_,     (T)0, B);
        Duplicate(validF_,       (T)0, B);
        Duplicate(wasInsideF_,   (T)0, B);
        Duplicate(maxDSetF_,     (T)0, B);
        // Zero direction/origin for all lanes (replaces scalar padding zero loop)
        Duplicate(tMin_,         (T)0, B);
        Duplicate(delta_,        (T)0, B);
        Duplicate(sd_,           (T)0, B);
        Duplicate(ox_,           (T)0, B);
        Duplicate(oy_,           (T)0, B);
        Duplicate(oz_,           (T)0, B);
        // Zero stepCount via float view (0.0f bit pattern = int32 0)
        {
            LocalTensor<float> scF = stepCountBuf_.Get<float>();
            Duplicate(scF, (float)0, B);
        }
 
        // Per-lane setup (scalar loop over actualBatch only)
        for (int i = 0; i < actualBatch; ++i) {
            int32_t rayIdx = batchStart + i;
            int32_t b = rayIdx / static_cast<int32_t>(M_);
            int32_t tRaw = tindexLocal_.GetValue(i);
            if (tRaw < 0) continue;  // invalid ray: validF stays 0
            int32_t t = 0;
            if (T_ > 1) t = (tRaw >= static_cast<int32_t>(T_)) ? T_ - 1 : tRaw;
 
            uint64_t orgOff = (static_cast<uint64_t>(b) * T_ + t) * 3;
            T xo = originGm_.GetValue(orgOff);
            T yo = originGm_.GetValue(orgOff + 1);
            T zo = originGm_.GetValue(orgOff + 2);
            T xe = ptsLocal_.GetValue(i * 3);
            T ye = ptsLocal_.GetValue(i * 3 + 1);
            T ze = ptsLocal_.GetValue(i * 3 + 2);
 
            tMin_.SetValue(i, xe - xo);            // dx = end - origin
            delta_.SetValue(i, ye - yo);           // dy
            sd_.SetValue(i, ze - zo);             // dz
            ox_.SetValue(i, xo);                   // origin x (dedicated, not overwritten)
            oy_.SetValue(i, yo);                   // origin y
            oz_.SetValue(i, zo);                   // origin z
 
            bIdxLocal_.SetValue(i, b);
            tIdxLocal_.SetValue(i, t);
            activeF_.SetValue(i, (T)1);
            validF_.SetValue(i, (T)1);
        }
        // Padding lanes already zeroed by Duplicate above — no scalar loop needed
 
        // S_V sync: ensure scalar SetValue writes are visible to VecInitDDA vector reads
        SetFlag<HardEvent::S_V>(svEvtId_);
        WaitFlag<HardEvent::S_V>(svEvtId_);
 
        VecInitDDA();
    }
 
    // =========================================================================
    // VecInitDDA: compute gtDist, normalize direction, init DDA params
    // =========================================================================
    __aicore__ inline void VecInitDDA()
    {
        // --- gtDist = sqrt(dx²+dy²+dz²+1e-12) with 2 Newton refines ---
        // f3_ = len2 = dx²+dy²+dz²+1e-12
        Mul(f3_, tMin_, tMin_, B);        // dx²
        Mul(f2_, delta_, delta_, B);       // dy²
        Add(f3_, f3_, f2_, B);
        Mul(f2_, sd_, sd_, B);            // dz²
        Add(f3_, f3_, f2_, B);
        Adds(f3_, f3_, (T)1e-12, B);
        // gtDist = sqrt(len2)
        Sqrt(gtDist_, f3_, B);
        // Newton: gt = (gt + len2/gt)*0.5  (×2)
        Div(f2_, f3_, gtDist_, B);
        Add(gtDist_, gtDist_, f2_, B);
        Muls(gtDist_, gtDist_, (T)0.5f, B);
        Div(f2_, f3_, gtDist_, B);
        Add(gtDist_, gtDist_, f2_, B);
        Muls(gtDist_, gtDist_, (T)0.5f, B);
        // maxDVal = gtDist
        Adds(maxDVal_, gtDist_, (T)0, B);
 
        // --- normalize direction: dx,dy,dz /= gtDist ---
        // f2_ = ones / gtDist = 1/gtDist (reuse precomputed ones_ instead of Duplicate)
        Div(f2_, ones_, gtDist_, B);
        Mul(tMin_, tMin_, f2_, B);        // dx (normalized)
        Mul(delta_, delta_, f2_, B);      // dy
        Mul(sd_, sd_, f2_, B);            // dz
 
        // --- voxel coords: vx=trunc(xo), vy=trunc(yo), vz=trunc(zo) ---
        // Scalar: int32_t vx = static_cast<int32_t>(xo);  (truncation, NO clamping)
        // For positive origins, Floor == truncation
        Floor(vxF_, ox_, B);
        Floor(vyF_, oy_, B);
        Floor(vzF_, oz_, B);
 
        // --- step = (dir<0) ? -1 : 1 ---
        // h2_ pre-set to (half)-1.0 in InitBuffer
        CompareScalar(cmpMask_, tMin_, (T)0.0f, CMPMODE::LT, B);
        Select(h1_, cmpMask_, h2_, (half)1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
        Cast(stepXF_, h1_, RoundMode::CAST_NONE, B);
 
        CompareScalar(cmpMask_, delta_, (T)0.0f, CMPMODE::LT, B);
        Select(h1_, cmpMask_, h2_, (half)1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
        Cast(stepYF_, h1_, RoundMode::CAST_NONE, B);
 
        CompareScalar(cmpMask_, sd_, (T)0.0f, CMPMODE::LT, B);
        Select(h1_, cmpMask_, h2_, (half)1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
        Cast(stepZF_, h1_, RoundMode::CAST_NONE, B);
 
        // --- tMax and tDelta per axis ---
        // Uses dedicated ox_/oy_/oz_ (not overwritten by VecComputeTMax scratch)
        VecComputeTMax(vxF_, stepXF_, ox_, tMin_, tMaxX_, tDeltaX_);
        VecComputeTMax(vyF_, stepYF_, oy_, delta_, tMaxY_, tDeltaY_);
        VecComputeTMax(vzF_, stepZF_, oz_, sd_,    tMaxZ_, tDeltaZ_);
 
        // --- reset rendering state ---
        Duplicate(cumSd_,      (T)0, B);
        Duplicate(cumSdErr_,   (T)0, B);
        Duplicate(lastD_,      (T)0, B);
        Duplicate(predDist_,   (T)0, B);
        Duplicate(expNegCumSd_,(T)1, B);
    }
 
    // tMax = (d!=0) ? (v + (step>0?1:0) - orig)/d : 65000
    // tDelta = (d!=0) ? step/d : 65000
    // Uses 65000 as finite "inf" to avoid 0*INF=NaN
    __aicore__ inline void VecComputeTMax(
        LocalTensor<float>& vLocal, LocalTensor<float>& stepLocal,
        LocalTensor<float>& origLocal, LocalTensor<float>& dLocal,
        LocalTensor<float>& tMaxLocal, LocalTensor<float>& tDeltaLocal)
    {
        // fd = (d != 0) ? 1 : 0
        CompareScalar(cmpMask_, dLocal, (T)0.0f, CMPMODE::NE, B);
        MaskToOne(f3_, cmpMask_);                          // fd
        // nextB = v + (step>0 ? 1 : 0)
        CompareScalar(cmpMask_, stepLocal, (T)0.0f, CMPMODE::GT, B);
        MaskToOne(f1_, cmpMask_);
        Add(f1_, vLocal, f1_, B);                          // nextB
        // val = (nextB - orig)/d, clamped
        Sub(f2_, f1_, origLocal, B);
        Div(f1_, f2_, dLocal, B);
        Mins(f1_, f1_, (T)65000.0f, B);
        // tMax = val*fd + 65000*(1-fd)
        Mul(tMaxLocal, f1_, f3_, B);
        Sub(f2_, ones_, f3_, B);                           // 1-fd
        Muls(f2_, f2_, (T)65000.0f, B);
        Add(tMaxLocal, tMaxLocal, f2_, B);
        // tDelta = (step/d)*fd + 65000*(1-fd)
        Div(f1_, stepLocal, dLocal, B);
        Mins(f1_, f1_, (T)65000.0f, B);
        Mul(tDeltaLocal, f1_, f3_, B);
        Sub(f2_, ones_, f3_, B);
        Muls(f2_, f2_, (T)65000.0f, B);
        Add(tDeltaLocal, tDeltaLocal, f2_, B);
    }
 
    // dstF (float) = (mask) ? 1.0 : 0.0 via Select(half)+Cast
    // h0_ must be pre-set to (half)1.0 (done in InitBuffer)
    __aicore__ inline void MaskToOne(LocalTensor<float>& dstF,
                                     const LocalTensor<uint8_t>& mask)
    {
        Select(h1_, mask, h0_, (half)0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
        Cast(dstF, h1_, RoundMode::CAST_NONE, B);
    }
 
    // =========================================================================
    // Compute: DDA main loop + escape term + trajectory save
    // =========================================================================
    __aicore__ inline void Compute(int32_t actualBatch)
    {
        for (int32_t step = 0; step < DVR_MAX_D; ++step) {
            PipeBarrier<PIPE_V>();
            // Vectorized anyActive: reduce activeF to scalar (replaces 128-iter scalar scan)
            ReduceSum<float>(outLocal_, activeF_, f1_, B);
            SetFlag<HardEvent::V_S>(vSEvtId_);
            WaitFlag<HardEvent::V_S>(vSEvtId_);
            if (outLocal_.GetValue(0) <= (T)0.5) break;
 
            DDAStep(actualBatch);
        }
 
        // --- Escape term: predDist += exp(-cumSd)*maxDVal ---
        // maxDVal = maxDSetF ? maxDVal : gtDist
        Sub(f2_, ones_, maxDSetF_, B);                  // 1-maxDSetF
        Mul(f1_, maxDVal_, maxDSetF_, B);
        Mul(f2_, gtDist_, f2_, B);
        Add(maxDVal_, f1_, f2_, B);
 
        Mul(f1_, expNegCumSd_, maxDVal_, B);
        Add(predDist_, predDist_, f1_, B);
 
        // --- gt truncation: gtDist = min(gtDist, maxDVal) ---
        Min(gtDist_, gtDist_, maxDVal_, B);
 
        // --- Save final state to path_buf for backward (before valid masking) ---
        // V_S sync: ensure escape-term vector writes visible to scalar reads in SaveFinalState
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(vSEvtId_);
        WaitFlag<HardEvent::V_S>(vSEvtId_);
        SaveFinalState(actualBatch);
        SetFlag<HardEvent::S_V>(svEvtId_);
        WaitFlag<HardEvent::S_V>(svEvtId_);
 
        // --- Valid masking: invalid rays (tRaw<0) → output -1 ---
        // pred = pred*validF - (1-validF); gt = gt*validF - (1-validF)
        Mul(predDist_, predDist_, validF_, B);
        Sub(f1_, ones_, validF_, B);
        Muls(f1_, f1_, (T)(-1.0f), B);
        Add(predDist_, predDist_, f1_, B);
        Mul(gtDist_, gtDist_, validF_, B);
        Add(gtDist_, gtDist_, f1_, B);
 
        SetFlag<HardEvent::V_MTE3>(cpOutEvtId_);
    }
 
    // =========================================================================
    // DDAStep: one DDA iteration for all lanes (with TwoSum + SaveTrajectory)
    // =========================================================================
    __aicore__ inline void DDAStep(int32_t actualBatch)
    {
        // --- Re-quantize float masks to exact 0/1 (prevents drift over 1446 steps) ---
        CompareScalar(cmpMask_, activeF_, (T)0.5f, CMPMODE::GT, B);
        MaskToOne(activeF_, cmpMask_);
 
        // --- insideF = (vx>=0)*(vx<W)*(vy>=0)*(vy<L)*(vz>=0)*(vz<H) ---
        ComputeInsideF();
 
        // --- Break conditions ---
        // exitF = activeF * (1-insideF) * wasInsideF   (was inside, now outside → break)
        Sub(f1_, ones_, insideF_, B);
        Mul(exitF_, activeF_, f1_, B);
        Mul(exitF_, exitF_, wasInsideF_, B);
        // activeF *= (1 - exitF)
        Sub(f1_, ones_, exitF_, B);
        Mul(activeF_, activeF_, f1_, B);
 
        // pdF = (lastD>gtDist) * activeF * (1-wasInsideF)  (exceeded max dist, never entered → break)
        Sub(f1_, lastD_, gtDist_, B);
        CompareScalar(cmpMask_, f1_, (T)0.0f, CMPMODE::GT, B);
        MaskToOne(pdF_, cmpMask_);
        Sub(f2_, ones_, wasInsideF_, B);
        Mul(pdF_, pdF_, activeF_, B);
        Mul(pdF_, pdF_, f2_, B);
        // activeF *= (1 - pdF)
        Sub(f1_, ones_, pdF_, B);
        Mul(activeF_, activeF_, f1_, B);
 
        // --- curInsideF = activeF * insideF (lanes that should render this step) ---
        Mul(curInsideF_, activeF_, insideF_, B);
        // wasInsideF = max(wasInsideF, curInsideF)
        Max(wasInsideF_, wasInsideF_, curInsideF_, B);
 
        // --- DDA advance: find min-axis ---
        // xMinF = (tMaxX<=tMaxY)*(tMaxX<=tMaxZ)
        Sub(f1_, tMaxX_, tMaxY_, B);
        CompareScalar(cmpMask_, f1_, (T)0.0f, CMPMODE::LE, B);
        MaskToOne(xMinF_, cmpMask_);
        Sub(f1_, tMaxX_, tMaxZ_, B);
        CompareScalar(cmpMask_, f1_, (T)0.0f, CMPMODE::LE, B);
        MaskToOne(f2_, cmpMask_);
        Mul(xMinF_, xMinF_, f2_, B);
        // yMinF = (1-xMinF)*(tMaxY<=tMaxZ)
        Sub(f1_, ones_, xMinF_, B);
        Sub(f2_, tMaxY_, tMaxZ_, B);
        CompareScalar(cmpMask_, f2_, (T)0.0f, CMPMODE::LE, B);
        MaskToOne(yMinF_, cmpMask_);
        Mul(yMinF_, f1_, yMinF_, B);
        // zMinF = 1 - xMinF - yMinF
        Sub(zMinF_, ones_, xMinF_, B);
        Sub(zMinF_, zMinF_, yMinF_, B);
 
        // tMin = xMinF*tMaxX + yMinF*tMaxY + zMinF*tMaxZ
        Mul(f1_, xMinF_, tMaxX_, B);
        Mul(f2_, yMinF_, tMaxY_, B);
        Add(f1_, f1_, f2_, B);
        Mul(f2_, zMinF_, tMaxZ_, B);
        Add(tMin_, f1_, f2_, B);
 
        // --- delta = max(tMin - lastD, 0) ---
        Sub(delta_, tMin_, lastD_, B);
        Maxs(delta_, delta_, (T)0.0f, B);
 
        // --- Gather sigma (random access, cannot vectorize) ---
        // Zero ALL lanes in one vector op (replaces per-lane zeroing in GatherSigma)
        Duplicate(sigmaVal_, (T)0, B);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(vSEvtId_);
        WaitFlag<HardEvent::V_S>(vSEvtId_);
        GatherSigma(actualBatch);
        // S_V sync: ensure scalar writes (SetValue in GatherSigma) are visible
        // to subsequent vector reads (Mul on sigmaVal_) — prevents stale reads
        SetFlag<HardEvent::S_V>(svEvtId_);
        WaitFlag<HardEvent::S_V>(svEvtId_);
 
        // --- Volume rendering with TwoSum ---
        // sd = sigma * delta  (sigmaVal_ consumed, freed for reuse below)
        Mul(sd_, sigmaVal_, delta_, B);
 
        // TwoSum (Neumaier): s = cumSd + sd; cumSdErr += error; cumSd = s
        // Improves float32 precision for 1446-step accumulation
        Add(f3_, cumSd_, sd_, B);               // f3 = s = cumSd + sd
        Sub(f2_, f3_, cumSd_, B);               // f2 = v = s - cumSd
        Sub(f1_, f3_, f2_, B);                  // f1 = s - v
        Sub(f1_, cumSd_, f1_, B);               // f1 = cumSd - (s - v)
        Sub(sd_, sd_, f2_, B);                  // sd = sd - v
        Add(f1_, f1_, sd_, B);                  // f1 = e = (cumSd-(s-v)) + (sd-v)
        Add(cumSdErr_, cumSdErr_, f1_, B);      // cumSdErr += e
        Adds(cumSd_, f3_, (T)0, B);             // cumSd = s
 
        // expNegCumSdNew = exp(-cumSdNew) → reuse sigmaVal_ (freed after sd)
        // Clamp to [-87, 88.7] matching scalar dvr_exp bounds (prevents NaN/overflow)
        Muls(f1_, f3_, (T)(-1.0f), B);
        Maxs(f1_, f1_, (T)(-87.0f), B);
        Mins(f1_, f1_, (T)(88.7f), B);
        Exp(sigmaVal_, f1_, B);               // sigmaVal_ = expNegCumSdNew
 
        // contrib = max(expNegCumSd - expNegCumSdNew, 0) * tMin * curInsideF
        Sub(f1_, expNegCumSd_, sigmaVal_, B);
        Maxs(f1_, f1_, (T)0.0f, B);
        Mul(f1_, f1_, tMin_, B);
        Mul(f1_, f1_, curInsideF_, B);
        Add(predDist_, predDist_, f1_, B);
 
        // lastD = tMin*activeF + lastD*(1-activeF)
        Sub(f1_, ones_, activeF_, B);
        Mul(f2_, tMin_, activeF_, B);
        Mul(f1_, lastD_, f1_, B);
        Add(lastD_, f2_, f1_, B);
 
        // maxDVal = tMin*curInsideF + maxDVal*(1-curInsideF)
        Sub(f1_, ones_, curInsideF_, B);                  // f1_ = 1-curInsideF
        Mul(f2_, tMin_, curInsideF_, B);
        Mul(f3_, maxDVal_, f1_, B);
        Add(maxDVal_, f2_, f3_, B);
 
        // expNegCumSd = expNegCumSd*(1-curInsideF) + expNegCumSdNew*curInsideF
        // f1_ still holds (1-curInsideF); sigmaVal_ holds expNegCumSdNew
        Mul(f1_, expNegCumSd_, f1_, B);
        Mul(f2_, sigmaVal_, curInsideF_, B);
        Add(expNegCumSd_, f1_, f2_, B);
 
        // maxDSetF = max(maxDSetF, curInsideF)
        Max(maxDSetF_, maxDSetF_, curInsideF_, B);
 
        // --- Save trajectory to path_buf for backward ---
        // V_S sync: ensure volume-rendering vector writes visible to scalar reads in SaveTrajectory
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(vSEvtId_);
        WaitFlag<HardEvent::V_S>(vSEvtId_);
        SaveTrajectory(actualBatch);
        SetFlag<HardEvent::S_V>(svEvtId_);
        WaitFlag<HardEvent::S_V>(svEvtId_);
 
        // --- Advance voxel coords (scalar L207,209,215) ---
        // vx += stepX * xMinF * activeF
        Mul(f1_, xMinF_, activeF_, B);
        Mul(f2_, stepXF_, f1_, B);
        Add(vxF_, vxF_, f2_, B);
        Mul(f2_, tDeltaX_, f1_, B);
        Add(tMaxX_, tMaxX_, f2_, B);
 
        Mul(f1_, yMinF_, activeF_, B);
        Mul(f2_, stepYF_, f1_, B);
        Add(vyF_, vyF_, f2_, B);
        Mul(f2_, tDeltaY_, f1_, B);
        Add(tMaxY_, tMaxY_, f2_, B);
 
        Mul(f1_, zMinF_, activeF_, B);
        Mul(f2_, stepZF_, f1_, B);
        Add(vzF_, vzF_, f2_, B);
        Mul(f2_, tDeltaZ_, f1_, B);
        Add(tMaxZ_, tMaxZ_, f2_, B);
 
        // Floor voxel coords to prevent float drift over 1446 steps
        Floor(vxF_, vxF_, B);
        Floor(vyF_, vyF_, B);
        Floor(vzF_, vzF_, B);
    }
 
    // insideF = (vx>=0)*(vx<W)*(vy>=0)*(vy<L)*(vz>=0)*(vz<H)
    __aicore__ inline void ComputeInsideF()
    {
        CompareScalar(cmpMask_, vxF_, (T)0.0f, CMPMODE::GE, B);
        MaskToOne(insideF_, cmpMask_);
        CompareScalar(cmpMask_, vxF_, (T)((int32_t)gridW_), CMPMODE::LT, B);
        MaskToOne(f1_, cmpMask_);
        Mul(insideF_, insideF_, f1_, B);
 
        CompareScalar(cmpMask_, vyF_, (T)0.0f, CMPMODE::GE, B);
        MaskToOne(f1_, cmpMask_);
        Mul(insideF_, insideF_, f1_, B);
        CompareScalar(cmpMask_, vyF_, (T)((int32_t)gridL_), CMPMODE::LT, B);
        MaskToOne(f1_, cmpMask_);
        Mul(insideF_, insideF_, f1_, B);
 
        CompareScalar(cmpMask_, vzF_, (T)0.0f, CMPMODE::GE, B);
        MaskToOne(f1_, cmpMask_);
        Mul(insideF_, insideF_, f1_, B);
        CompareScalar(cmpMask_, vzF_, (T)((int32_t)gridH_), CMPMODE::LT, B);
        MaskToOne(f1_, cmpMask_);
        Mul(insideF_, insideF_, f1_, B);
    }
 
    // Gather sigma from GM per-lane (random access, cannot vectorize)
    // sigmaVal_ is pre-zeroed by Duplicate before calling this function
    // Gated by curInsideF (only inside lanes gather)
    __aicore__ inline void GatherSigma(int32_t actualBatch)
    {
        for (int i = 0; i < actualBatch; ++i) {
            if (curInsideF_.GetValue(i) <= (T)0.5) continue;  // only inside lanes
            int32_t vx = static_cast<int32_t>(vxF_.GetValue(i));
            int32_t vy = static_cast<int32_t>(vyF_.GetValue(i));
            int32_t vz = static_cast<int32_t>(vzF_.GetValue(i));
            int32_t b  = bIdxLocal_.GetValue(i);
            int32_t t  = tIdxLocal_.GetValue(i);
 
            // Clamp to grid range (defensive, voxel should already be inside)
            vx = (vx < 0) ? 0 : (vx >= static_cast<int32_t>(gridW_) ? gridW_ - 1 : vx);
            vy = (vy < 0) ? 0 : (vy >= static_cast<int32_t>(gridL_) ? gridL_ - 1 : vy);
            vz = (vz < 0) ? 0 : (vz >= static_cast<int32_t>(gridH_) ? gridH_ - 1 : vz);
 
            // Linear offset = b*T*H*L*W + t*H*L*W + vz*L*W + vy*W + vx
            uint64_t off = (uint64_t)b * T_ * gridH_ * gridL_ * gridW_
                         + (uint64_t)t * gridH_ * gridL_ * gridW_
                         + (uint64_t)vz * gridL_ * gridW_
                         + (uint64_t)vy * gridW_
                         + vx;
            sigmaVal_.SetValue(i, sigmaGm_.GetValue(off));
        }
    }
 
    // Save per-step trajectory to path_buf for backward consumption
    // Layout per lane: [step*8 + offset] for 6 fields + [TRAJ_STRIDE + step] for tMin
    // path_buf indexed by batchOffset_ (global task ID) to avoid multi-batch overwrite
    __aicore__ inline void SaveTrajectory(int32_t actualBatch)
    {
        for (int i = 0; i < actualBatch; ++i) {
            if (curInsideF_.GetValue(i) <= (T)0.5) continue;  // only inside lanes
            int32_t sc = stepCount_.GetValue(i);
            if (sc >= MAX_STEPS_IN_UB) continue;
 
            uint64_t laneOff = batchOffset_ + static_cast<uint64_t>(i) * PER_LANE_ALIGNED;
            uint64_t base = laneOff + static_cast<uint64_t>(sc) * CUM_PER_STEP;
 
            pathBufGm_.SetValue(base + OFF_CUMSD,    cumSd_.GetValue(i));
            pathBufGm_.SetValue(base + OFF_CUMSDERR, cumSdErr_.GetValue(i));
            pathBufGm_.SetValue(base + OFF_VX,       vxF_.GetValue(i));
            pathBufGm_.SetValue(base + OFF_VY,       vyF_.GetValue(i));
            pathBufGm_.SetValue(base + OFF_VZ,       vzF_.GetValue(i));
            pathBufGm_.SetValue(base + OFF_DELTA,    delta_.GetValue(i));
            pathBufGm_.SetValue(laneOff + TRAJ_STRIDE + sc, tMin_.GetValue(i));
 
            stepCount_.SetValue(i, sc + 1);
        }
    }
 
    // Save final state to path_buf after DDA loop + escape term
    // Written BEFORE valid masking (backward reads raw state + masked pred_dist/gt_dist from GM)
    __aicore__ inline void SaveFinalState(int32_t actualBatch)
    {
        uint64_t fbase = batchOffset_ + static_cast<uint64_t>(PER_CORE_ALIGNED_FLOATS);
        for (int i = 0; i < B; ++i) {
            pathBufGm_.SetValue(fbase + OFF_F_EXPNEG * B + i,    expNegCumSd_.GetValue(i));
            pathBufGm_.SetValue(fbase + OFF_F_CUMSDERR * B + i,  cumSdErr_.GetValue(i));
            pathBufGm_.SetValue(fbase + OFF_F_MAXDVAL * B + i,   maxDVal_.GetValue(i));
            pathBufGm_.SetValue(fbase + OFF_F_STEPCOUNT * B + i, static_cast<T>(stepCount_.GetValue(i)));
            pathBufGm_.SetValue(fbase + OFF_F_BIDX * B + i,       static_cast<T>(bIdxLocal_.GetValue(i)));
            pathBufGm_.SetValue(fbase + OFF_F_TIDX * B + i,       static_cast<T>(tIdxLocal_.GetValue(i)));
            pathBufGm_.SetValue(fbase + OFF_F_VALIDF * B + i,     validF_.GetValue(i));
        }
    }
 
    // =========================================================================
    // CopyOut: write predDist/gtDist back to GM
    // =========================================================================
    __aicore__ inline void CopyOut(int32_t actualBatch, int32_t batchStart)
    {
        WaitFlag<HardEvent::V_MTE3>(cpOutEvtId_);
 
        int32_t alignedN = AlignUp(actualBatch, B32_DATA_NUM_PER_BLOCK);
        DataCopy(predDistGm_[batchStart], predDist_, alignedN);
        DataCopy(gtDistGm_[batchStart],  gtDist_, alignedN);
        SetFlag<HardEvent::MTE3_V>(mte3EvtId_);
        WaitFlag<HardEvent::MTE3_V>(mte3EvtId_);
    }
 
private:
    TPipe* pipe_;
    int32_t blkIdx_;
    TEventID cpInEvtId_;
    TEventID cpOutEvtId_;
    TEventID vMte2EvtId_;
    TEventID mte3EvtId_;
    TEventID vSEvtId_;
    TEventID svEvtId_;
 
    GlobalTensor<T> sigmaGm_, originGm_, pointsGm_, predDistGm_, gtDistGm_, pathBufGm_;
    GlobalTensor<int32_t> tindexGm_;
 
    uint32_t N_, M_, T_, gridH_, gridL_, gridW_, maxD_;
    uint64_t totalRays_, rayBatchSize_;
    int32_t taskStartIdx_, taskEndIdx_;
    uint64_t batchOffset_;
 
    TBuf<TPosition::VECCALC> tindexBuf_, pointsBuf_, coordBuf_, idxBuf_, tmaxBuf_;
    TBuf<TPosition::VECCALC> stateBuf_, originBuf_, maskBuf_, scratchBuf_, constBuf_, u8Buf_, halfBuf_, outBuf_;
    TBuf<TPosition::VECCALC> stepCountBuf_;
 
    LocalTensor<int32_t> tindexLocal_;
    LocalTensor<float> ptsLocal_;
    LocalTensor<float> outLocal_;
 
    LocalTensor<float> vxF_, vyF_, vzF_, stepXF_, stepYF_, stepZF_;
    LocalTensor<int32_t> bIdxLocal_, tIdxLocal_;
    LocalTensor<float> tMaxX_, tMaxY_, tMaxZ_, tDeltaX_, tDeltaY_, tDeltaZ_;
    LocalTensor<float> cumSd_, cumSdErr_, lastD_, predDist_, maxDVal_, gtDist_, expNegCumSd_;
    LocalTensor<float> ox_, oy_, oz_;
    LocalTensor<float> activeF_, wasInsideF_, maxDSetF_, validF_;
    LocalTensor<float> tMin_, delta_, sd_, sigmaVal_, insideF_, curInsideF_;
    LocalTensor<float> xMinF_, yMinF_, zMinF_, f1_, f2_, f3_;
    LocalTensor<float> exitF_, pdF_;
    LocalTensor<float> ones_;
    LocalTensor<uint8_t> cmpMask_;
    LocalTensor<half> h0_, h1_, h2_;
    LocalTensor<int32_t> stepCount_;
};
 
} // namespace AscendC
 
extern "C" __global__ __aicore__ void dvr_render(
    GM_ADDR sigma,
    GM_ADDR origin,
    GM_ADDR points,
    GM_ADDR tindex,
    GM_ADDR pred_dist,
    GM_ADDR gt_dist,
    GM_ADDR path_buf,
    GM_ADDR workspace,
    GM_ADDR tiling) {
    AscendC::TPipe tmpPipe;
    GET_TILING_DATA(tiling_data, tiling);
 
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
 
    AscendC::DVRRenderKernel<float> op(sigma, origin, points, tindex, pred_dist, gt_dist,
                                        path_buf, workspace, &tiling_data, &tmpPipe);
    op.Process();
    AscendC::PipeBarrier<PIPE_ALL>();
}