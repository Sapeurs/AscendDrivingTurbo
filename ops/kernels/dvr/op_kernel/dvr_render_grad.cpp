/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
 
namespace AscendC {
 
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
class DVRRenderGradKernel {
public:
    __aicore__ inline DVRRenderGradKernel() = delete;
    __aicore__ inline ~DVRRenderGradKernel() = default;
 
    __aicore__ inline DVRRenderGradKernel(
        GM_ADDR sigma, GM_ADDR pathBuf, GM_ADDR predDist, GM_ADDR gtDist,
        GM_ADDR gradSigma, GM_ADDR workspace,
        const DVRRenderGradTilingData* t, TPipe* pipe)
        : pipe_(pipe), blkIdx_(GetBlockIdx())
    {
        InitTask(t);
        InitGM(sigma, pathBuf, predDist, gtDist, gradSigma);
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
        }
    }
 
private:
    __aicore__ inline void InitTask(const DVRRenderGradTilingData* t)
    {
        N_ = t->N;  M_ = t->M;  T_ = t->T;
        gridH_ = t->gridH;  gridL_ = t->gridL;  gridW_ = t->gridW;
        maxD_ = t->maxD;  lossName_ = t->lossName;
        totalRays_ = t->totalRays;
        rayBatchSize_ = t->rayBatchSize;
        // Same load-balanced task split as forward (must match for path_buf indexing)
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
        GM_ADDR sigma, GM_ADDR pathBuf, GM_ADDR predDist, GM_ADDR gtDist,
        GM_ADDR gradSigma)
    {
        (void)sigma;  // sigma not read — only shape used by tiling for grid dims
        pathBufGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pathBuf));
        predDistGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(predDist));
        gtDistGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gtDist));
        gradSigmaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradSigma));
    }
 
    __aicore__ inline void InitBuffer()
    {
        pipe_->InitBuffer(finalStateBuf_, 7 * B * sizeof(float));  // expNeg,cumSdErr,maxDVal,stepCount,bIdx,tIdx,validF
        pipe_->InitBuffer(predInBuf_,      B * sizeof(float));     // pred_dist from forward output
        pipe_->InitBuffer(gtInBuf_,         B * sizeof(float));     // gt_dist from forward output
        pipe_->InitBuffer(scratchBuf_,     5 * B * sizeof(float)); // dlLd,pOutCorr,f1,f2,f3
        pipe_->InitBuffer(expNegBuf_,       MAX_STEPS_IN_UB * sizeof(float)); // pre-computed exp(-cumSd[i])*(1-cumSdErr[i])
        pipe_->InitBuffer(gradBuf_,        32 * sizeof(float));    // 1-element gradient scatter
        pipe_->InitBuffer(constBuf_,        B * sizeof(float));    // ones_ (precomputed 1.0)
        pipe_->InitBuffer(u8Buf_,          B * sizeof(uint8_t));   // cmpMask
        pipe_->InitBuffer(halfBuf_,        2 * B * sizeof(half));  // h0(1.0),h1(scratch)
 
        cpInEvtId_  = pipe_->FetchEventID(HardEvent::MTE2_V);
        cpOutEvtId_ = pipe_->FetchEventID(HardEvent::V_MTE3);
        vMte2EvtId_ = pipe_->FetchEventID(HardEvent::V_MTE2);
        mte3EvtId_  = pipe_->FetchEventID(HardEvent::MTE3_V);
        vSEvtId_    = pipe_->FetchEventID(HardEvent::V_S);
        svEvtId_    = pipe_->FetchEventID(HardEvent::S_V);
 
        // Final state: 7 lanes from path_buf, loaded via single DataCopy
        auto fs = finalStateBuf_.Get<float>();
        finalExpNeg_    = fs[0 * B];
        finalCumSdErr_  = fs[1 * B];
        finalMaxDVal_   = fs[2 * B];
        finalStepCount_ = fs[3 * B];
        finalBIdx_      = fs[4 * B];
        finalTIdx_      = fs[5 * B];
        finalValidF_    = fs[6 * B];
 
        predDistIn_ = predInBuf_.Get<float>();
        gtDistIn_   = gtInBuf_.Get<float>();
 
        // Scratch: 5 lanes for dl_dd, pOutCorr, and temp
        auto sc = scratchBuf_.Get<float>();
        dlLd_    = sc[0 * B];
        pOutCorr_ = sc[1 * B];
        f1_      = sc[2 * B];
        f2_      = sc[3 * B];
        f3_      = sc[4 * B];
 
        expNeg_   = expNegBuf_.Get<T>();
        gradLocal_ = gradBuf_.Get<T>();
        ones_     = constBuf_.Get<float>();
        cmpMask_  = u8Buf_.Get<uint8_t>();
 
        auto h = halfBuf_.Get<half>();
        h0_ = h[0 * B];
        h1_ = h[1 * B];
 
        // Precompute constant tensors
        Duplicate(h0_, (half)1.0f, B);
        Duplicate(ones_, (T)1.0f, B);
    }
 
    // =========================================================================
    // CopyIn: load final state from path_buf + pred_dist/gt_dist from GM
    // =========================================================================
    __aicore__ inline void CopyIn(int32_t batchStart, int32_t actualBatch)
    {
        int32_t alignedN = AlignUp(actualBatch, B32_DATA_NUM_PER_BLOCK);
 
        SetFlag<HardEvent::V_MTE2>(vMte2EvtId_);
        WaitFlag<HardEvent::V_MTE2>(vMte2EvtId_);
 
        // Load final state from path_buf (7 * 128 = 896 floats, 32-byte aligned)
        // Single DataCopy fills all 7 final-state lanes contiguously
        DataCopy(finalExpNeg_, pathBufGm_[batchOffset_ + PER_CORE_ALIGNED_FLOATS], B * 7);
        // Load pred_dist, gt_dist from GM (forward outputs, for dl_dd computation)
        DataCopy(predDistIn_, predDistGm_[batchStart], alignedN);
        DataCopy(gtDistIn_,   gtDistGm_[batchStart],   alignedN);
 
        SetFlag<HardEvent::MTE2_V>(cpInEvtId_);
        WaitFlag<HardEvent::MTE2_V>(cpInEvtId_);
    }
 
    // =========================================================================
    // Compute: dl_dd + pOutCorr + reverse scan + scatter
    // =========================================================================
    __aicore__ inline void Compute(int32_t actualBatch)
    {
        // --- dl_dd = dL/d(pred_dist) from INPUT pred_dist/gt_dist + loss_name ---
        // Kernel computes dl_dd internally (not from upstream autograd gradient)
        if (lossName_ == 0) {
            // L2: dl_dd = pred - gt
            Sub(dlLd_, predDistIn_, gtDistIn_, B);
        } else if (lossName_ == 1) {
            // L1/BCE: dl_dd = sign(pred - gt) = 2*(pred>=gt) - 1
            Sub(f1_, predDistIn_, gtDistIn_, B);
            CompareScalar(cmpMask_, f1_, (T)0.0f, CMPMODE::GE, B);
            MaskToOne(dlLd_, cmpMask_);
            Muls(dlLd_, dlLd_, (T)2.0f, B);
            Sub(dlLd_, dlLd_, ones_, B);
        } else {
            // ABSREL: dl_dd = sign(pred - gt) / max(gt, 1e-12)
            CompareScalar(cmpMask_, gtDistIn_, (T)1e-12, CMPMODE::GT, B);
            MaskToOne(f2_, cmpMask_);
            Maxs(f1_, gtDistIn_, (T)1e-12, B);
            Div(f1_, ones_, f1_, B);
            Mul(f1_, f1_, f2_, B);
            Sub(f3_, predDistIn_, gtDistIn_, B);
            CompareScalar(cmpMask_, f3_, (T)0.0f, CMPMODE::GE, B);
            MaskToOne(f3_, cmpMask_);
            Muls(f3_, f3_, (T)2.0f, B);
            Sub(f3_, f3_, ones_, B);
            Mul(dlLd_, f1_, f3_, B);
        }
 
        // --- pOutCorr = expNegCumSd * (1 - cumSdErr) from final state ---
        // Corrected escape probability: accounts for TwoSum rounding error
        Sub(pOutCorr_, ones_, finalCumSdErr_, B);   // 1 - cumSdErr
        Mul(pOutCorr_, finalExpNeg_, pOutCorr_, B); // exp(-cumSd) * (1-cumSdErr)
        Maxs(pOutCorr_, pOutCorr_, (T)0.0f, B);     // clamp to non-negative
 
        // V_S sync: ensure dlLd_ + pOutCorr_ vector writes visible to scalar reads
        SetFlag<HardEvent::V_S>(vSEvtId_);
        WaitFlag<HardEvent::V_S>(vSEvtId_);
 
        // --- Per-lane reverse scan (scalar, reads trajectory from path_buf GM) ---
        for (int lane = 0; lane < actualBatch; ++lane) {
            if (finalValidF_.GetValue(lane) <= (T)0.5) continue;  // skip invalid rays
            int32_t sc = static_cast<int32_t>(finalStepCount_.GetValue(lane));
            if (sc == 0) continue;  // ray never entered grid
 
            // Read final state per lane (scalar reads from UB)
            T dlLd    = dlLd_.GetValue(lane);
            T pOutCorr = pOutCorr_.GetValue(lane);
            T maxDVal = finalMaxDVal_.GetValue(lane);
            int32_t b = static_cast<int32_t>(finalBIdx_.GetValue(lane));
            int32_t t = static_cast<int32_t>(finalTIdx_.GetValue(lane));
            uint64_t laneOff = batchOffset_ + static_cast<uint64_t>(lane) * PER_LANE_ALIGNED;
 
            // --- Pre-compute expNeg[i] = exp(-cumSd[i]) * (1 - cumSdErr[i]) ---
            // Vectorized in chunks of 128 (replaces 1446 scalar exp calls)
            // Only need indices 0..sc-2 (for the reverse recurrence)
            int32_t nExp = sc - 1;
            for (int32_t chunk = 0; chunk < nExp; chunk += B) {
                int32_t cs = (nExp - chunk < B) ? (nExp - chunk) : B;
 
                // Scalar GetValue: read cumSd and cumSdErr from path_buf GM
                for (int32_t j = 0; j < cs; ++j) {
                    uint64_t base = laneOff + static_cast<uint64_t>(chunk + j) * CUM_PER_STEP;
                    f1_.SetValue(j, pathBufGm_.GetValue(base + OFF_CUMSD));
                    f2_.SetValue(j, pathBufGm_.GetValue(base + OFF_CUMSDERR));
                }
                // S_V sync: ensure scalar writes visible to vector reads
                SetFlag<HardEvent::S_V>(svEvtId_);
                WaitFlag<HardEvent::S_V>(svEvtId_);
 
                // Vectorized exp + correction: exp(-cumSd) * (1 - cumSdErr)
                Muls(f3_, f1_, (T)(-1.0f), cs);
                Maxs(f3_, f3_, (T)(-87.0f), cs);
                Mins(f3_, f3_, (T)(88.7f), cs);
                Exp(f3_, f3_, cs);
                Sub(f1_, ones_, f2_, cs);
                Mul(f3_, f3_, f1_, cs);
 
                // V_S sync: ensure vector writes visible to scalar reads (Adds)
                SetFlag<HardEvent::V_S>(vSEvtId_);
                WaitFlag<HardEvent::V_S>(vSEvtId_);
 
                // Store result into expNeg_ array
                Adds(expNeg_[chunk], f3_, (T)0, cs);
            }
            if (nExp > 0) {
                SetFlag<HardEvent::V_S>(vSEvtId_);
                WaitFlag<HardEvent::V_S>(vSEvtId_);
            }
 
            // --- Reverse scan: dd_dsigma[i] = dd_dsigma[i+1] - expNeg[i] * (d[i+1] - d[i]) ---
            // running = pOutCorr * maxDVal (initial value = last step's contribution)
            T running = pOutCorr * maxDVal;
            // Pre-read d[sc-1] as initial dNext; each step's dI becomes next step's dNext
            T dNext = (sc > 1) ? pathBufGm_.GetValue(laneOff + TRAJ_STRIDE + sc - 1) : (T)0;
 
            // Set AtomicAdd once for the entire reverse scan (saves state changes per step)
            SetAtomicAdd<float>();
 
            for (int32_t i = sc - 1; i >= 0; --i) {
                uint64_t base = laneOff + static_cast<uint64_t>(i) * CUM_PER_STEP;
 
                if (i < sc - 1) {
                    // dd_dsigma[i] = dd_dsigma[i+1] - expNeg[i] * (d[i+1] - d[i])
                    T expNegI = expNeg_.GetValue(i);
                    T dI      = pathBufGm_.GetValue(laneOff + TRAJ_STRIDE + i);
                    running   = running - expNegI * (dNext - dI);
                    dNext     = dI;
                }
 
                // Fused: val = running * delta[i] - delta[i] * pOutCorr * maxDVal
                // (combines: dd_dsigma *= delta;  dd_dsigma -= delta * pOutCorr * maxDVal)
                T deltaI = pathBufGm_.GetValue(base + OFF_DELTA);
                T val    = running * deltaI - deltaI * pOutCorr * maxDVal;
                T grad   = dlLd * val;
 
                // Read voxel coords from trajectory (saved by forward at step time)
                int32_t vx = static_cast<int32_t>(pathBufGm_.GetValue(base + OFF_VX));
                int32_t vy = static_cast<int32_t>(pathBufGm_.GetValue(base + OFF_VY));
                int32_t vz = static_cast<int32_t>(pathBufGm_.GetValue(base + OFF_VZ));
                // Clamp to grid range (defensive)
                if (vx < 0) vx = 0; else if (vx >= static_cast<int32_t>(gridW_)) vx = gridW_ - 1;
                if (vy < 0) vy = 0; else if (vy >= static_cast<int32_t>(gridL_)) vy = gridL_ - 1;
                if (vz < 0) vz = 0; else if (vz >= static_cast<int32_t>(gridH_)) vz = gridH_ - 1;
 
                // Atomic scatter: grad_sigma[b,t,vz,vy,vx] += grad
                ScatterGrad(grad, b, t, vx, vy, vz);
            }
 
            SetAtomicNone();
        }
    }
 
    // dstF (float) = (mask) ? 1.0 : 0.0 via Select(half)+Cast
    // h0_ must be pre-set to (half)1.0 (done in InitBuffer)
    __aicore__ inline void MaskToOne(LocalTensor<float>& dstF,
                                     const LocalTensor<uint8_t>& mask)
    {
        Select(h1_, mask, h0_, (half)0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
        Cast(dstF, h1_, RoundMode::CAST_NONE, B);
    }
 
    // Scatter 1-element gradient to grad_sigma via AtomicAdd + DataCopyPad
    // Multiple rays hitting same voxel accumulate correctly
    __aicore__ inline void ScatterGrad(T grad, int32_t b, int32_t t,
                                       int32_t vx, int32_t vy, int32_t vz)
    {
        // Linear offset into grad_sigma[N,T,H,L,W]
        uint64_t gradOff = static_cast<uint64_t>(b) * T_ * gridH_ * gridL_ * gridW_
                         + static_cast<uint64_t>(t) * gridH_ * gridL_ * gridW_
                         + static_cast<uint64_t>(vz) * gridL_ * gridW_
                         + static_cast<uint64_t>(vy) * gridW_
                         + vx;
        // Write 1 float (4 bytes) via DataCopyPad with AtomicAdd
        gradLocal_.SetValue(0, grad);
        SetFlag<HardEvent::V_MTE3>(cpOutEvtId_);
        WaitFlag<HardEvent::V_MTE3>(cpOutEvtId_);
        DataCopyPad(gradSigmaGm_[gradOff], gradLocal_, DataCopyExtParams{1, 4, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(mte3EvtId_);
        WaitFlag<HardEvent::MTE3_V>(mte3EvtId_);
    }
 
private:
    TPipe* pipe_;
    int32_t blkIdx_;
    TEventID cpInEvtId_, cpOutEvtId_, vMte2EvtId_, mte3EvtId_, vSEvtId_, svEvtId_;
 
    GlobalTensor<T> pathBufGm_, predDistGm_, gtDistGm_, gradSigmaGm_;
 
    uint32_t N_, M_, T_, gridH_, gridL_, gridW_, maxD_, lossName_;
    uint64_t totalRays_, rayBatchSize_;
    int32_t taskStartIdx_, taskEndIdx_;
    uint64_t batchOffset_;
 
    TBuf<TPosition::VECCALC> finalStateBuf_, predInBuf_, gtInBuf_, scratchBuf_;
    TBuf<TPosition::VECCALC> expNegBuf_, gradBuf_, constBuf_, u8Buf_, halfBuf_;
 
    LocalTensor<float> finalExpNeg_, finalCumSdErr_, finalMaxDVal_;
    LocalTensor<float> finalStepCount_, finalBIdx_, finalTIdx_, finalValidF_;
    LocalTensor<float> predDistIn_, gtDistIn_;
    LocalTensor<float> dlLd_, pOutCorr_, f1_, f2_, f3_;
    LocalTensor<T> expNeg_;
    LocalTensor<T> gradLocal_;
    LocalTensor<float> ones_;
    LocalTensor<uint8_t> cmpMask_;
    LocalTensor<half> h0_, h1_;
};
 
} // namespace AscendC
 
extern "C" __global__ __aicore__ void dvr_render_grad(
    GM_ADDR sigma,
    GM_ADDR path_buf,
    GM_ADDR pred_dist,
    GM_ADDR gt_dist,
    GM_ADDR grad_sigma,
    GM_ADDR workspace,
    GM_ADDR tiling) {
    AscendC::TPipe tmpPipe;
    GET_TILING_DATA(tiling_data, tiling);
 
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
 
    AscendC::DVRRenderGradKernel<float> op(sigma, path_buf, pred_dist, gt_dist,
                                            grad_sigma, workspace, &tiling_data, &tmpPipe);
    op.Process();
    AscendC::PipeBarrier<PIPE_ALL>();
}