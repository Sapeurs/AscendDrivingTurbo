/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * kinectics (Bicycle Kinematic Model) — Device kernel.
 *
 * 6-step forward kinematic update, pure element-wise FP32.
 *   Step 1: rau     = eps + tan(a_steer) / l_whl
 *   Step 2: v_tmp   = v_r + a_accl*dt;  v_new = clip(v_tmp, spd_min, spd_max);  v_loss = v_tmp - v_new
 *   Step 3: curve   = 0.5*(v_tmp+v_r)*dt - 0.5*v_loss^2 * safe_inv_acc
 *                   safe_inv_acc = (|a_accl| < eps) ? 0 : 1/(a_accl+eps)
 *   Step 4: d_theta = curve * rau
 *   Step 5: d_dist  = (|rau| > eps) ? 2/rau*sin(0.5*d_theta) : curve
 *   Step 6: x_new   = x + d_dist*cos(0.5*d_theta+theta)
 *           y_new   = y + d_dist*sin(0.5*d_theta+theta)
 *           theta_new = theta + d_theta
 *
 * Optimizations vs previous version:
 *   - TQue double buffering (BUFFER_NUM=2) for MTE2/V/MTE3 pipeline parallelism
 *   - Tan direct API (1 instruction vs 3 Sin+Cos+Div)
 *   - VSEL_TENSOR_TENSOR_MODE for d_dist (cleaner than scalar workaround)
 *   - Host-layer precise tiling (blockLength + last_tile_num)
 *   - Dynamic core allocation (no empty cores for small tensors)
 *
 * Retained from previous version:
 *   - MTE 32-byte alignment for output blockLen
 *   - CompareScalar 64-element alignment
 *   - Duplicate(1.0) + Div for reciprocal (no Newton-Raphson, performance-first)
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // TQue double buffering

class KernelKinectics {
  public:
    __aicore__ inline KernelKinectics() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR theta, GM_ADDR v_r,
        GM_ADDR a_steer, GM_ADDR a_accl, GM_ADDR dt,
        GM_ADDR x_new, GM_ADDR y_new, GM_ADDR theta_new, GM_ADDR v_new,
        const KinecticsTilingData &tiling) {
        eps     = tiling.eps;
        l_whl   = tiling.l_whl;
        spd_min = tiling.spd_min;
        spd_max = tiling.spd_max;

        uint32_t coreIdx    = GetBlockIdx();
        uint32_t totalCores = tiling.used_core_num;

        if (coreIdx >= totalCores) {
            coreLength = 0;
            return;
        }

        // --- Compute this core's offset and length ---
        if (coreIdx < totalCores - 1) {
            coreLength = tiling.blockLength;
        } else {
            coreLength = tiling.last_tile_num;
        }
        uint32_t offset = coreIdx * tiling.blockLength;

        // --- Set GM buffers with offset ---
        xGm.SetGlobalBuffer((__gm__ float *)x + offset);
        yGm.SetGlobalBuffer((__gm__ float *)y + offset);
        thetaGm.SetGlobalBuffer((__gm__ float *)theta + offset);
        vRGm.SetGlobalBuffer((__gm__ float *)v_r + offset);
        aSteerGm.SetGlobalBuffer((__gm__ float *)a_steer + offset);
        aAcclGm.SetGlobalBuffer((__gm__ float *)a_accl + offset);
        dtGm.SetGlobalBuffer((__gm__ float *)dt + offset);
        xNewGm.SetGlobalBuffer((__gm__ float *)x_new + offset);
        yNewGm.SetGlobalBuffer((__gm__ float *)y_new + offset);
        thetaNewGm.SetGlobalBuffer((__gm__ float *)theta_new + offset);
        vNewGm.SetGlobalBuffer((__gm__ float *)v_new + offset);

        tileNum = tiling.tile_num;
        loopCount = (coreLength + tileNum - 1) / tileNum;

        // --- Init TQue (double buffered) for MTE2→V→MTE3 pipeline ---
        pipe.InitBuffer(xInQueue,        BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(yInQueue,        BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(thetaInQueue,    BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(vRInQueue,       BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(aSteerInQueue,   BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(aAcclInQueue,    BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(dtInQueue,       BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(xNewOutQueue,    BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(yNewOutQueue,    BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(thetaNewOutQueue,BUFFER_NUM, tileNum * sizeof(float));
        pipe.InitBuffer(vNewOutQueue,    BUFFER_NUM, tileNum * sizeof(float));

        // --- Init TBuf (temporary, no queue) ---
        pipe.InitBuffer(bufRau,          tileNum * sizeof(float));
        pipe.InitBuffer(bufVTmp,         tileNum * sizeof(float));
        pipe.InitBuffer(bufVLoss,         tileNum * sizeof(float));
        pipe.InitBuffer(bufSafeInvAcc,   tileNum * sizeof(float));
        pipe.InitBuffer(bufCurve,        tileNum * sizeof(float));
        pipe.InitBuffer(bufDTheta,       tileNum * sizeof(float));
        pipe.InitBuffer(bufHalfDTheta,   tileNum * sizeof(float));
        pipe.InitBuffer(bufSD,           tileNum * sizeof(float));
        pipe.InitBuffer(bufDDist,         tileNum * sizeof(float));
        pipe.InitBuffer(bufArg,          tileNum * sizeof(float));
        pipe.InitBuffer(bufCosVal,       tileNum * sizeof(float));
        pipe.InitBuffer(bufSinVal,       tileNum * sizeof(float));
        pipe.InitBuffer(bufTmp1,         tileNum * sizeof(float));
        pipe.InitBuffer(bufTmp2,         tileNum * sizeof(float));
        pipe.InitBuffer(bufMask,         tileNum * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (coreLength == 0) { return; }
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t offset = i * tileNum;
            uint32_t len = tileNum;
            if (i == loopCount - 1) {
                len = coreLength - i * tileNum;
            }
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

  private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len) {
        LocalTensor<float> xLocal      = xInQueue.AllocTensor<float>();
        LocalTensor<float> yLocal      = yInQueue.AllocTensor<float>();
        LocalTensor<float> thetaLocal  = thetaInQueue.AllocTensor<float>();
        LocalTensor<float> vRLocal     = vRInQueue.AllocTensor<float>();
        LocalTensor<float> aSteerLocal = aSteerInQueue.AllocTensor<float>();
        LocalTensor<float> aAcclLocal  = aAcclInQueue.AllocTensor<float>();
        LocalTensor<float> dtLocal     = dtInQueue.AllocTensor<float>();

        DataCopyParams copyIn{1, (uint16_t)(len * sizeof(float)), 0, 0};
        DataCopyPadParams padParams{true, 0, 0, 0};

        DataCopyPad(xLocal,      xGm[offset],      copyIn, padParams);
        DataCopyPad(yLocal,      yGm[offset],      copyIn, padParams);
        DataCopyPad(thetaLocal,  thetaGm[offset],  copyIn, padParams);
        DataCopyPad(vRLocal,     vRGm[offset],     copyIn, padParams);
        DataCopyPad(aSteerLocal, aSteerGm[offset], copyIn, padParams);
        DataCopyPad(aAcclLocal,  aAcclGm[offset],  copyIn, padParams);
        DataCopyPad(dtLocal,     dtGm[offset],     copyIn, padParams);

        xInQueue.EnQue(xLocal);
        yInQueue.EnQue(yLocal);
        thetaInQueue.EnQue(thetaLocal);
        vRInQueue.EnQue(vRLocal);
        aSteerInQueue.EnQue(aSteerLocal);
        aAcclInQueue.EnQue(aAcclLocal);
        dtInQueue.EnQue(dtLocal);
    }

    __aicore__ inline void Compute(uint32_t len) {
        // --- Dequeue inputs (MTE2→V sync automatic via TQue) ---
        LocalTensor<float> xLocal      = xInQueue.DeQue<float>();
        LocalTensor<float> yLocal      = yInQueue.DeQue<float>();
        LocalTensor<float> thetaLocal  = thetaInQueue.DeQue<float>();
        LocalTensor<float> vRLocal     = vRInQueue.DeQue<float>();
        LocalTensor<float> aSteerLocal = aSteerInQueue.DeQue<float>();
        LocalTensor<float> aAcclLocal  = aAcclInQueue.DeQue<float>();
        LocalTensor<float> dtLocal     = dtInQueue.DeQue<float>();

        // --- Allocate outputs ---
        LocalTensor<float> xNewLocal      = xNewOutQueue.AllocTensor<float>();
        LocalTensor<float> yNewLocal      = yNewOutQueue.AllocTensor<float>();
        LocalTensor<float> thetaNewLocal  = thetaNewOutQueue.AllocTensor<float>();
        LocalTensor<float> vNewLocal      = vNewOutQueue.AllocTensor<float>();

        // --- Get temporary buffers ---
        LocalTensor<float> rau        = bufRau.Get<float>();
        LocalTensor<float> vTmp       = bufVTmp.Get<float>();
        LocalTensor<float> vLoss      = bufVLoss.Get<float>();
        LocalTensor<float> safeInvAcc = bufSafeInvAcc.Get<float>();
        LocalTensor<float> curve      = bufCurve.Get<float>();
        LocalTensor<float> dTheta     = bufDTheta.Get<float>();
        LocalTensor<float> halfDTheta = bufHalfDTheta.Get<float>();
        LocalTensor<float> sD         = bufSD.Get<float>();
        LocalTensor<float> dDist      = bufDDist.Get<float>();
        LocalTensor<float> arg        = bufArg.Get<float>();
        LocalTensor<float> cosVal     = bufCosVal.Get<float>();
        LocalTensor<float> sinVal     = bufSinVal.Get<float>();
        LocalTensor<float> tmp1       = bufTmp1.Get<float>();
        LocalTensor<float> tmp2       = bufTmp2.Get<float>();
        LocalTensor<uint8_t> maskLocal = bufMask.Get<uint8_t>();

        // Alignment for vector instructions
        uint32_t alignCount    = AlignUp(len, 32 / sizeof(float));    // 8-element align for FP32
        uint32_t compareCount  = AlignUp(len, 256 / sizeof(float));   // 64-element align for CompareScalar

        // ================================================================
        // Step 1: rau = eps + tan(a_steer) / l_whl
        // Tan direct API (1 instruction vs 3 Sin+Cos+Div)
        // ================================================================
        Tan(rau, aSteerLocal, alignCount);
        Muls(rau, rau, 1.0f / l_whl, alignCount);
        Adds(rau, rau, eps, alignCount);

        // ================================================================
        // Step 2: v_tmp = v_r + a_accl * dt
        //         v_new = clip(v_tmp, spd_min, spd_max)
        //         v_loss = v_tmp - v_new
        // ================================================================
        Mul(vTmp, aAcclLocal, dtLocal, alignCount);
        Add(vTmp, vTmp, vRLocal, alignCount);
        Mins(vNewLocal, vTmp, spd_max, alignCount);
        Maxs(vNewLocal, vNewLocal, spd_min, alignCount);
        Sub(vLoss, vTmp, vNewLocal, alignCount);

        // ================================================================
        // Step 3: safe_inv_acc = where(|a_accl| < eps, 0, 1/(a_accl+eps))
        //         curve = 0.5*(v_tmp+v_r)*dt - 0.5*v_loss^2*safe_inv_acc
        // Reciprocal: Duplicate(1.0) + Div (no Newton-Raphson, performance-first)
        // ================================================================
        // 3a. reciprocal of (a_accl + eps)
        Adds(safeInvAcc, aAcclLocal, eps, alignCount);   // safeInvAcc = a_accl + eps
        Duplicate(tmp2, 1.0f, alignCount);                // tmp2 = 1.0
        Div(tmp2, tmp2, safeInvAcc, alignCount);          // tmp2 = 1/(a_accl+eps)
        // 3b. mask = (|a_accl| >= eps) → true means use reciprocal
        Abs(tmp1, aAcclLocal, alignCount);
        CompareScalar(maskLocal, tmp1, eps, CMPMODE::GE, compareCount);
        PipeBarrier<PIPE_V>();
        // 3c. safe_inv_acc = mask ? reciprocal : 0.0
        Select(safeInvAcc, maskLocal, tmp2, static_cast<float>(0.0),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, len);

        // 3d. curve = 0.5*(v_tmp+v_r)*dt - 0.5*v_loss^2*safe_inv_acc
        Add(tmp1, vTmp, vRLocal, alignCount);             // tmp1 = v_tmp + v_r
        Muls(tmp1, tmp1, 0.5f, alignCount);                // tmp1 = 0.5*(v_tmp+v_r)
        Mul(tmp1, tmp1, dtLocal, alignCount);              // tmp1 = 0.5*(v_tmp+v_r)*dt
        Mul(tmp2, vLoss, vLoss, alignCount);               // tmp2 = v_loss^2
        Muls(tmp2, tmp2, 0.5f, alignCount);                // tmp2 = 0.5*v_loss^2
        Mul(tmp2, tmp2, safeInvAcc, alignCount);           // tmp2 = 0.5*v_loss^2*safe_inv_acc
        Sub(curve, tmp1, tmp2, alignCount);                // curve = trapezoid - correction

        // ================================================================
        // Step 4: d_theta = curve * rau
        // ================================================================
        Mul(dTheta, curve, rau, alignCount);

        // ================================================================
        // Step 5: d_dist = where(|rau| > eps, 2/rau*sin(0.5*d_theta), curve)
        // VSEL_TENSOR_TENSOR_MODE (cleaner than scalar workaround)
        // ================================================================
        // 5a. half_d_theta and sin(half_d_theta)
        Muls(halfDTheta, dTheta, 0.5f, alignCount);
        Sin(sD, halfDTheta, alignCount);
        // 5b. mask = (|rau| > eps)
        Abs(tmp1, rau, alignCount);
        CompareScalar(maskLocal, tmp1, eps, CMPMODE::GT, compareCount);
        PipeBarrier<PIPE_V>();
        // 5c. arc = 2/rau * sin(0.5*d_theta)
        //     Reciprocal: Duplicate(1.0) + Div
        Duplicate(tmp2, 1.0f, alignCount);
        Div(tmp2, tmp2, rau, alignCount);                  // tmp2 = 1/rau
        Muls(tmp2, tmp2, 2.0f, alignCount);                 // tmp2 = 2/rau
        Mul(tmp2, tmp2, sD, alignCount);                    // tmp2 = 2/rau * sin(0.5*d_theta) = arc
        // 5d. d_dist = Select(mask, arc, curve) — VSEL_TENSOR_TENSOR_MODE
        Select(dDist, maskLocal, tmp2, curve,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, len);

        // ================================================================
        // Step 6: x_new, y_new, theta_new
        // ================================================================
        // arg = 0.5*d_theta + theta
        Add(arg, halfDTheta, thetaLocal, alignCount);
        Cos(cosVal, arg, alignCount);
        Sin(sinVal, arg, alignCount);
        // x_new = x + d_dist * cos(arg)
        Mul(tmp1, dDist, cosVal, alignCount);
        Add(xNewLocal, xLocal, tmp1, alignCount);
        // y_new = y + d_dist * sin(arg)
        Mul(tmp2, dDist, sinVal, alignCount);
        Add(yNewLocal, yLocal, tmp2, alignCount);
        // theta_new = theta + d_theta
        Add(thetaNewLocal, thetaLocal, dTheta, alignCount);

        // --- Enqueue outputs (V→MTE3 sync automatic via TQue) ---
        xNewOutQueue.EnQue(xNewLocal);
        yNewOutQueue.EnQue(yNewLocal);
        thetaNewOutQueue.EnQue(thetaNewLocal);
        vNewOutQueue.EnQue(vNewLocal);

        // --- Free input tensors ---
        xInQueue.FreeTensor(xLocal);
        yInQueue.FreeTensor(yLocal);
        thetaInQueue.FreeTensor(thetaLocal);
        vRInQueue.FreeTensor(vRLocal);
        aSteerInQueue.FreeTensor(aSteerLocal);
        aAcclInQueue.FreeTensor(aAcclLocal);
        dtInQueue.FreeTensor(dtLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len) {
        LocalTensor<float> xNewLocal     = xNewOutQueue.DeQue<float>();
        LocalTensor<float> yNewLocal     = yNewOutQueue.DeQue<float>();
        LocalTensor<float> thetaNewLocal = thetaNewOutQueue.DeQue<float>();
        LocalTensor<float> vNewLocal     = vNewOutQueue.DeQue<float>();

        // MTE 32-byte alignment: output blockLen must be 32-byte aligned
        uint32_t alignedOutBytes = AlignUp(len * (uint32_t)sizeof(float), 32);
        DataCopyParams copyOut{1, (uint16_t)alignedOutBytes, 0, 0};

        DataCopyPad(xNewGm[offset],      xNewLocal,     copyOut);
        DataCopyPad(yNewGm[offset],      yNewLocal,     copyOut);
        DataCopyPad(thetaNewGm[offset],  thetaNewLocal, copyOut);
        DataCopyPad(vNewGm[offset],      vNewLocal,     copyOut);

        xNewOutQueue.FreeTensor(xNewLocal);
        yNewOutQueue.FreeTensor(yNewLocal);
        thetaNewOutQueue.FreeTensor(thetaNewLocal);
        vNewOutQueue.FreeTensor(vNewLocal);
    }

  private:
    TPipe pipe;
    // 7 input TQue (VECIN, double buffered)
    TQue<QuePosition::VECIN, BUFFER_NUM> xInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> yInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> thetaInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> vRInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> aSteerInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> aAcclInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> dtInQueue;
    // 4 output TQue (VECOUT, double buffered)
    TQue<QuePosition::VECOUT, BUFFER_NUM> xNewOutQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yNewOutQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> thetaNewOutQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> vNewOutQueue;
    // 15 temporary TBuf (no queue)
    TBuf<TPosition::VECCALC> bufRau;
    TBuf<TPosition::VECCALC> bufVTmp;
    TBuf<TPosition::VECCALC> bufVLoss;
    TBuf<TPosition::VECCALC> bufSafeInvAcc;
    TBuf<TPosition::VECCALC> bufCurve;
    TBuf<TPosition::VECCALC> bufDTheta;
    TBuf<TPosition::VECCALC> bufHalfDTheta;
    TBuf<TPosition::VECCALC> bufSD;
    TBuf<TPosition::VECCALC> bufDDist;
    TBuf<TPosition::VECCALC> bufArg;
    TBuf<TPosition::VECCALC> bufCosVal;
    TBuf<TPosition::VECCALC> bufSinVal;
    TBuf<TPosition::VECCALC> bufTmp1;
    TBuf<TPosition::VECCALC> bufTmp2;
    TBuf<TPosition::VECCALC> bufMask;

    GlobalTensor<float> xGm, yGm, thetaGm, vRGm, aSteerGm, aAcclGm, dtGm;
    GlobalTensor<float> xNewGm, yNewGm, thetaNewGm, vNewGm;

    uint32_t coreLength;
    uint32_t tileNum;
    uint32_t loopCount;
    float eps, l_whl, spd_min, spd_max;
};

extern "C" __global__ __aicore__ void kinectics(
    GM_ADDR x, GM_ADDR y, GM_ADDR theta, GM_ADDR v_r,
    GM_ADDR a_steer, GM_ADDR a_accl, GM_ADDR dt,
    GM_ADDR x_new, GM_ADDR y_new, GM_ADDR theta_new, GM_ADDR v_new,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelKinectics op;
    op.Init(x, y, theta, v_r, a_steer, a_accl, dt,
            x_new, y_new, theta_new, v_new, tilingData);
    op.Process();
}
