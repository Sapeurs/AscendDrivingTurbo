/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t MIN_BUFFER_BYTES = 32;
constexpr uint32_t ALIGN_MASK = 31U;
constexpr uint32_t MATRIX_SIZE_2X2 = 2;
constexpr uint32_t MATRIX_SIZE_3X3 = 3;
constexpr uint32_t BUFFER_NUM = 2;

constexpr int32_t IDX_2X2_M00 = 0;
constexpr int32_t IDX_2X2_M01 = 1;
constexpr int32_t IDX_2X2_M10 = 2;
constexpr int32_t IDX_2X2_M11 = 3;

constexpr int32_t IDX_3X3_M00 = 0;
constexpr int32_t IDX_3X3_M01 = 1;
constexpr int32_t IDX_3X3_M02 = 2;
constexpr int32_t IDX_3X3_M10 = 3;
constexpr int32_t IDX_3X3_M11 = 4;
constexpr int32_t IDX_3X3_M12 = 5;
constexpr int32_t IDX_3X3_M20 = 6;
constexpr int32_t IDX_3X3_M21 = 7;
constexpr int32_t IDX_3X3_M22 = 8;

constexpr float DET_EPSILON = 1e-7f;
constexpr float DET_EPSILON_NEG = -1e-7f;
} // namespace

// Batched matrix inverse kernel:
// - Double-buffered TQue pipeline (MTE2 -> Scalar -> MTE3 auto-sync)
// - UB-blocked batch processing (singleLoopTask per loop)
// - Row-level vectorized Gauss-Jordan (Muls/Axpy) for N >= 4
// - Division-by-zero protection (+/-1e-7, sign-preserving)
template <typename T> class CloudSolveInvKernel {
  public:
    __aicore__ inline CloudSolveInvKernel() = default;

    __aicore__ inline ~CloudSolveInvKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SolveInvTilingData &tilingData) {
        batchSize = tilingData.batchSize;
        matrixN = tilingData.matrixN;
        padN = tilingData.padN;
        strideN = tilingData.strideN;
        coreDataNum = tilingData.coreDataNum;
        coreDataNumLast = tilingData.coreDataNumLast;
        singleLoopTask = tilingData.singleLoopTask;

        uint32_t currentCoreTask = 0;
        uint32_t offsetIdx = 0;
        if (GetBlockIdx() < coreDataNumLast) {
            currentCoreTask = coreDataNum + 1;
            offsetIdx = GetBlockIdx() * (coreDataNum + 1);
        } else {
            currentCoreTask = coreDataNum;
            offsetIdx = coreDataNumLast * (coreDataNum + 1) + (GetBlockIdx() - coreDataNumLast) * coreDataNum;
        }
        taskNum = currentCoreTask;
        if (singleLoopTask == 0) {
            singleLoopTask = 1;
        }

        xGm.SetGlobalBuffer((__gm__ T *)x + offsetIdx * matrixN * matrixN, taskNum * matrixN * matrixN);
        yGm.SetGlobalBuffer((__gm__ T *)y + offsetIdx * matrixN * matrixN, taskNum * matrixN * matrixN);

        isLargeMatrix = (matrixN > MATRIX_SIZE_3X3);

        if (isLargeMatrix) {
            uint32_t perMatElems = matrixN * strideN;
            uint32_t ioBytes = (singleLoopTask * perMatElems * sizeof(T) + ALIGN_MASK) & ~ALIGN_MASK;
            if (ioBytes == 0) {
                ioBytes = MIN_BUFFER_BYTES;
            }
            pipe.InitBuffer(inQueue, BUFFER_NUM, ioBytes);
            pipe.InitBuffer(outQueue, BUFFER_NUM, ioBytes);

            if constexpr (sizeof(T) != sizeof(float)) {
                uint32_t calcBytes = (singleLoopTask * perMatElems * sizeof(float) + ALIGN_MASK) & ~ALIGN_MASK;
                if (calcBytes == 0) {
                    calcBytes = MIN_BUFFER_BYTES;
                }
                pipe.InitBuffer(calcBufA, calcBytes);
                pipe.InitBuffer(calcBufB, calcBytes);
            }
        } else {
            uint32_t perMatElems = strideN;
            uint32_t ioBytes = (singleLoopTask * perMatElems * sizeof(T) + ALIGN_MASK) & ~ALIGN_MASK;
            if (ioBytes == 0) {
                ioBytes = MIN_BUFFER_BYTES;
            }
            pipe.InitBuffer(inQueue, BUFFER_NUM, ioBytes);
            pipe.InitBuffer(outQueue, BUFFER_NUM, ioBytes);
        }
    }

    __aicore__ inline void Process() {
        if (taskNum == 0) {
            return;
        }
        uint32_t loopCount = (taskNum + singleLoopTask - 1) / singleLoopTask;
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t batchStart = i * singleLoopTask;
            uint32_t curBatch = (batchStart + singleLoopTask > taskNum) ? (taskNum - batchStart) : singleLoopTask;
            CopyIn(batchStart, curBatch);
            Compute(curBatch);
            CopyOut(batchStart, curBatch);
        }
    }

  private:
    __aicore__ inline void CopyIn(uint32_t batchStart, uint32_t curBatch) {
        if (isLargeMatrix) {
            CopyInLarge(batchStart, curBatch);
        } else {
            CopyInSmall(batchStart, curBatch);
        }
    }

    __aicore__ inline void Compute(uint32_t curBatch) {
        if (matrixN == MATRIX_SIZE_2X2) {
            Compute2x2(curBatch);
        } else if (matrixN == MATRIX_SIZE_3X3) {
            Compute3x3(curBatch);
        } else {
            ComputeGauss(curBatch);
        }
    }

    __aicore__ inline void CopyOut(uint32_t batchStart, uint32_t curBatch) {
        if (isLargeMatrix) {
            CopyOutLarge(batchStart, curBatch);
        } else {
            CopyOutSmall(batchStart, curBatch);
        }
    }

    __aicore__ inline void CopyInSmall(uint32_t batchStart, uint32_t curBatch) {
        LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
        uint32_t n2 = matrixN * matrixN;
        uint32_t stride = strideN;
        uint32_t base = batchStart * n2;
        uint16_t byteLen = static_cast<uint16_t>(n2 * sizeof(T));
        for (uint32_t b = 0; b < curBatch; b++) {
            DataCopyParams copyParams{1, byteLen, 0, 0};
            DataCopyPadParams padParams{false, 0, 0, 0};
            DataCopyPad(inLocal[b * stride], xGm[base + b * n2], copyParams, padParams);
        }
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute2x2(uint32_t curBatch) {
        LocalTensor<T> inLocal = inQueue.DeQue<T>();
        LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
        uint32_t stride = strideN;

        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t off = b * stride;
            float a = static_cast<float>(inLocal.GetValue(off + IDX_2X2_M00));
            float bv = static_cast<float>(inLocal.GetValue(off + IDX_2X2_M01));
            float c = static_cast<float>(inLocal.GetValue(off + IDX_2X2_M10));
            float d = static_cast<float>(inLocal.GetValue(off + IDX_2X2_M11));

            float det = a * d - bv * c;
            if (det > DET_EPSILON_NEG && det < DET_EPSILON) {
                det = (det >= 0.0f) ? DET_EPSILON : DET_EPSILON_NEG;
            }
            float invDet = 1.0f / det;

            outLocal.SetValue(off + IDX_2X2_M00, static_cast<T>(d * invDet));
            outLocal.SetValue(off + IDX_2X2_M01, static_cast<T>(-bv * invDet));
            outLocal.SetValue(off + IDX_2X2_M10, static_cast<T>(-c * invDet));
            outLocal.SetValue(off + IDX_2X2_M11, static_cast<T>(a * invDet));
        }

        outQueue.EnQue(outLocal);
        inQueue.FreeTensor(inLocal);
    }

    __aicore__ inline void Compute3x3(uint32_t curBatch) {
        LocalTensor<T> inLocal = inQueue.DeQue<T>();
        LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
        uint32_t stride = strideN;

        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t off = b * stride;
            float a00 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M00));
            float a01 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M01));
            float a02 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M02));
            float a10 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M10));
            float a11 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M11));
            float a12 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M12));
            float a20 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M20));
            float a21 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M21));
            float a22 = static_cast<float>(inLocal.GetValue(off + IDX_3X3_M22));

            float c00 = a11 * a22 - a12 * a21;
            float c01 = -(a10 * a22 - a12 * a20);
            float c02 = a10 * a21 - a11 * a20;
            float c10 = -(a01 * a22 - a02 * a21);
            float c11 = a00 * a22 - a02 * a20;
            float c12 = -(a00 * a21 - a01 * a20);
            float c20 = a01 * a12 - a02 * a11;
            float c21 = -(a00 * a12 - a02 * a10);
            float c22 = a00 * a11 - a01 * a10;

            float det = a00 * c00 + a01 * c01 + a02 * c02;
            if (det > DET_EPSILON_NEG && det < DET_EPSILON) {
                det = (det >= 0.0f) ? DET_EPSILON : DET_EPSILON_NEG;
            }
            float invDet = 1.0f / det;

            outLocal.SetValue(off + IDX_3X3_M00, static_cast<T>(c00 * invDet));
            outLocal.SetValue(off + IDX_3X3_M01, static_cast<T>(c10 * invDet));
            outLocal.SetValue(off + IDX_3X3_M02, static_cast<T>(c20 * invDet));
            outLocal.SetValue(off + IDX_3X3_M10, static_cast<T>(c01 * invDet));
            outLocal.SetValue(off + IDX_3X3_M11, static_cast<T>(c11 * invDet));
            outLocal.SetValue(off + IDX_3X3_M12, static_cast<T>(c21 * invDet));
            outLocal.SetValue(off + IDX_3X3_M20, static_cast<T>(c02 * invDet));
            outLocal.SetValue(off + IDX_3X3_M21, static_cast<T>(c12 * invDet));
            outLocal.SetValue(off + IDX_3X3_M22, static_cast<T>(c22 * invDet));
        }

        outQueue.EnQue(outLocal);
        inQueue.FreeTensor(inLocal);
    }

    __aicore__ inline void CopyOutSmall(uint32_t batchStart, uint32_t curBatch) {
        LocalTensor<T> outLocal = outQueue.DeQue<T>();
        uint32_t n2 = matrixN * matrixN;
        uint32_t stride = strideN;
        uint32_t base = batchStart * n2;
        uint16_t byteLen = static_cast<uint16_t>(n2 * sizeof(T));
        for (uint32_t b = 0; b < curBatch; b++) {
            DataCopyParams copyParams{1, byteLen, 0, 0};
            DataCopyPad(yGm[base + b * n2], outLocal[b * stride], copyParams);
        }
        outQueue.FreeTensor(outLocal);
    }

    __aicore__ inline void CopyInLarge(uint32_t batchStart, uint32_t curBatch) {
        LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t srcOffset = (batchStart + b) * matrixN * matrixN;
            uint32_t dstOffset = b * matrixN * strideN;
            for (uint32_t r = 0; r < matrixN; r++) {
                uint32_t srcRow = srcOffset + r * matrixN;
                uint32_t dstRow = dstOffset + r * strideN;
                DataCopyParams copyParams{1, static_cast<uint16_t>(matrixN * sizeof(T)), 0, 0};
                DataCopyPadParams padParams{true, 0, static_cast<uint8_t>(strideN - matrixN), 0};
                DataCopyPad(inLocal[dstRow], xGm[srcRow], copyParams, padParams);
            }
        }
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void ComputeGauss(uint32_t curBatch) {
        if constexpr (sizeof(T) == sizeof(float)) {
            ComputeGaussFloat(curBatch);
        } else {
            ComputeGaussHalf(curBatch);
        }
    }

    __aicore__ inline void ComputeGaussFloat(uint32_t curBatch) {
        LocalTensor<float> aLocal = inQueue.template DeQue<float>();
        LocalTensor<float> resLocal = outQueue.template AllocTensor<float>();
        uint32_t n = matrixN;
        uint32_t stride = strideN;

        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t off = b * n * stride;
            GaussJordanKernel(aLocal, resLocal, off, n, stride);
        }

        outQueue.EnQue(resLocal);
        inQueue.FreeTensor(aLocal);
    }

    __aicore__ inline void ComputeGaussHalf(uint32_t curBatch) {
        LocalTensor<T> inT = inQueue.DeQue<T>();
        LocalTensor<float> aLocal = calcBufA.Get<float>();
        LocalTensor<float> resLocal = calcBufB.Get<float>();

        uint32_t n = matrixN;
        uint32_t stride = strideN;
        uint32_t perMatElems = n * stride;

        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t ioOff = b * perMatElems;
            for (uint32_t i = 0; i < perMatElems; i++) {
                aLocal.SetValue(ioOff + i, static_cast<float>(inT.GetValue(ioOff + i)));
            }
        }

        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t off = b * n * stride;
            GaussJordanKernel(aLocal, resLocal, off, n, stride);
        }

        LocalTensor<T> outT = outQueue.template AllocTensor<T>();
        for (uint32_t b = 0; b < curBatch; b++) {
            uint32_t ioOff = b * perMatElems;
            for (uint32_t i = 0; i < perMatElems; i++) {
                outT.SetValue(ioOff + i, static_cast<T>(resLocal.GetValue(ioOff + i)));
            }
        }

        outQueue.EnQue(outT);
        inQueue.FreeTensor(inT);
    }

    __aicore__ inline void GaussJordanKernel(
        LocalTensor<float> &aLocal, LocalTensor<float> &resLocal, uint32_t off, uint32_t n, uint32_t stride) {
        Duplicate(resLocal[off], 0.0f, n * stride);
        for (uint32_t i = 0; i < n; i++) {
            resLocal.SetValue(off + i * stride + i, 1.0f);
        }

        for (uint32_t k = 0; k < n; k++) {
            float pivot = aLocal.GetValue(off + k * stride + k);
            if (pivot > DET_EPSILON_NEG && pivot < DET_EPSILON) {
                pivot = (pivot >= 0.0f) ? DET_EPSILON : DET_EPSILON_NEG;
            }
            float invPivot = 1.0f / pivot;

            Muls(aLocal[off + k * stride], aLocal[off + k * stride], invPivot, n);
            Muls(resLocal[off + k * stride], resLocal[off + k * stride], invPivot, n);

            for (uint32_t i = 0; i < n; i++) {
                if (i == k) {
                    continue;
                }
                float factor = aLocal.GetValue(off + i * stride + k);
                if (factor > DET_EPSILON_NEG && factor < DET_EPSILON) {
                    continue;
                }
                Axpy(aLocal[off + i * stride], aLocal[off + k * stride], -factor, n);
                Axpy(resLocal[off + i * stride], resLocal[off + k * stride], -factor, n);
            }
        }
    }

    __aicore__ inline void CopyOutLarge(uint32_t batchStart, uint32_t curBatch) {
        LocalTensor<T> outLocal = outQueue.DeQue<T>();
        uint32_t n = matrixN;
        uint32_t stride = strideN;

        for (uint32_t b = 0; b < curBatch; b++) {
            for (uint32_t r = 0; r < n; r++) {
                uint32_t srcOff = b * n * stride + r * stride;
                uint32_t dstOff = (batchStart + b) * n * n + r * n;
                DataCopyParams copyParams{1, static_cast<uint16_t>(n * sizeof(T)), 0, 0};
                DataCopyPad(yGm[dstOff], outLocal[srcOff], copyParams);
            }
        }
        outQueue.FreeTensor(outLocal);
    }

  private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> calcBufA;
    TBuf<TPosition::VECCALC> calcBufB;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    uint32_t batchSize;
    uint32_t matrixN;
    uint32_t padN;
    uint32_t strideN;
    uint32_t taskNum;
    uint32_t coreDataNum;
    uint32_t coreDataNumLast;
    uint32_t singleLoopTask;
    bool isLargeMatrix;
};

extern "C" __global__ __aicore__ void cloud_solve_inv(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(solveInvTiling, tiling);
    if (solveInvTiling.dataType == 1) {
        CloudSolveInvKernel<half> kernel;
        kernel.Init(x, y, solveInvTiling);
        kernel.Process();
    } else {
        CloudSolveInvKernel<float> kernel;
        kernel.Init(x, y, solveInvTiling);
        kernel.Process();
    }
}
