/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelGaussFocalLossGrad {
public:
    __aicore__ inline KernelGaussFocalLossGrad() {}

    __aicore__ inline void Init(GM_ADDR pred, GM_ADDR target, GM_ADDR grad_out, GM_ADDR out,
                                GaussFocalLossTilingData* tilingData)
    {
        this->alpha      = tilingData->alpha;
        this->gamma      = tilingData->gamma;
        this->pos_weight = tilingData->pos_weight;
        this->neg_weight = tilingData->neg_weight;
        this->eps        = tilingData->eps;

        uint32_t coreIdx    = GetBlockIdx();
        uint32_t totalCores = tilingData->used_core_num;

        if (coreIdx >= totalCores) {
            this->coreLength = 0;
            return;
        }

        if (coreIdx < totalCores - 1) {
            this->coreLength = tilingData->blockLength;
            uint32_t offset  = coreIdx * this->coreLength;
            predGm.SetGlobalBuffer((__gm__ float*)pred + offset);
            targetGm.SetGlobalBuffer((__gm__ float*)target + offset);
            gradOutGm.SetGlobalBuffer((__gm__ float*)grad_out + offset);
            outGm.SetGlobalBuffer((__gm__ float*)out + offset);
        } else {
            this->coreLength = tilingData->last_tile_num;
            uint32_t offset  = (totalCores - 1) * tilingData->blockLength;
            predGm.SetGlobalBuffer((__gm__ float*)pred + offset);
            targetGm.SetGlobalBuffer((__gm__ float*)target + offset);
            gradOutGm.SetGlobalBuffer((__gm__ float*)grad_out + offset);
            outGm.SetGlobalBuffer((__gm__ float*)out + offset);
        }

        this->tileNum = tilingData->tile_num;

        pipe.InitBuffer(predInQueue,     BUFFER_NUM, this->tileNum * sizeof(float));
        pipe.InitBuffer(targetInQueue,   BUFFER_NUM, this->tileNum * sizeof(float));
        pipe.InitBuffer(gradOutInQueue,  BUFFER_NUM, this->tileNum * sizeof(float));
        pipe.InitBuffer(outOutQueue,     BUFFER_NUM, this->tileNum * sizeof(float));
        // 5 个临时缓冲区用于中间计算
        pipe.InitBuffer(tmpBuf1, this->tileNum * sizeof(float));
        pipe.InitBuffer(tmpBuf2, this->tileNum * sizeof(float));
        pipe.InitBuffer(tmpBuf3, this->tileNum * sizeof(float));
        pipe.InitBuffer(tmpBuf4, this->tileNum * sizeof(float));
        pipe.InitBuffer(tmpBuf5, this->tileNum * sizeof(float));

        this->loopCount = (this->coreLength + this->tileNum - 1) / this->tileNum;
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) return;

        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t offset = i * this->tileNum;
            uint32_t len = this->tileNum;
            if (i == loopCount - 1) {
                len = this->coreLength - i * this->tileNum;
            }
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<float> predLocal    = predInQueue.AllocTensor<float>();
        LocalTensor<float> targetLocal  = targetInQueue.AllocTensor<float>();
        LocalTensor<float> gradOutLocal = gradOutInQueue.AllocTensor<float>();

        DataCopyParams copyParams{1, (uint16_t)(len * sizeof(float)), 0, 0};
        DataCopyPadParams padParams{false, 0, 0, 0};

        DataCopyPad(predLocal,    predGm[offset],    copyParams, padParams);
        DataCopyPad(targetLocal,  targetGm[offset],  copyParams, padParams);
        DataCopyPad(gradOutLocal, gradOutGm[offset], copyParams, padParams);

        predInQueue.EnQue(predLocal);
        targetInQueue.EnQue(targetLocal);
        gradOutInQueue.EnQue(gradOutLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<float> predLocal    = predInQueue.DeQue<float>();
        LocalTensor<float> targetLocal  = targetInQueue.DeQue<float>();
        LocalTensor<float> gradOutLocal = gradOutInQueue.DeQue<float>();
        LocalTensor<float> outLocal     = outOutQueue.AllocTensor<float>();

        LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
        LocalTensor<float> tmp3 = tmpBuf3.Get<float>();
        LocalTensor<float> tmp4 = tmpBuf4.Get<float>();
        LocalTensor<float> tmp5 = tmpBuf5.Get<float>();

        // ============================================================
        // 梯度 dL/dp:
        //   dL/dp = pos_w * t * a * log(p+eps) * (1-p)^(a-1)         [Term1]
        //         - pos_w * t * (1-p)^a / (p+eps)                     [Term2]
        //         + neg_w * (1-t)^g * p^a / (1-p+eps)                 [Term3]
        //         - neg_w * (1-t)^g * a * log(1-p+eps) * p^(a-1)       [Term4]
        //
        // 优化: 复用 (1-p)^(a-1) 推导 (1-p)^a, 复用 p^(a-1) 推导 p^a
        // 原始: 3 Ln + 8 Exp = 11 次超越运算
        // 优化: 3 Ln + 6 Exp = 9 次超越运算 (省 2 次 Exp)
        // ============================================================

        // ---- Phase 1: log(p+eps) 和 log(1-p+eps) ----
        Adds(tmp1, predLocal, this->eps, len);
        Ln(tmp2, tmp1, len);

        Muls(tmp3, predLocal, -1.0f, len);
        Adds(tmp3, tmp3, 1.0f + this->eps, len);
        Ln(tmp4, tmp3, len);

        // ---- Phase 2: (1-p)^(a-1) 和 Term1 ----
        Muls(tmp1, tmp4, this->alpha - 1.0f, len);
        Exp(tmp1, tmp1, len);

        Mul(outLocal, tmp2, tmp1, len);
        Muls(outLocal, outLocal, this->pos_weight * this->alpha, len);
        Mul(outLocal, outLocal, targetLocal, len);

        // ---- Phase 3: Term2, 复用 (1-p+eps)^(a-1), (1-p+eps)^a = (1-p+eps)^(a-1) * (1-p+eps) ----
        Muls(tmp5, predLocal, -1.0f, len);
        Adds(tmp5, tmp5, 1.0f + this->eps, len);
        Mul(tmp1, tmp1, tmp5, len);

        Muls(tmp3, tmp2, -1.0f, len);
        Exp(tmp3, tmp3, len);

        Mul(tmp1, tmp1, tmp3, len);
        Muls(tmp1, tmp1, this->pos_weight, len);
        Mul(tmp1, tmp1, targetLocal, len);
        Sub(outLocal, outLocal, tmp1, len);

        // ---- Phase 4: (p+eps)^(a-1), Term3, (1-t)^gamma ----
        Muls(tmp1, tmp2, this->alpha - 1.0f, len);
        Exp(tmp1, tmp1, len);

        Adds(tmp3, predLocal, this->eps, len);
        Mul(tmp3, tmp1, tmp3, len);

        Muls(tmp5, tmp4, -1.0f, len);
        Exp(tmp5, tmp5, len);

        Mul(tmp3, tmp3, tmp5, len);
        Muls(tmp3, tmp3, this->neg_weight, len);

        Muls(tmp5, targetLocal, -1.0f, len);
        Adds(tmp5, tmp5, 1.0f + this->eps, len);
        Ln(tmp5, tmp5, len);
        Muls(tmp5, tmp5, this->gamma, len);
        Exp(tmp5, tmp5, len);

        Mul(tmp3, tmp3, tmp5, len);
        Add(outLocal, outLocal, tmp3, len);

        // ---- Phase 5: Term4, 复用 p^(a-1) ----
        Mul(tmp1, tmp1, tmp4, len);
        Mul(tmp1, tmp1, tmp5, len);
        Muls(tmp1, tmp1, this->neg_weight * this->alpha, len);
        Sub(outLocal, outLocal, tmp1, len);

        // ---- Phase 6: grad_pred = dL/dp * grad_output ----
        Mul(outLocal, outLocal, gradOutLocal, len);

        outOutQueue.EnQue(outLocal);
        predInQueue.FreeTensor(predLocal);
        targetInQueue.FreeTensor(targetLocal);
        gradOutInQueue.FreeTensor(gradOutLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<float> outLocal = outOutQueue.DeQue<float>();

        DataCopyParams copyParams{1, (uint16_t)(len * sizeof(float)), 0, 0};
        DataCopyPad(outGm[offset], outLocal, copyParams);

        outOutQueue.FreeTensor(outLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> predInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutInQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outOutQueue;
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;
    TBuf<TPosition::VECCALC> tmpBuf3;
    TBuf<TPosition::VECCALC> tmpBuf4;
    TBuf<TPosition::VECCALC> tmpBuf5;

    GlobalTensor<float> predGm;
    GlobalTensor<float> targetGm;
    GlobalTensor<float> gradOutGm;
    GlobalTensor<float> outGm;

    uint32_t coreLength;
    uint32_t tileNum;
    uint32_t loopCount;

    float alpha;
    float gamma;
    float pos_weight;
    float neg_weight;
    float eps;
};

extern "C" __global__ __aicore__ void gauss_focal_loss_grad(
    GM_ADDR pred, GM_ADDR target, GM_ADDR grad_out, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelGaussFocalLossGrad op;
    op.Init(pred, target, grad_out, out, &tiling_data);
    op.Process();
}
