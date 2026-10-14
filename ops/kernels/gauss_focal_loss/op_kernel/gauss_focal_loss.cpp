/*
* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/

#include "kernel_operator.h"

using namespace AscendC;

// TQue 双缓冲，提升 MTE2/V/MTE3 流水线并行度
constexpr int32_t BUFFER_NUM = 2;

class KernelGaussFocalLoss {
public:
    __aicore__ inline KernelGaussFocalLoss() {}
    
    __aicore__ inline void Init(GM_ADDR pred, GM_ADDR target, GM_ADDR out, GaussFocalLossTilingData* tilingData)
    {
        this->alpha = tilingData->alpha;
        this->gamma = tilingData->gamma;
        this->pos_weight = tilingData->pos_weight;
        this->neg_weight = tilingData->neg_weight;
        this->eps = tilingData->eps;
        
        uint32_t coreIdx = GetBlockIdx();
        uint32_t totalCores = tilingData->used_core_num;
        
        if (coreIdx >= totalCores) {
            this->coreLength = 0;
            return;
        }

        if (coreIdx < totalCores - 1) {
            this->coreLength = tilingData->blockLength; 
            uint32_t offset = coreIdx * this->coreLength;
            predGm.SetGlobalBuffer((__gm__ float*)pred + offset);
            targetGm.SetGlobalBuffer((__gm__ float*)target + offset);
            outGm.SetGlobalBuffer((__gm__ float*)out + offset);
        } else {
            this->coreLength = tilingData->last_tile_num;
            uint32_t offset = (totalCores - 1) * tilingData->blockLength;
            predGm.SetGlobalBuffer((__gm__ float*)pred + offset);
            targetGm.SetGlobalBuffer((__gm__ float*)target + offset);
            outGm.SetGlobalBuffer((__gm__ float*)out + offset);
        }

        this->tileNum = tilingData->tile_num; 
        
        // 输入/输出用 TQue 自动管理 MTE2→V→MTE3 流水线同步
        pipe.InitBuffer(predInQueue, BUFFER_NUM, this->tileNum * sizeof(float));
        pipe.InitBuffer(targetInQueue, BUFFER_NUM, this->tileNum * sizeof(float));
        pipe.InitBuffer(outOutQueue, BUFFER_NUM, this->tileNum * sizeof(float));
        // 临时缓冲区用 TBuf (无需队列)
        pipe.InitBuffer(tmpBuf1, this->tileNum * sizeof(float));
        pipe.InitBuffer(tmpBuf2, this->tileNum * sizeof(float));
        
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
        // AllocTensor 分配 LocalTensor
        LocalTensor<float> predLocal = predInQueue.AllocTensor<float>();
        LocalTensor<float> targetLocal = targetInQueue.AllocTensor<float>();
        
        // DataCopyPad 支持非对齐长度，blockLen 单位为字节
        DataCopyParams copyParams{1, (uint16_t)(len * sizeof(float)), 0, 0};
        DataCopyPadParams padParams{false, 0, 0, 0};
        
        DataCopyPad(predLocal, predGm[offset], copyParams, padParams);
        DataCopyPad(targetLocal, targetGm[offset], copyParams, padParams);
        
        // EnQue 自动管理 MTE2→V 同步
        predInQueue.EnQue(predLocal);
        targetInQueue.EnQue(targetLocal);
    }
    
    __aicore__ inline void Compute(uint32_t len)
    {
        // DeQue 等待数据就绪 (自动 MTE2→V 同步)
        LocalTensor<float> predLocal = predInQueue.DeQue<float>();
        LocalTensor<float> targetLocal = targetInQueue.DeQue<float>();
        LocalTensor<float> outLocal = outOutQueue.AllocTensor<float>();
        LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
        
        // ==================== 1. 计算正样本损失 (pos_loss) ====================
        // 计算 log(pred + eps) -> 存入 tmp1，eps 避免 pred=0 时 ln(0) 产生 NaN
        Adds(tmp1, predLocal, this->eps, len);
        Ln(tmp1, tmp1, len);
        
        // 计算 (1 - pred) ^ alpha -> 存入 tmp2
        // 注意: 加 eps 避免 pred=1 时 ln(0) 产生 NaN
        Muls(tmp2, predLocal, -1.0f, len);
        Adds(tmp2, tmp2, 1.0f, len);
        Adds(tmp2, tmp2, this->eps, len);
        Ln(tmp2, tmp2, len);
        Muls(tmp2, tmp2, this->alpha, len);
        Exp(tmp2, tmp2, len);
        
        // 组合 pos_loss = -log(pred + eps) * (1 - pred)^alpha * target * pos_weight
        Mul(tmp1, tmp1, tmp2, len);
        Mul(tmp1, tmp1, targetLocal, len);
        Muls(outLocal, tmp1, -this->pos_weight, len);
        
        // ==================== 2. 计算负样本损失 (neg_loss) ====================
        // 计算 log(1 - pred + eps) -> 存入 tmp2，eps 避免 pred=1 时 ln(0)
        Muls(tmp2, predLocal, -1.0f, len);
        Adds(tmp2, tmp2, 1.0f, len);
        Adds(tmp2, tmp2, this->eps, len);
        Ln(tmp2, tmp2, len);
        
        // 计算 pred ^ alpha -> 存入 tmp1
        // 注意: 加 eps 避免 pred=0 时 ln(0) 产生 NaN
        Adds(tmp1, predLocal, this->eps, len);
        Ln(tmp1, tmp1, len);
        Muls(tmp1, tmp1, this->alpha, len);
        Exp(tmp1, tmp1, len);
        
        // 计算 neg_weights = (1 - target)^gamma -> 存入 tmp1 (复用)
        // 对二值目标, (1-target)^gamma == (1-target); 对连续目标, 需要应用 gamma
        Mul(tmp2, tmp2, tmp1, len); // tmp2 = log(1 - pred + eps) * pred^alpha
        Muls(tmp1, targetLocal, -1.0f, len);
        Adds(tmp1, tmp1, 1.0f, len);
        Adds(tmp1, tmp1, this->eps, len); // 加 eps 避免 target=1 时 ln(0)
        Ln(tmp1, tmp1, len);
        Muls(tmp1, tmp1, this->gamma, len);
        Exp(tmp1, tmp1, len); // tmp1 = (1 - target)^gamma
        
        // 组合 neg_loss 并累加到 outLocal
        Mul(tmp2, tmp2, tmp1, len);
        Muls(tmp2, tmp2, -this->neg_weight, len);
        
        // 总损失 = pos_loss + neg_loss
        Add(outLocal, outLocal, tmp2, len);
        
        // EnQue 输出 (自动 V→MTE3 同步)
        outOutQueue.EnQue(outLocal);
        // 释放输入 (只 DeQue 一次，避免 double DeQue)
        predInQueue.FreeTensor(predLocal);
        targetInQueue.FreeTensor(targetLocal);
    }
    
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        // DeQue 等待计算完成 (自动 V→MTE3 同步)
        LocalTensor<float> outLocal = outOutQueue.DeQue<float>();
        
        DataCopyParams copyParams{1, (uint16_t)(len * sizeof(float)), 0, 0};
        DataCopyPad(outGm[offset], outLocal, copyParams);
        
        outOutQueue.FreeTensor(outLocal);
    }

    TPipe pipe;
    // TQue 自动管理 MTE2→V→MTE3 流水线同步
    TQue<QuePosition::VECIN, BUFFER_NUM> predInQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetInQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outOutQueue;
    // 临时缓冲区用 TBuf
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;
    
    GlobalTensor<float> predGm;
    GlobalTensor<float> targetGm;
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

extern "C" __global__ __aicore__ void gauss_focal_loss(
    GM_ADDR pred, GM_ADDR target, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelGaussFocalLoss op;
    op.Init(pred, target, out, &tiling_data);
    op.Process();
}
