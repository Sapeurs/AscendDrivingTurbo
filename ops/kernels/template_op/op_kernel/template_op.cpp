/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * 
 * Template Operator - Kernel Side Implementation (AscendC)
 * 
 * This is a template for creating new kernel implementations.
 * Use AscendC API for efficient kernel development.
 */

#include "kernel_operator.h"
#include "template_op_tiling.h"

using namespace AscendC;

class TemplateOpKernel {
public:
    __aicore__ inline TemplateOpKernel() {}
    
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, int32_t totalLength)
    {
        this->totalLength = totalLength;
        
        // Get tiling data from global memory
        auto tiling = reinterpret_cast<optiling::TemplateOpTilingData*>(TILING_ADDR);
        
        this->coreData = tiling->GetCoreData();
        this->coreUsed = tiling->GetCoreUsed();
        this->copyLoop = tiling->GetCopyLoop();
        this->copyTail = tiling->GetCopyTail();
        this->lastCopyLoop = tiling->GetLastCopyLoop();
        this->lastCopyTail = tiling->GetLastCopyTail();
        this->availableUbSize = tiling->GetAvailableUbSize();
        
        // Initialize input/output global buffers
        xGm.SetGlobalBuffer((__gm__ DT_FLOAT32*)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ DT_FLOAT32*)y, totalLength);
        
        // Calculate work range for this core
        auto blockIndex = GetBlockIdx();
        this->blockStart = blockIndex * coreData;
        this->blockEnd = (blockIndex + 1) * coreData;
        if (blockEnd > totalLength) {
            blockEnd = totalLength;
        }
        this->dataLength = blockEnd - blockStart;
    }
    
    __aicore__ inline void Process()
    {
        // Copy data from global memory to unified memory
        int32_t copyLength = dataLength;
        int32_t offset = 0;
        
        while (copyLength > 0) {
            int32_t curCopySize = copyLength > availableUbSize ? availableUbSize : copyLength;
            
            // Copy to UB
            DataCopy(xBuf, xGm.GetOffset(blockStart + offset), curCopySize);
            
            // Process data (example: identity operation)
            // Replace this with your actual kernel logic
            for (int32_t i = 0; i < curCopySize; i++) {
                yBuf.SetValue(i, xBuf.GetValue(i));
            }
            
            // Copy back to GM
            DataCopy(yGm.GetOffset(blockStart + offset), yBuf, curCopySize);
            
            offset += curCopySize;
            copyLength -= curCopySize;
        }
    }

private:
    // Kernel parameters
    int32_t totalLength;
    int32_t coreData;
    int32_t coreUsed;
    int32_t copyLoop;
    int32_t copyTail;
    int32_t lastCopyLoop;
    int32_t lastCopyTail;
    int32_t availableUbSize;
    int32_t blockStart;
    int32_t blockEnd;
    int32_t dataLength;
    
    // Buffers
    GlobalTensor<DT_FLOAT32> xGm;
    GlobalTensor<DT_FLOAT32> yGm;
    TBuf<DT_FLOAT32> xBuf;
    TBuf<DT_FLOAT32> yBuf;
};

extern "C" __global__ __opencl__ void template_op_kernel(
    GM_ADDR x, GM_ADDR y, int32_t totalLength)
{
    TemplateOpKernel op;
    op.Init(x, y, totalLength);
    op.Process();
}

extern "C" __global__ __aicore__ void template_op_kernel_impl(
    GM_ADDR x, GM_ADDR y, int32_t totalLength)
{
    TemplateOpKernel op;
    op.Init(x, y, totalLength);
    op.Process();
}