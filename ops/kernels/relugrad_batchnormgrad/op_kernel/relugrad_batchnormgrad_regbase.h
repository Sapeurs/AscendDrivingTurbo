/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingRelugradBatchnormgrad 的 RegBase（DAV_3510 / arch35）计算路径。
 *
 * 参与编译的条件：__CCE_AICORE__ == 310 且未定义 BNGR_DISABLE_REGBASE
 * （如需回退 MemBase，编译时加 -DBNGR_DISABLE_REGBASE）。
 *
 * 该路径只替换“单 tile 的向量计算链”，GM 搬运、tile 切分、mask/cache 布局与 MemBase 一致。
 * mask 落盘路径需要把 MaskReg 打包成 1bit/元素，因此 RegBase 只在“无 mask 落盘”时启用
 * （maskByteOff < 0）。
 */
#ifndef RELUGRAD_BATCHNORMGRAD_REGBASE_H
#define RELUGRAD_BATCHNORMGRAD_REGBASE_H

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310) && !defined(BNGR_DISABLE_REGBASE)

#include "kernel_operator.h"

namespace RelugradBatchnormgradRegbase {
using namespace AscendC;

constexpr uint32_t VL_F32 = 64; // fp32 单 repeat 元素数（256B）

__aicore__ inline uint32_t CurCnt(uint32_t left) {
    return left < VL_F32 ? left : VL_F32;
}

// ---------------------------------------------------------------------------
// pass1（无 mask 落盘）：accDy += dyhat；accX += dyhat*(x-mean)
// 输入/输出均为 UB 指针；acc 为位置空间（tile 内偏移 r*64）。
// ---------------------------------------------------------------------------
__aicore__ inline void ReduceNoCacheVf(__ubuf__ float *grad, __ubuf__ float *relu,
    __ubuf__ float *x, __ubuf__ float *accDy, __ubuf__ float *accX, uint32_t cnt, float mean) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vGrad;
        MicroAPI::RegTensor<float> vRelu;
        MicroAPI::RegTensor<float> vX;
        MicroAPI::RegTensor<float> vZero;
        MicroAPI::RegTensor<float> vNegMean;
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vProd;
        MicroAPI::RegTensor<float> vAcc;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vZero, 0.0f, mAll);
        MicroAPI::Duplicate(vNegMean, -mean, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            MicroAPI::LoadAlign(vGrad, grad + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::LoadAlign(vRelu, relu + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::LoadAlign(vX, x + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::MaskReg mPos;
            MicroAPI::Compare<float, CMPMODE::GT>(mPos, vRelu, vZero, m);
            MicroAPI::Select(vDy, vGrad, vZero, mPos);
            MicroAPI::Add(vXmu, vX, vNegMean, m);
            MicroAPI::Mul(vProd, vXmu, vDy, m);
            MicroAPI::LoadAlign(vAcc, accDy + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::Add(vAcc, vAcc, vDy, m);
            MicroAPI::StoreAlign(accDy + static_cast<uint32_t>(r) * VL_F32, vAcc, m);
            MicroAPI::LoadAlign(vAcc, accX + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::Add(vAcc, vAcc, vProd, m);
            MicroAPI::StoreAlign(accX + static_cast<uint32_t>(r) * VL_F32, vAcc, m);
        }
    }
}

// ---------------------------------------------------------------------------
// pass2（无 cache、无 mask）：dx = dxScale*(dyhat - meanDy - (x-mean)*xhatScale)
// ---------------------------------------------------------------------------
__aicore__ inline void DxNoCacheVf(__ubuf__ float *grad, __ubuf__ float *relu,
    __ubuf__ float *x, __ubuf__ float *dx, uint32_t cnt, float mean, float meanDy,
    float xhatScale, float dxScale) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vGrad;
        MicroAPI::RegTensor<float> vRelu;
        MicroAPI::RegTensor<float> vX;
        MicroAPI::RegTensor<float> vZero;
        MicroAPI::RegTensor<float> vNegMean;
        MicroAPI::RegTensor<float> vNegMeanDy;
        MicroAPI::RegTensor<float> vXhatScale;
        MicroAPI::RegTensor<float> vDxScale;
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vTmp;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vZero, 0.0f, mAll);
        MicroAPI::Duplicate(vNegMean, -mean, mAll);
        MicroAPI::Duplicate(vNegMeanDy, -meanDy, mAll);
        MicroAPI::Duplicate(vXhatScale, xhatScale, mAll);
        MicroAPI::Duplicate(vDxScale, dxScale, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            MicroAPI::LoadAlign(vGrad, grad + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::LoadAlign(vRelu, relu + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::LoadAlign(vX, x + static_cast<uint32_t>(r) * VL_F32);
            MicroAPI::MaskReg mPos;
            MicroAPI::Compare<float, CMPMODE::GT>(mPos, vRelu, vZero, m);
            MicroAPI::Select(vDy, vGrad, vZero, mPos);          // dyhat
            MicroAPI::Add(vXmu, vX, vNegMean, m);               // x - mean
            MicroAPI::Add(vDy, vDy, vNegMeanDy, m);             // dyhat - meanDy
            MicroAPI::Mul(vXmu, vXmu, vXhatScale, m);           // (x-mean)*xhatScale
            MicroAPI::Sub(vTmp, vDy, vXmu, m);
            MicroAPI::Mul(vTmp, vTmp, vDxScale, m);
            MicroAPI::StoreAlign(dx + static_cast<uint32_t>(r) * VL_F32, vTmp, m);
        }
    }
}

// ---------------------------------------------------------------------------
// route3 pass1：缓存 dyhat(+xmu) 并累加；pos = 通道内元素偏移
// ---------------------------------------------------------------------------
__aicore__ inline void ReduceCache2Vf(__ubuf__ float *grad, __ubuf__ float *relu,
    __ubuf__ float *x, __ubuf__ float *accDy, __ubuf__ float *accX,
    __ubuf__ float *dyHatCache, __ubuf__ float *xmuCache, uint32_t cnt, uint32_t pos, float mean) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vGrad;
        MicroAPI::RegTensor<float> vRelu;
        MicroAPI::RegTensor<float> vX;
        MicroAPI::RegTensor<float> vZero;
        MicroAPI::RegTensor<float> vNegMean;
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vProd;
        MicroAPI::RegTensor<float> vAcc;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vZero, 0.0f, mAll);
        MicroAPI::Duplicate(vNegMean, -mean, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            uint32_t off = static_cast<uint32_t>(r) * VL_F32;
            MicroAPI::LoadAlign(vGrad, grad + off);
            MicroAPI::LoadAlign(vRelu, relu + off);
            MicroAPI::LoadAlign(vX, x + off);
            MicroAPI::MaskReg mPos;
            MicroAPI::Compare<float, CMPMODE::GT>(mPos, vRelu, vZero, m);
            MicroAPI::Select(vDy, vGrad, vZero, mPos);
            MicroAPI::Add(vXmu, vX, vNegMean, m);
            MicroAPI::Mul(vProd, vXmu, vDy, m);
            MicroAPI::StoreAlign(dyHatCache + pos + off, vDy, m);
            MicroAPI::StoreAlign(xmuCache + pos + off, vXmu, m);
            MicroAPI::LoadAlign(vAcc, accDy + off);
            MicroAPI::Add(vAcc, vAcc, vDy, m);
            MicroAPI::StoreAlign(accDy + off, vAcc, m);
            MicroAPI::LoadAlign(vAcc, accX + off);
            MicroAPI::Add(vAcc, vAcc, vProd, m);
            MicroAPI::StoreAlign(accX + off, vAcc, m);
        }
    }
}

__aicore__ inline void ReduceCache1Vf(__ubuf__ float *grad, __ubuf__ float *relu,
    __ubuf__ float *x, __ubuf__ float *accDy, __ubuf__ float *accX,
    __ubuf__ float *dyHatCache, uint32_t cnt, uint32_t pos, float mean) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vGrad;
        MicroAPI::RegTensor<float> vRelu;
        MicroAPI::RegTensor<float> vX;
        MicroAPI::RegTensor<float> vZero;
        MicroAPI::RegTensor<float> vNegMean;
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vProd;
        MicroAPI::RegTensor<float> vAcc;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vZero, 0.0f, mAll);
        MicroAPI::Duplicate(vNegMean, -mean, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            uint32_t off = static_cast<uint32_t>(r) * VL_F32;
            MicroAPI::LoadAlign(vGrad, grad + off);
            MicroAPI::LoadAlign(vRelu, relu + off);
            MicroAPI::LoadAlign(vX, x + off);
            MicroAPI::MaskReg mPos;
            MicroAPI::Compare<float, CMPMODE::GT>(mPos, vRelu, vZero, m);
            MicroAPI::Select(vDy, vGrad, vZero, mPos);
            MicroAPI::Add(vXmu, vX, vNegMean, m);
            MicroAPI::Mul(vProd, vXmu, vDy, m);
            MicroAPI::StoreAlign(dyHatCache + pos + off, vDy, m);
            MicroAPI::LoadAlign(vAcc, accDy + off);
            MicroAPI::Add(vAcc, vAcc, vDy, m);
            MicroAPI::StoreAlign(accDy + off, vAcc, m);
            MicroAPI::LoadAlign(vAcc, accX + off);
            MicroAPI::Add(vAcc, vAcc, vProd, m);
            MicroAPI::StoreAlign(accX + off, vAcc, m);
        }
    }
}

// ---------------------------------------------------------------------------
// route3 pass2：cache2（零 GM 读）/ cache1（只读 x）
// ---------------------------------------------------------------------------
__aicore__ inline void DxCache2Vf(__ubuf__ float *dyHatCache, __ubuf__ float *xmuCache,
    __ubuf__ float *dx, uint32_t cnt, uint32_t pos, float a, float b, float c) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vTmp;
        MicroAPI::RegTensor<float> vDx;
        MicroAPI::RegTensor<float> vA;
        MicroAPI::RegTensor<float> vB;
        MicroAPI::RegTensor<float> vC;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vA, a, mAll);
        MicroAPI::Duplicate(vB, b, mAll);
        MicroAPI::Duplicate(vC, c, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            uint32_t off = static_cast<uint32_t>(r) * VL_F32;
            MicroAPI::LoadAlign(vDy, dyHatCache + pos + off);
            MicroAPI::LoadAlign(vXmu, xmuCache + pos + off);
            MicroAPI::Mul(vDx, vDy, vA, m);
            MicroAPI::Add(vDx, vDx, vB, m);
            MicroAPI::Mul(vTmp, vXmu, vC, m);
            MicroAPI::Add(vDx, vDx, vTmp, m);
            MicroAPI::StoreAlign(dx + off, vDx, m);
        }
    }
}

__aicore__ inline void DxCache1Vf(__ubuf__ float *dyHatCache, __ubuf__ float *x,
    __ubuf__ float *dx, uint32_t cnt, uint32_t pos, float mean, float a, float b, float c) {
    uint16_t reps = static_cast<uint16_t>((cnt + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vDy;
        MicroAPI::RegTensor<float> vX;
        MicroAPI::RegTensor<float> vXmu;
        MicroAPI::RegTensor<float> vTmp;
        MicroAPI::RegTensor<float> vDx;
        MicroAPI::RegTensor<float> vNegMean;
        MicroAPI::RegTensor<float> vA;
        MicroAPI::RegTensor<float> vB;
        MicroAPI::RegTensor<float> vC;
        MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vNegMean, -mean, mAll);
        MicroAPI::Duplicate(vA, a, mAll);
        MicroAPI::Duplicate(vB, b, mAll);
        MicroAPI::Duplicate(vC, c, mAll);
        uint32_t left = cnt;
        for (uint16_t r = 0; r < reps; ++r) {
            uint32_t cur = CurCnt(left);
            MicroAPI::MaskReg m = MicroAPI::UpdateMask<float>(cur);
            left -= cur;
            uint32_t off = static_cast<uint32_t>(r) * VL_F32;
            MicroAPI::LoadAlign(vDy, dyHatCache + pos + off);
            MicroAPI::LoadAlign(vX, x + off);
            MicroAPI::Add(vXmu, vX, vNegMean, m);
            MicroAPI::Mul(vDx, vDy, vA, m);
            MicroAPI::Add(vDx, vDx, vB, m);
            MicroAPI::Mul(vTmp, vXmu, vC, m);
            MicroAPI::Add(vDx, vDx, vTmp, m);
            MicroAPI::StoreAlign(dx + off, vDx, m);
        }
    }
}

} // namespace RelugradBatchnormgradRegbase

#endif // __CCE_AICORE__ == 310 && !BNGR_DISABLE_REGBASE
#endif // RELUGRAD_BATCHNORMGRAD_REGBASE_H
