/*

Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

本文件 A2/A3(ascend910b/ascend910_93) 与 A5(ascend950) 构建共用：
kernel 侧以 __CCE_AICORE__ == 310 区分 A5 代码（CANN 编译 ascend950 时自动定义），
host 侧对应宏为 __DRIVING_HOST_AICORE__ == 310（op_host/boxes_overlap_bev_v1.cpp）。
*/

#ifndef BOXES_OVERLAP_BEV_V1_H
#define BOXES_OVERLAP_BEV_V1_H

#include <type_traits>
#include "kernel_operator.h"
#include "boxes_operator_utils.h"
#include "boxes_overlap_bev_v1_base.h"
using namespace AscendC;

#if __CCE_AICORE__ == 310
namespace boxes_overlap_bev_v1_arch35 {

__aicore__ inline uint32_t GetOneRepElmFp32() { return GetVecLen() / sizeof(float); }

struct VfLoop {
    const uint32_t oneRepElm;
    const uint16_t repeatTimes;
    __aicore__ inline explicit VfLoop(const uint32_t calCount)
        : oneRepElm(GetVecLen() / sizeof(float)),
          repeatTimes(static_cast<uint16_t>((calCount + oneRepElm - 1) / oneRepElm))
    {}
    __aicore__ inline uint32_t Count(const uint16_t r, const uint32_t calCount) const
    {
        const uint32_t remain = calCount - static_cast<uint32_t>(r) * oneRepElm;
        return (remain < oneRepElm) ? remain : oneRepElm;
    }
};

__aicore__ inline void OverlapMaskVf(
    MicroAPI::RegTensor<float>& out, MicroAPI::RegTensor<float>& vMin, MicroAPI::RegTensor<float>& vMax,
    MicroAPI::RegTensor<float>& vLe, MicroAPI::RegTensor<float>& vF, MicroAPI::RegTensor<float>& vT,
    MicroAPI::RegTensor<float>& vMax2, MicroAPI::RegTensor<float>& vMin2, MicroAPI::RegTensor<float>& vOnes,
    MicroAPI::RegTensor<float>& vZeros, MicroAPI::MaskReg& mGT, MicroAPI::MaskReg& mask)
{
    MicroAPI::Compare<float, CMPMODE::GT>(mGT, vF, vT, mask);
    MicroAPI::Select(vMin, vT, vF, mGT);
    MicroAPI::Select(vMax, vF, vT, mGT);

    MicroAPI::Compare<float, CMPMODE::GT>(mGT, vMin, vMax2, mask);
    MicroAPI::Select(vLe, vZeros, vOnes, mGT);

    MicroAPI::Compare<float, CMPMODE::GT>(mGT, vMin2, vMax, mask);
    MicroAPI::Select(out, vZeros, vOnes, mGT);

    MicroAPI::Mul(out, vLe, out, mask);
}

__aicore__ inline void CrossReg(
    MicroAPI::RegTensor<float>& out, MicroAPI::RegTensor<float>& px, MicroAPI::RegTensor<float>& py,
    MicroAPI::RegTensor<float>& qx, MicroAPI::RegTensor<float>& qy, MicroAPI::RegTensor<float>& tmp,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::Mul(out, px, qy, mask);
    MicroAPI::Mul(tmp, qx, py, mask);
    MicroAPI::Sub(out, out, tmp, mask);
}

__aicore__ inline void RotatePointReg(
    MicroAPI::RegTensor<float>& xc, MicroAPI::RegTensor<float>& yc, MicroAPI::RegTensor<float>& dx,
    MicroAPI::RegTensor<float>& dy, MicroAPI::RegTensor<float>& sin, MicroAPI::RegTensor<float>& cos,
    MicroAPI::RegTensor<float>& x, MicroAPI::RegTensor<float>& y, MicroAPI::RegTensor<float>& sel,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::Mul(xc, dx, cos, mask);
    MicroAPI::Mul(sel, dy, sin, mask);
    MicroAPI::Add(xc, xc, sel, mask);
    MicroAPI::Add(xc, xc, x, mask);
    MicroAPI::Mul(yc, dy, cos, mask);
    MicroAPI::Mul(sel, dx, sin, mask);
    MicroAPI::Sub(yc, yc, sel, mask);
    MicroAPI::Add(yc, yc, y, mask);
}

__aicore__ inline void MaskGtBoundReg(
    MicroAPI::RegTensor<float>& out, MicroAPI::RegTensor<float>& center, MicroAPI::RegTensor<float>& half,
    MicroAPI::RegTensor<float>& corner, const float marginSign, const float margin, MicroAPI::RegTensor<float>& ones,
    MicroAPI::RegTensor<float>& zeros, MicroAPI::RegTensor<float>& bound, MicroAPI::MaskReg& m, MicroAPI::MaskReg& mask)
{
    MicroAPI::Add(bound, center, half, mask);
    MicroAPI::Adds(bound, bound, marginSign * margin, mask);
    MicroAPI::Compare<float, CMPMODE::GT>(m, bound, corner, mask);
    MicroAPI::Select(out, ones, zeros, m);
}

__aicore__ inline void MaskGtCornerReg(
    MicroAPI::RegTensor<float>& out, MicroAPI::RegTensor<float>& center, MicroAPI::RegTensor<float>& half,
    MicroAPI::RegTensor<float>& corner, const float marginSign, const float margin, MicroAPI::RegTensor<float>& ones,
    MicroAPI::RegTensor<float>& zeros, MicroAPI::RegTensor<float>& bound, MicroAPI::MaskReg& m, MicroAPI::MaskReg& mask)
{
    MicroAPI::Sub(bound, center, half, mask);
    MicroAPI::Adds(bound, bound, marginSign * margin, mask);
    MicroAPI::Compare<float, CMPMODE::GT>(m, corner, bound, mask);
    MicroAPI::Select(out, ones, zeros, m);
}

__aicore__ inline void CrossVf(
    __ubuf__ float* res, __ubuf__ float* xP1, __ubuf__ float* yP1, __ubuf__ float* xP2, __ubuf__ float* yP2,
    const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vXP1;
        MicroAPI::RegTensor<float> vYP1;
        MicroAPI::RegTensor<float> vXP2;
        MicroAPI::RegTensor<float> vYP2;
        MicroAPI::RegTensor<float> vProd;
        MicroAPI::RegTensor<float> vRes;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t curCnt = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(curCnt);
            MicroAPI::LoadAlign(vXP1, xP1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYP1, yP1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXP2, xP2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYP2, yP2 + r * loop.oneRepElm);
            MicroAPI::Mul(vProd, vXP1, vYP2, mask);
            MicroAPI::Mul(vRes, vXP2, vYP1, mask);
            MicroAPI::Sub(vRes, vProd, vRes, mask);
            MicroAPI::StoreAlign(res + r * loop.oneRepElm, vRes, mask);
        }
    }
}

__aicore__ inline void ComputeIntersectionCornersVf(
    __ubuf__ float* xCorners, __ubuf__ float* yCorners, __ubuf__ float* s1, __ubuf__ float* s5, __ubuf__ float* xFrom2,
    __ubuf__ float* yFrom2, __ubuf__ float* xTo2, __ubuf__ float* yTo2, const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vS1;
        MicroAPI::RegTensor<float> vS5;
        MicroAPI::RegTensor<float> vXFrom2;
        MicroAPI::RegTensor<float> vYFrom2;
        MicroAPI::RegTensor<float> vXTo2;
        MicroAPI::RegTensor<float> vYTo2;
        MicroAPI::RegTensor<float> vDenom;
        MicroAPI::RegTensor<float> vTmp;
        MicroAPI::RegTensor<float> vXC;
        MicroAPI::RegTensor<float> vYC;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t curCnt = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(curCnt);
            MicroAPI::LoadAlign(vS1, s1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vS5, s5 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXFrom2, xFrom2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYFrom2, yFrom2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXTo2, xTo2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYTo2, yTo2 + r * loop.oneRepElm);
            MicroAPI::Sub(vDenom, vS5, vS1, mask);
            MicroAPI::Mul(vTmp, vS5, vXFrom2, mask);
            MicroAPI::Mul(vXC, vS1, vXTo2, mask);
            MicroAPI::Sub(vXC, vTmp, vXC, mask);
            MicroAPI::Div(vXC, vXC, vDenom, mask);
            MicroAPI::Mul(vTmp, vS5, vYFrom2, mask);
            MicroAPI::Mul(vYC, vS1, vYTo2, mask);
            MicroAPI::Sub(vYC, vTmp, vYC, mask);
            MicroAPI::Div(vYC, vYC, vDenom, mask);
            MicroAPI::StoreAlign(xCorners + r * loop.oneRepElm, vXC, mask);
            MicroAPI::StoreAlign(yCorners + r * loop.oneRepElm, vYC, mask);
        }
    }
}

__aicore__ inline void PointsInBoxVf(
    __ubuf__ float* mask1, __ubuf__ float* mask2, __ubuf__ float* mask3, __ubuf__ float* mask4, __ubuf__ float* xp,
    __ubuf__ float* yp, __ubuf__ float* x, __ubuf__ float* y, __ubuf__ float* w, __ubuf__ float* h, __ubuf__ float* sin,
    __ubuf__ float* cos, const float margin, const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vXp, vYp, vX, vY, vW, vH, vSin, vCos;
        MicroAPI::RegTensor<float> vT1, vT2, vXC, vYC, vSel, vBound;
        MicroAPI::RegTensor<float> vOnes, vZeros, vAcc;
        MicroAPI::RegTensor<float> vM1, vM2, vM3, vM4;
        MicroAPI::MaskReg m1, m2;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t count = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(count);
            MicroAPI::LoadAlign(vXp, xp + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYp, yp + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vX, x + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vY, y + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vW, w + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vH, h + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vSin, sin + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vCos, cos + r * loop.oneRepElm);

            MicroAPI::Muls(vW, vW, 0.5f, mask);
            MicroAPI::Muls(vH, vH, 0.5f, mask);

            MicroAPI::Sub(vT1, vXp, vX, mask);
            MicroAPI::Sub(vT2, vYp, vY, mask);
            RotatePointReg(vXC, vYC, vT1, vT2, vSin, vCos, vX, vY, vSel, mask);

            MicroAPI::Duplicate(vOnes, 1.0f, mask);
            MicroAPI::Duplicate(vZeros, 0.0f, mask);

            MaskGtBoundReg(vM1, vX, vW, vXC, 1.0f, margin, vOnes, vZeros, vBound, m1, mask);
            MaskGtCornerReg(vM2, vX, vW, vXC, -1.0f, margin, vOnes, vZeros, vBound, m2, mask);
            MaskGtBoundReg(vM3, vY, vH, vYC, 1.0f, margin, vOnes, vZeros, vBound, m1, mask);
            MaskGtCornerReg(vM4, vY, vH, vYC, -1.0f, margin, vOnes, vZeros, vBound, m2, mask);

            MicroAPI::Mul(vAcc, vM1, vM2, mask);
            MicroAPI::Mul(vAcc, vAcc, vM3, mask);
            MicroAPI::Mul(vAcc, vAcc, vM4, mask);
            MicroAPI::StoreAlign(mask1 + r * loop.oneRepElm, vAcc, mask);
            MicroAPI::StoreAlign(mask2 + r * loop.oneRepElm, vM2, mask);
            MicroAPI::StoreAlign(mask3 + r * loop.oneRepElm, vM3, mask);
            MicroAPI::StoreAlign(mask4 + r * loop.oneRepElm, vM4, mask);

            MicroAPI::StoreAlign(w + r * loop.oneRepElm, vW, mask);
            MicroAPI::StoreAlign(h + r * loop.oneRepElm, vH, mask);
        }
    }
}

__aicore__ inline void Box2CornersVf(
    __ubuf__ float* xCorners, __ubuf__ float* yCorners, __ubuf__ float* w, __ubuf__ float* h, __ubuf__ float* constX,
    __ubuf__ float* constY, __ubuf__ float* x, __ubuf__ float* y, __ubuf__ float* sin, __ubuf__ float* cos,
    const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vW, vH, vConstX, vConstY, vX, vY, vSin, vCos;
        MicroAPI::RegTensor<float> vXC, vYC, vT1, vT2, vXOut, vYOut;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t curCnt = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(curCnt);
            MicroAPI::LoadAlign(vW, w + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vH, h + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vConstX, constX + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vConstY, constY + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vX, x + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vY, y + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vSin, sin + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vCos, cos + r * loop.oneRepElm);

            MicroAPI::Mul(vXC, vW, vConstX, mask);
            MicroAPI::Mul(vYC, vH, vConstY, mask);

            MicroAPI::Mul(vT1, vXC, vCos, mask);
            MicroAPI::Mul(vT2, vYC, vSin, mask);
            MicroAPI::Sub(vT1, vT1, vT2, mask);
            MicroAPI::Add(vXOut, vT1, vX, mask);

            MicroAPI::Mul(vT1, vXC, vSin, mask);
            MicroAPI::Mul(vT2, vYC, vCos, mask);
            MicroAPI::Add(vT1, vT1, vT2, mask);
            MicroAPI::Add(vYOut, vT1, vY, mask);

            MicroAPI::StoreAlign(xCorners + r * loop.oneRepElm, vXOut, mask);
            MicroAPI::StoreAlign(yCorners + r * loop.oneRepElm, vYOut, mask);
        }
    }
}

__aicore__ inline void ComputeIntersectionMaskVf(
    __ubuf__ float* resMask, __ubuf__ float* xFrom1, __ubuf__ float* yFrom1, __ubuf__ float* xTo1, __ubuf__ float* yTo1,
    __ubuf__ float* xMax2, __ubuf__ float* xMin2, __ubuf__ float* yMax2, __ubuf__ float* yMin2, __ubuf__ float* s1,
    __ubuf__ float* s2, const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vXF, vYF, vXT, vYT;
        MicroAPI::RegTensor<float> vXMax2, vXMin2, vYMax2, vYMin2;
        MicroAPI::RegTensor<float> vMin, vMax, vLe, vMask1, vMaxY, vFinal;
        MicroAPI::RegTensor<float> vOnes, vZeros;
        MicroAPI::MaskReg mGT;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t count = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(count);
            MicroAPI::LoadAlign(vXF, xFrom1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYF, yFrom1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXT, xTo1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYT, yTo1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXMax2, xMax2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXMin2, xMin2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYMax2, yMax2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYMin2, yMin2 + r * loop.oneRepElm);

            MicroAPI::Duplicate(vOnes, 1.0f, mask);
            MicroAPI::Duplicate(vZeros, 0.0f, mask);

            OverlapMaskVf(vMask1, vMin, vMax, vLe, vXF, vXT, vXMax2, vXMin2, vOnes, vZeros, mGT, mask);

            OverlapMaskVf(vLe, vMin, vMaxY, vFinal, vYF, vYT, vYMax2, vYMin2, vOnes, vZeros, mGT, mask);

            MicroAPI::Mul(vMask1, vMask1, vLe, mask);
            MicroAPI::StoreAlign(resMask + r * loop.oneRepElm, vMask1, mask);
        }
    }
}

__aicore__ inline void ComputeCrossProductsVf(
    __ubuf__ float* s1, __ubuf__ float* s2, __ubuf__ float* s3, __ubuf__ float* s4, __ubuf__ float* s5,
    __ubuf__ float* xFrom1, __ubuf__ float* yFrom1, __ubuf__ float* xTo1, __ubuf__ float* yTo1, __ubuf__ float* xFrom2,
    __ubuf__ float* yFrom2, __ubuf__ float* xTo2, __ubuf__ float* yTo2, const uint32_t calCount)
{
    const VfLoop loop(calCount);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vXF1, vYF1, vXT1, vYT1;
        MicroAPI::RegTensor<float> vXF2, vYF2, vXT2, vYT2;
        MicroAPI::RegTensor<float> vA, vB, vC, vD, vE, vF, vOut, vTmp;
        for (uint16_t r = 0; r < loop.repeatTimes; r++) {
            uint32_t count = loop.Count(r, calCount);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(count);
            MicroAPI::LoadAlign(vXF1, xFrom1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYF1, yFrom1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXT1, xTo1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYT1, yTo1 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXF2, xFrom2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYF2, yFrom2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vXT2, xTo2 + r * loop.oneRepElm);
            MicroAPI::LoadAlign(vYT2, yTo2 + r * loop.oneRepElm);

            MicroAPI::Sub(vA, vXT1, vXF1, mask);
            MicroAPI::Sub(vB, vYT1, vYF1, mask);
            MicroAPI::Sub(vC, vXF2, vXF1, mask);
            MicroAPI::Sub(vD, vYF2, vYF1, mask);

            CrossReg(vOut, vC, vD, vA, vB, vTmp, mask);
            MicroAPI::StoreAlign(s1 + r * loop.oneRepElm, vOut, mask);

            MicroAPI::Sub(vC, vXT2, vXF1, mask);
            MicroAPI::Sub(vD, vYT2, vYF1, mask);

            CrossReg(vOut, vA, vB, vC, vD, vTmp, mask);
            MicroAPI::StoreAlign(s2 + r * loop.oneRepElm, vOut, mask);
            CrossReg(vOut, vC, vD, vA, vB, vTmp, mask);
            MicroAPI::StoreAlign(s5 + r * loop.oneRepElm, vOut, mask);

            MicroAPI::Sub(vE, vXT2, vXF2, mask);
            MicroAPI::Sub(vF, vYT2, vYF2, mask);
            MicroAPI::Sub(vC, vXF1, vXF2, mask);
            MicroAPI::Sub(vD, vYF1, vYF2, mask);

            CrossReg(vOut, vC, vD, vE, vF, vTmp, mask);
            MicroAPI::StoreAlign(s3 + r * loop.oneRepElm, vOut, mask);

            MicroAPI::Sub(vA, vXT1, vXF2, mask);
            MicroAPI::Sub(vB, vYT1, vYF2, mask);

            CrossReg(vOut, vE, vF, vA, vB, vTmp, mask);
            MicroAPI::StoreAlign(s4 + r * loop.oneRepElm, vOut, mask);
        }
    }
}
} // namespace boxes_overlap_bev_v1_arch35

class KernelBoxesOverlapBevV1 : public KernelBoxesOverlapBevV1Base<KernelBoxesOverlapBevV1> {
public:
    __aicore__ inline KernelBoxesOverlapBevV1() {}

    __aicore__ inline void Box2Corners(uint32_t taskCount, const BoxData& box)
    {
        Sin(box.sin, box.r, taskCount * POINTS_DIM);
        Cos(box.cos, box.r, taskCount * POINTS_DIM);

        boxes_overlap_bev_v1_arch35::Box2CornersVf(
            reinterpret_cast<__ubuf__ float*>(box.xCorners.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.yCorners.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.w.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.h.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xConstCornersLocal_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yConstCornersLocal_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.x.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.y.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.sin.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(box.cos.GetPhyAddr()), taskCount * POINTS_DIM);
    }

    __aicore__ inline void PointsInBox(uint32_t taskCount, const PointsInBoxData& data)
    {
        boxes_overlap_bev_v1_arch35::PointsInBoxVf(
            reinterpret_cast<__ubuf__ float*>(data.mask[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.mask[CORNERS_MASK_OFFSET * tileTaskCountAligned].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.mask[INTERSECTION_MASK_OFFSET * tileTaskCountAligned].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.mask[MUL_FACTOR_12 * tileTaskCountAligned].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.xPointsRotated.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.yPointsRotated.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.x.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.y.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.w.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.h.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.sin.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(data.cos.GetPhyAddr()), margin_, taskCount * POINTS_DIM);
    }

    __aicore__ inline void Cross(LocalTensor<float>& res, const PointPair& p, const uint32_t calCount)
    {
        boxes_overlap_bev_v1_arch35::CrossVf(
            reinterpret_cast<__ubuf__ float*>(res.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(p.x1.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(p.y1.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(p.x2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(p.y2.GetPhyAddr()), calCount);
    }

    __aicore__ inline void ComputeIntersectionMask(LocalTensor<float>& mask, const uint32_t calCount)
    {
        boxes_overlap_bev_v1_arch35::ComputeIntersectionMaskVf(
            reinterpret_cast<__ubuf__ float*>(mask.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xFrom1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yFrom1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xTo1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yTo1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xMax2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xMin2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yMax2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yMin2.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(s1.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(s2.GetPhyAddr()), calCount);

        Mul(innerTmpLocal1, s1, s2, calCount * CORNERS_BUFFER_MULTI);
        Sign(innerTmpLocal3, innerTmpLocal1, calCount * CORNERS_BUFFER_MULTI);
        Maxs(innerTmpLocal3, innerTmpLocal3, 0.0f, calCount * CORNERS_BUFFER_MULTI);
        Mul(innerTmpLocal1, innerTmpLocal3, innerTmpLocal4, calCount);

        Mul(mask, mask, innerTmpLocal1, calCount);
    }

    __aicore__ inline void ComputeIntersectionCorners(
        LocalTensor<float>& xCorners, LocalTensor<float>& yCorners, const PointPair& b, const uint32_t calCount)
    {
        boxes_overlap_bev_v1_arch35::ComputeIntersectionCornersVf(
            reinterpret_cast<__ubuf__ float*>(xCorners.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yCorners.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(s1.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(s5.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(b.x1.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(b.y1.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(b.x2.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(b.y2.GetPhyAddr()),
            calCount);
    }

    __aicore__ inline void ComputeCrossProducts(
        const LocalTensor<float>& xFrom2, const LocalTensor<float>& yFrom2, const LocalTensor<float>& xTo2,
        const LocalTensor<float>& yTo2)
    {
        boxes_overlap_bev_v1_arch35::ComputeCrossProductsVf(
            reinterpret_cast<__ubuf__ float*>(s1.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(s2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(s3.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(s4.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(s5.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xFrom1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yFrom1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xTo1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yTo1ForRepeat.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xFrom2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(yFrom2.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(xTo2.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(yTo2.GetPhyAddr()),
            POINTS_DIM * tileTaskCountAligned);
    }
};
#else
class KernelBoxesOverlapBevV1 : public KernelBoxesOverlapBevV1Base<KernelBoxesOverlapBevV1> {
public:
    __aicore__ inline KernelBoxesOverlapBevV1() {}

    __aicore__ inline void Box2Corners(uint32_t taskCount, const BoxData& box)
    {
        Mul(box.xCorners, box.w, xConstCornersLocal_, taskCount * POINTS_DIM);
        Mul(box.yCorners, box.h, yConstCornersLocal_, taskCount * POINTS_DIM);

        Sin(box.sin, box.r, taskCount * POINTS_DIM);
        Cos(box.cos, box.r, taskCount * POINTS_DIM);

        Mul(tmpLocal1_, box.xCorners, box.cos, taskCount * POINTS_DIM);
        Mul(tmpLocal2_, box.yCorners, box.sin, taskCount * POINTS_DIM);
        Sub(tmpLocal1_, tmpLocal1_, tmpLocal2_, taskCount * POINTS_DIM);
        Add(box.r, tmpLocal1_, box.x, taskCount * POINTS_DIM);

        Mul(tmpLocal1_, box.xCorners, box.sin, taskCount * POINTS_DIM);
        Mul(tmpLocal2_, box.yCorners, box.cos, taskCount * POINTS_DIM);
        Add(tmpLocal1_, tmpLocal1_, tmpLocal2_, taskCount * POINTS_DIM);
        Add(box.yCorners, tmpLocal1_, box.y, taskCount * POINTS_DIM);

        Adds(box.xCorners, box.r, 0.f, taskCount * POINTS_DIM);
    }

    __aicore__ inline void PointsInBox(uint32_t taskCount, const PointsInBoxData& data)
    {
        Sub(tmpLocal1_, data.xPointsRotated, data.x, taskCount * POINTS_DIM);
        Sub(tmpLocal2_, data.yPointsRotated, data.y, taskCount * POINTS_DIM);

        Mul(tmpLocal3_, tmpLocal1_, data.cos, taskCount * POINTS_DIM);
        Mul(tmpLocal4_, tmpLocal2_, data.sin, taskCount * POINTS_DIM);

        Add(tmpLocal3_, tmpLocal3_, tmpLocal4_, taskCount * POINTS_DIM);
        Add(tmpLocal3_, tmpLocal3_, data.x, taskCount * POINTS_DIM);

        Mul(tmpLocal1_, tmpLocal1_, data.sin, taskCount * POINTS_DIM);
        Mul(tmpLocal2_, tmpLocal2_, data.cos, taskCount * POINTS_DIM);

        Sub(tmpLocal1_, tmpLocal2_, tmpLocal1_, taskCount * POINTS_DIM);
        Add(tmpLocal1_, tmpLocal1_, data.y, taskCount * POINTS_DIM);

        Muls(data.w, data.w, CORNER_VAL_POS_HALF, taskCount * POINTS_DIM);
        Muls(data.h, data.h, CORNER_VAL_POS_HALF, taskCount * POINTS_DIM);

        LocalTensor<float> mask1Local = data.mask[0 * tileTaskCountAligned];
        LocalTensor<float> mask2Local = data.mask[CORNERS_MASK_OFFSET * tileTaskCountAligned];
        LocalTensor<float> mask3Local = data.mask[INTERSECTION_MASK_OFFSET * tileTaskCountAligned];
        LocalTensor<float> mask4Local = data.mask[MUL_FACTOR_12 * tileTaskCountAligned];

        Add(tmpLocal2_, data.x, data.w, taskCount * POINTS_DIM);
        Adds(tmpLocal2_, tmpLocal2_, margin_, taskCount * POINTS_DIM);
        CompareLess(mask1Local, tmpLocal3_, tmpLocal2_, tmpLocal4_, taskCount * POINTS_DIM);

        Sub(tmpLocal2_, data.x, data.w, taskCount * POINTS_DIM);
        Adds(tmpLocal2_, tmpLocal2_, -margin_, taskCount * POINTS_DIM);
        CompareLess(mask2Local, tmpLocal2_, tmpLocal3_, tmpLocal4_, taskCount * POINTS_DIM);

        Add(tmpLocal2_, data.y, data.h, taskCount * POINTS_DIM);
        Adds(tmpLocal2_, tmpLocal2_, margin_, taskCount * POINTS_DIM);
        CompareLess(mask3Local, tmpLocal1_, tmpLocal2_, tmpLocal4_, taskCount * POINTS_DIM);

        Sub(tmpLocal2_, data.y, data.h, taskCount * POINTS_DIM);
        Adds(tmpLocal2_, tmpLocal2_, -margin_, taskCount * POINTS_DIM);
        CompareLess(mask4Local, tmpLocal2_, tmpLocal1_, tmpLocal4_, taskCount * POINTS_DIM);

        Mul(mask1Local, mask1Local, mask2Local, taskCount * POINTS_DIM);
        Mul(mask1Local, mask1Local, mask3Local, taskCount * POINTS_DIM);
        Mul(mask1Local, mask1Local, mask4Local, taskCount * POINTS_DIM);
    }

    __aicore__ inline void Cross(LocalTensor<float>& res, const PointPair& p, const uint32_t calCount)
    {
        Mul(innerTmpLocal1, p.x1, p.y2, calCount);
        Mul(innerTmpLocal2, p.x2, p.y1, calCount);

        Sub(res, innerTmpLocal1, innerTmpLocal2, calCount);
    }

    __aicore__ inline void ComputeIntersectionMask(LocalTensor<float>& mask, const uint32_t calCount)
    {
        Min(innerTmpLocal1, xFrom1ForRepeat, xTo1ForRepeat, calCount);
        CompareLessEqual(innerTmpLocal1, innerTmpLocal1, xMax2, innerTmpLocal5, calCount);

        Max(innerTmpLocal4, xFrom1ForRepeat, xTo1ForRepeat, calCount);
        CompareLessEqual(innerTmpLocal2, xMin2, innerTmpLocal4, innerTmpLocal5, calCount);

        Mul(innerTmpLocal1, innerTmpLocal1, innerTmpLocal2, calCount);

        Min(innerTmpLocal2, yFrom1ForRepeat, yTo1ForRepeat, calCount);
        CompareLessEqual(innerTmpLocal2, innerTmpLocal2, yMax2, innerTmpLocal5, calCount);

        Max(innerTmpLocal4, yFrom1ForRepeat, yTo1ForRepeat, calCount);
        CompareLessEqual(innerTmpLocal3, yMin2, innerTmpLocal4, innerTmpLocal5, calCount);

        Mul(innerTmpLocal2, innerTmpLocal2, innerTmpLocal3, calCount);

        Mul(mask, innerTmpLocal1, innerTmpLocal2, calCount);

        Mul(innerTmpLocal1, s1, s2, calCount * CORNERS_BUFFER_MULTI);
        Sign(innerTmpLocal3, innerTmpLocal1, calCount * CORNERS_BUFFER_MULTI);
        Maxs(innerTmpLocal3, innerTmpLocal3, 0.0f, calCount * CORNERS_BUFFER_MULTI);
        Mul(innerTmpLocal1, innerTmpLocal3, innerTmpLocal4, calCount);

        Mul(mask, mask, innerTmpLocal1, calCount);
    }

    __aicore__ inline void ComputeIntersectionCorners(
        LocalTensor<float>& xCorners, LocalTensor<float>& yCorners, const PointPair& b, const uint32_t calCount)
    {
        Sub(innerTmpLocal1, s5, s1, calCount);

        Mul(innerTmpLocal2, s5, b.x1, calCount);
        Mul(innerTmpLocal3, s1, b.x2, calCount);
        Sub(innerTmpLocal2, innerTmpLocal2, innerTmpLocal3, calCount);
        Div(xCorners, innerTmpLocal2, innerTmpLocal1, calCount);

        Mul(innerTmpLocal2, s5, b.y1, calCount);
        Mul(innerTmpLocal3, s1, b.y2, calCount);
        Sub(innerTmpLocal2, innerTmpLocal2, innerTmpLocal3, calCount);
        Div(yCorners, innerTmpLocal2, innerTmpLocal1, calCount);
    }

    __aicore__ inline void ComputeCrossProducts(
        const LocalTensor<float>& xFrom2, const LocalTensor<float>& yFrom2, const LocalTensor<float>& xTo2,
        const LocalTensor<float>& yTo2)
    {
        Sub(innerTmpLocal3, xTo1ForRepeat, xFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal4, yTo1ForRepeat, yFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);

        Sub(innerTmpLocal5, xFrom2, xFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal6, yFrom2, yFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);

        Sub(innerTmpLocal7, xTo2, xFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal8, yTo2, yFrom1ForRepeat, POINTS_DIM * tileTaskCountAligned);

        Cross(
            s1, PointPair{innerTmpLocal5, innerTmpLocal6, innerTmpLocal3, innerTmpLocal4},
            POINTS_DIM * tileTaskCountAligned);

        Cross(
            s2, PointPair{innerTmpLocal3, innerTmpLocal4, innerTmpLocal7, innerTmpLocal8},
            POINTS_DIM * tileTaskCountAligned);

        Cross(
            s5, PointPair{innerTmpLocal7, innerTmpLocal8, innerTmpLocal3, innerTmpLocal4},
            POINTS_DIM * tileTaskCountAligned);

        Sub(innerTmpLocal3, xFrom1ForRepeat, xFrom2, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal4, yFrom1ForRepeat, yFrom2, POINTS_DIM * tileTaskCountAligned);

        Sub(innerTmpLocal7, xTo1ForRepeat, xFrom2, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal8, yTo1ForRepeat, yFrom2, POINTS_DIM * tileTaskCountAligned);

        Cross(
            s3, PointPair{innerTmpLocal3, innerTmpLocal4, innerTmpLocal9, innerTmpLocal10},
            POINTS_DIM * tileTaskCountAligned);

        Cross(
            s4, PointPair{innerTmpLocal9, innerTmpLocal10, innerTmpLocal7, innerTmpLocal8},
            POINTS_DIM * tileTaskCountAligned);
    }
};
#endif

#endif // BOXES_OVERLAP_BEV_V1_H
