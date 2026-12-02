/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
using namespace AscendC;

constexpr int32_t BYTE_ALIGN_SIZE = 32;
constexpr uint32_t MODEFLAG_IOU = 0;
constexpr uint32_t MODEFLAG_IOF = 1;
constexpr uint32_t MODEFLAG_GIOU = 2;

template <typename T, int N> class KernelBboxOverlapsGrad {
  public:
    __aicore__ inline KernelBboxOverlapsGrad() {}

    __aicore__ inline void Init(GM_ADDR boxes_a, GM_ADDR boxes_b, GM_ADDR grad_out, GM_ADDR grad_a, GM_ADDR grad_b,
        const BboxOverlapsGradTilingData *tilingData, TPipe *tmpPipe) {
        pipe_ = tmpPipe;
        blkIdx_ = GetBlockIdx();
        auto ubSize = tilingData->availableUBSize;
        modeFlag_ = tilingData->modeFlag;
        margin_ = tilingData->margin;
        nSize_ = tilingData->nSize;

        constexpr int32_t FLOATS_PER_ELEM = 40;
        auto totalBufferSize = FLOATS_PER_ELEM * sizeof(T);
        if (modeFlag_ == MODEFLAG_GIOU) {
            totalBufferSize += 8 * sizeof(T);
        }
        auto nAlignedMax = ubSize / totalBufferSize;
        nAligned_ = (nAlignedMax / BYTE_ALIGN_SIZE) * BYTE_ALIGN_SIZE;
        if (nAligned_ == 0) {
            nAligned_ = BYTE_ALIGN_SIZE;
        }

        if (blkIdx_ < tilingData->bigCoreCount) {
            coreTaskCount_ = tilingData->blockCount + 1;
            globalTaskOffset_ = static_cast<int64_t>(blkIdx_) * coreTaskCount_;
        } else {
            coreTaskCount_ = tilingData->blockCount;
            globalTaskOffset_ = static_cast<int64_t>(blkIdx_) * coreTaskCount_ + tilingData->bigCoreCount;
        }
        if (globalTaskOffset_ >= nSize_) {
            return;
        }

        for (int i = 0; i < N; ++i) {
            boxesAGM_[i].SetGlobalBuffer((__gm__ T *)boxes_a + i * nSize_ + globalTaskOffset_);
            boxesBGM_[i].SetGlobalBuffer((__gm__ T *)boxes_b + i * nSize_ + globalTaskOffset_);
            gradAGM_[i].SetGlobalBuffer((__gm__ T *)grad_a + i * nSize_ + globalTaskOffset_);
            gradBGM_[i].SetGlobalBuffer((__gm__ T *)grad_b + i * nSize_ + globalTaskOffset_);
        }
        gradOutGM_.SetGlobalBuffer((__gm__ T *)grad_out + globalTaskOffset_);

        pipe_->InitBuffer(boxesAQueue_, 2, 4 * nAligned_ * sizeof(T));
        pipe_->InitBuffer(boxesBQueue_, 2, 4 * nAligned_ * sizeof(T));
        pipe_->InitBuffer(gradOutQueue_, 2, nAligned_ * sizeof(T));
        pipe_->InitBuffer(gradAQueue_, 2, 4 * nAligned_ * sizeof(T));
        pipe_->InitBuffer(gradBQueue_, 2, 4 * nAligned_ * sizeof(T));

        pipe_->InitBuffer(area1Buf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(area2Buf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(wBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(hBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(overlapBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(unionBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(recUnionBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(dIouDUnionBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(dIouDAreaFactorBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(tmpBuf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(tmp2Buf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(tmp3Buf_, nAligned_ * sizeof(T));
        pipe_->InitBuffer(maskBuf_, (nAligned_ + 7) / 8);
        pipe_->InitBuffer(mask2Buf_, (nAligned_ + 7) / 8);
        if (modeFlag_ == MODEFLAG_GIOU) {
            pipe_->InitBuffer(encWBuf_, nAligned_ * sizeof(T));
            pipe_->InitBuffer(encHBuf_, nAligned_ * sizeof(T));
            pipe_->InitBuffer(encAreaBuf_, nAligned_ * sizeof(T));
            pipe_->InitBuffer(dGiouDEncBuf_, nAligned_ * sizeof(T));
            pipe_->InitBuffer(encTmpBuf_, nAligned_ * sizeof(T));
        }
    }

    __aicore__ inline void Process() {
        if (globalTaskOffset_ >= nSize_) {
            return;
        }
        auto taskCount = coreTaskCount_;
        int64_t offset = 0;
        int32_t length = 0;
        while (taskCount > 0) {
            if (taskCount > nAligned_) {
                length = nAligned_;
            } else {
                length = taskCount;
            }
            CopyIn(offset, length);
            Compute(length);
            CopyOut(offset, length);
            offset += length;
            taskCount -= length;
        }
    }

  private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t length) {
        LocalTensor<T> boxesALocal = boxesAQueue_.AllocTensor<T>();
        LocalTensor<T> boxesBLocal = boxesBQueue_.AllocTensor<T>();
        LocalTensor<T> gradOutLocal = gradOutQueue_.AllocTensor<T>();
        for (int i = 0; i < N; ++i) {
            DataCopyPad(boxesALocal[i * nAligned_], boxesAGM_[i][offset],
                {1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
            DataCopyPad(boxesBLocal[i * nAligned_], boxesBGM_[i][offset],
                {1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
        }
        DataCopyPad(gradOutLocal, gradOutGM_[offset],
            {1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
        boxesAQueue_.EnQue(boxesALocal);
        boxesBQueue_.EnQue(boxesBLocal);
        gradOutQueue_.EnQue(gradOutLocal);
    }

    __aicore__ inline void Compute(int32_t length) {
        LocalTensor<T> boxesALocal = boxesAQueue_.DeQue<T>();
        LocalTensor<T> boxesBLocal = boxesBQueue_.DeQue<T>();
        LocalTensor<T> gradOutLocal = gradOutQueue_.DeQue<T>();
        LocalTensor<T> gradALocal = gradAQueue_.AllocTensor<T>();
        LocalTensor<T> gradBLocal = gradBQueue_.AllocTensor<T>();

        LocalTensor<T> x1a = boxesALocal;
        LocalTensor<T> y1a = boxesALocal[nAligned_];
        LocalTensor<T> x2a = boxesALocal[2 * nAligned_];
        LocalTensor<T> y2a = boxesALocal[3 * nAligned_];
        LocalTensor<T> x1b = boxesBLocal;
        LocalTensor<T> y1b = boxesBLocal[nAligned_];
        LocalTensor<T> x2b = boxesBLocal[2 * nAligned_];
        LocalTensor<T> y2b = boxesBLocal[3 * nAligned_];

        for (int i = 0; i < 4; ++i) {
            Duplicate(gradALocal[i * nAligned_], static_cast<T>(0), length);
            Duplicate(gradBLocal[i * nAligned_], static_cast<T>(0), length);
        }

        LocalTensor<T> area1 = area1Buf_.Get<T>();
        LocalTensor<T> area2 = area2Buf_.Get<T>();
        LocalTensor<T> w = wBuf_.Get<T>();
        LocalTensor<T> h = hBuf_.Get<T>();
        LocalTensor<T> overlap = overlapBuf_.Get<T>();
        LocalTensor<T> unionV = unionBuf_.Get<T>();
        LocalTensor<T> recUnion = recUnionBuf_.Get<T>();
        LocalTensor<T> dIouDUnion = dIouDUnionBuf_.Get<T>();
        LocalTensor<T> dIouDAreaFactor = dIouDAreaFactorBuf_.Get<T>();
        LocalTensor<T> tmp = tmpBuf_.Get<T>();
        LocalTensor<T> tmp2 = tmp2Buf_.Get<T>();
        LocalTensor<T> tmp3 = tmp3Buf_.Get<T>();
        LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> mask2 = mask2Buf_.Get<uint8_t>();

        AscendC::Sub(tmp, x2a, x1a, length);
        AscendC::Sub(area1, y2a, y1a, length);
        AscendC::Mul(area1, area1, tmp, length);

        AscendC::Sub(tmp, x2b, x1b, length);
        AscendC::Sub(area2, y2b, y1b, length);
        AscendC::Mul(area2, area2, tmp, length);

        AscendC::Max(tmp, x1a, x1b, length);
        AscendC::Min(w, x2a, x2b, length);
        AscendC::Sub(w, w, tmp, length);
        AscendC::ClampMin(w, w, static_cast<float>(0.0), length);

        AscendC::Max(tmp, y1a, y1b, length);
        AscendC::Min(h, y2a, y2b, length);
        AscendC::Sub(h, h, tmp, length);
        AscendC::ClampMin(h, h, static_cast<float>(0.0), length);

        AscendC::Mul(overlap, w, h, length);

        if (modeFlag_ == MODEFLAG_IOF) {
            AscendC::Adds(unionV, area1, static_cast<float>(0.0), length);
        } else {
            AscendC::Add(unionV, area1, area2, length);
            AscendC::Sub(unionV, unionV, overlap, length);
        }
        AscendC::ClampMin(unionV, unionV, margin_, length);

        AscendC::Reciprocal(recUnion, unionV, length);

        AscendC::Mul(dIouDUnion, recUnion, recUnion, length);
        AscendC::Mul(dIouDUnion, dIouDUnion, overlap, length);
        AscendC::Muls(dIouDUnion, dIouDUnion, static_cast<float>(-1.0), length);

        LocalTensor<T> encW, encH, encArea, dGiouDEnc, encTmp;
        if (modeFlag_ == MODEFLAG_GIOU) {
            encW = encWBuf_.Get<T>();
            encH = encHBuf_.Get<T>();
            encArea = encAreaBuf_.Get<T>();
            dGiouDEnc = dGiouDEncBuf_.Get<T>();
            encTmp = encTmpBuf_.Get<T>();

            AscendC::Min(encTmp, x1a, x1b, length);
            AscendC::Max(encW, x2a, x2b, length);
            AscendC::Sub(encW, encW, encTmp, length);
            AscendC::ClampMin(encW, encW, static_cast<float>(0.0), length);

            AscendC::Min(encTmp, y1a, y1b, length);
            AscendC::Max(encH, y2a, y2b, length);
            AscendC::Sub(encH, encH, encTmp, length);
            AscendC::ClampMin(encH, encH, static_cast<float>(0.0), length);

            AscendC::Mul(encArea, encW, encH, length);
            AscendC::ClampMin(encArea, encArea, margin_, length);

            AscendC::Mul(dGiouDEnc, encArea, encArea, length);
            AscendC::Div(dGiouDEnc, unionV, dGiouDEnc, length);
            AscendC::Muls(dGiouDEnc, dGiouDEnc, static_cast<float>(-1.0), length);

            AscendC::Reciprocal(encTmp, encArea, length);
            AscendC::Add(dIouDUnion, dIouDUnion, encTmp, length);
        }

        if (modeFlag_ == MODEFLAG_IOF) {
            AscendC::Mul(dIouDAreaFactor, unionV, unionV, length);
            AscendC::Div(dIouDAreaFactor, overlap, dIouDAreaFactor, length);
            AscendC::Muls(dIouDAreaFactor, dIouDAreaFactor, static_cast<float>(-1.0), length);
        } else {
            AscendC::Adds(dIouDAreaFactor, dIouDUnion, static_cast<float>(0.0), length);
        }

        // d(iou)/d(coord) = overlapCoef * d(overlap)/d(coord) + dIouDAreaFactor * d(area)/d(coord),
        // where dIouDAreaFactor = d(iou)/d(union) = -overlap/union^2.
        // For iof, union = area1, so d(union)/d(coord) = d(area1)/d(coord) with no -d(overlap) term,
        //   hence overlapCoef = recUnion.
        // For iou/giou, union = area1 + area2 - overlap, so d(union)/d(coord) = d(area)/d(coord) -
        //   d(overlap)/d(coord). The area term only contributes dIouDAreaFactor * d(area)/d(coord),
        //   so the missing -dIouDAreaFactor * d(overlap)/d(coord) must be folded into the overlap
        //   coefficient: overlapCoef = recUnion - dIouDAreaFactor. Without this, iou/giou gradients
        //   are wrong (iof is unaffected because its union has no overlap term).
        // dIouDUnion is no longer referenced below; reuse its buffer to hold overlapCoef.
        LocalTensor<T> overlapCoef = dIouDUnion;
        if (modeFlag_ == MODEFLAG_IOF) {
            AscendC::Adds(overlapCoef, recUnion, static_cast<float>(0.0), length);
        } else {
            AscendC::Sub(overlapCoef, recUnion, dIouDAreaFactor, length);
        }

        // Tie rule: when a coordinate of boxes_a equals boxes_b exactly (e.g. identical boxes),
        // torch.max/min autograd in the reference splits the gradient of that tie evenly, so both
        // boxes get half of the overlap/enclose term. Each side first takes the full term on a
        // non-strict comparison (win-or-tie), then 0.5 is moved back to the other side on a tie.

        CompareScalar(mask2, w, static_cast<float>(0.0), AscendC::CMPMODE::GT, length);

        Compare(mask, x1a, x1b, AscendC::CMPMODE::GE, length);
        Duplicate(tmp, static_cast<T>(-1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, x1a, x1b, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, h, length);
        AscendC::Sub(tmp2, y1a, y2a, length);
        LocalTensor<T> dIouDx1a = gradALocal;
        AscendC::Mul(dIouDx1a, overlapCoef, tmp, length);
        AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        AscendC::Add(dIouDx1a, dIouDx1a, tmp2, length);
        AscendC::Mul(dIouDx1a, dIouDx1a, gradOutLocal, length);

        Compare(mask, x1b, x1a, AscendC::CMPMODE::GE, length);
        Duplicate(tmp, static_cast<T>(-1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, x1b, x1a, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, h, length);
        AscendC::Sub(tmp2, y1b, y2b, length);
        LocalTensor<T> dIouDx1b = gradBLocal;
        AscendC::Mul(dIouDx1b, overlapCoef, tmp, length);
        if (modeFlag_ == MODEFLAG_IOF) {
            Duplicate(tmp3, static_cast<T>(0), length);
            AscendC::Mul(tmp2, tmp3, tmp2, length);
        } else {
            AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        }
        AscendC::Add(dIouDx1b, dIouDx1b, tmp2, length);
        AscendC::Mul(dIouDx1b, dIouDx1b, gradOutLocal, length);

        Compare(mask, x2a, x2b, AscendC::CMPMODE::LE, length);
        Duplicate(tmp, static_cast<T>(1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, x2a, x2b, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(-0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, h, length);
        AscendC::Sub(tmp2, y2a, y1a, length);
        LocalTensor<T> dIouDx2a = gradALocal[2 * nAligned_];
        AscendC::Mul(dIouDx2a, overlapCoef, tmp, length);
        AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        AscendC::Add(dIouDx2a, dIouDx2a, tmp2, length);
        AscendC::Mul(dIouDx2a, dIouDx2a, gradOutLocal, length);

        Compare(mask, x2b, x2a, AscendC::CMPMODE::LE, length);
        Duplicate(tmp, static_cast<T>(1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, x2b, x2a, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(-0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, h, length);
        AscendC::Sub(tmp2, y2b, y1b, length);
        LocalTensor<T> dIouDx2b = gradBLocal[2 * nAligned_];
        AscendC::Mul(dIouDx2b, overlapCoef, tmp, length);
        if (modeFlag_ == MODEFLAG_IOF) {
            Duplicate(tmp3, static_cast<T>(0), length);
            AscendC::Mul(tmp2, tmp3, tmp2, length);
        } else {
            AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        }
        AscendC::Add(dIouDx2b, dIouDx2b, tmp2, length);
        AscendC::Mul(dIouDx2b, dIouDx2b, gradOutLocal, length);

        CompareScalar(mask2, h, static_cast<float>(0.0), AscendC::CMPMODE::GT, length);

        Compare(mask, y1a, y1b, AscendC::CMPMODE::GE, length);
        Duplicate(tmp, static_cast<T>(-1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, y1a, y1b, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, w, length);
        AscendC::Sub(tmp2, x1a, x2a, length);
        LocalTensor<T> dIouDy1a = gradALocal[nAligned_];
        AscendC::Mul(dIouDy1a, overlapCoef, tmp, length);
        AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        AscendC::Add(dIouDy1a, dIouDy1a, tmp2, length);
        AscendC::Mul(dIouDy1a, dIouDy1a, gradOutLocal, length);

        Compare(mask, y1b, y1a, AscendC::CMPMODE::GE, length);
        Duplicate(tmp, static_cast<T>(-1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, y1b, y1a, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, w, length);
        AscendC::Sub(tmp2, x1b, x2b, length);
        LocalTensor<T> dIouDy1b = gradBLocal[nAligned_];
        AscendC::Mul(dIouDy1b, overlapCoef, tmp, length);
        if (modeFlag_ == MODEFLAG_IOF) {
            Duplicate(tmp3, static_cast<T>(0), length);
            AscendC::Mul(tmp2, tmp3, tmp2, length);
        } else {
            AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        }
        AscendC::Add(dIouDy1b, dIouDy1b, tmp2, length);
        AscendC::Mul(dIouDy1b, dIouDy1b, gradOutLocal, length);

        Compare(mask, y2a, y2b, AscendC::CMPMODE::LE, length);
        Duplicate(tmp, static_cast<T>(1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, y2a, y2b, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(-0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, w, length);
        AscendC::Sub(tmp2, x2a, x1a, length);
        LocalTensor<T> dIouDy2a = gradALocal[3 * nAligned_];
        AscendC::Mul(dIouDy2a, overlapCoef, tmp, length);
        AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        AscendC::Add(dIouDy2a, dIouDy2a, tmp2, length);
        AscendC::Mul(dIouDy2a, dIouDy2a, gradOutLocal, length);

        Compare(mask, y2b, y2a, AscendC::CMPMODE::LE, length);
        Duplicate(tmp, static_cast<T>(1.0), length);
        And(mask, mask, mask2, length);
        Select(tmp, mask, tmp, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        Compare(mask, y2b, y2a, AscendC::CMPMODE::EQ, length);
        And(mask, mask, mask2, length);
        Duplicate(tmp2, static_cast<T>(-0.5), length);
        Select(tmp2, mask, tmp2, static_cast<float>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
        AscendC::Add(tmp, tmp, tmp2, length);
        AscendC::Mul(tmp, tmp, w, length);
        AscendC::Sub(tmp2, x2b, x1b, length);
        LocalTensor<T> dIouDy2b = gradBLocal[3 * nAligned_];
        AscendC::Mul(dIouDy2b, overlapCoef, tmp, length);
        if (modeFlag_ == MODEFLAG_IOF) {
            Duplicate(tmp3, static_cast<T>(0), length);
            AscendC::Mul(tmp2, tmp3, tmp2, length);
        } else {
            AscendC::Mul(tmp2, dIouDAreaFactor, tmp2, length);
        }
        AscendC::Add(dIouDy2b, dIouDy2b, tmp2, length);
        AscendC::Mul(dIouDy2b, dIouDy2b, gradOutLocal, length);

        if (modeFlag_ == MODEFLAG_GIOU) {
            AscendC::Mul(tmp, dGiouDEnc, gradOutLocal, length);

            CompareScalar(mask2, encW, static_cast<float>(0.0), AscendC::CMPMODE::GT, length);

            Compare(mask, x1a, x1b, AscendC::CMPMODE::LE, length);
            Duplicate(tmp2, static_cast<T>(-1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, x1a, x1b, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encH, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradALocal, gradALocal, tmp2, length);

            Compare(mask, x1b, x1a, AscendC::CMPMODE::LE, length);
            Duplicate(tmp2, static_cast<T>(-1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, x1b, x1a, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encH, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradBLocal, gradBLocal, tmp2, length);

            Compare(mask, x2a, x2b, AscendC::CMPMODE::GE, length);
            Duplicate(tmp2, static_cast<T>(1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, x2a, x2b, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(-0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encH, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradALocal[2 * nAligned_], gradALocal[2 * nAligned_], tmp2, length);

            Compare(mask, x2b, x2a, AscendC::CMPMODE::GE, length);
            Duplicate(tmp2, static_cast<T>(1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, x2b, x2a, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(-0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encH, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradBLocal[2 * nAligned_], gradBLocal[2 * nAligned_], tmp2, length);

            CompareScalar(mask2, encH, static_cast<float>(0.0), AscendC::CMPMODE::GT, length);

            Compare(mask, y1a, y1b, AscendC::CMPMODE::LE, length);
            Duplicate(tmp2, static_cast<T>(-1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, y1a, y1b, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encW, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradALocal[nAligned_], gradALocal[nAligned_], tmp2, length);

            Compare(mask, y1b, y1a, AscendC::CMPMODE::LE, length);
            Duplicate(tmp2, static_cast<T>(-1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, y1b, y1a, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encW, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradBLocal[nAligned_], gradBLocal[nAligned_], tmp2, length);

            Compare(mask, y2a, y2b, AscendC::CMPMODE::GE, length);
            Duplicate(tmp2, static_cast<T>(1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, y2a, y2b, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(-0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encW, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradALocal[3 * nAligned_], gradALocal[3 * nAligned_], tmp2, length);

            Compare(mask, y2b, y2a, AscendC::CMPMODE::GE, length);
            Duplicate(tmp2, static_cast<T>(1.0), length);
            And(mask, mask, mask2, length);
            Select(tmp2, mask, tmp2, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            Compare(mask, y2b, y2a, AscendC::CMPMODE::EQ, length);
            And(mask, mask, mask2, length);
            Duplicate(tmp3, static_cast<T>(-0.5), length);
            Select(tmp3, mask, tmp3, static_cast<float>(0.0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, length);
            AscendC::Add(tmp2, tmp2, tmp3, length);
            AscendC::Mul(tmp2, tmp2, encW, length);
            AscendC::Mul(tmp2, tmp, tmp2, length);
            AscendC::Add(gradBLocal[3 * nAligned_], gradBLocal[3 * nAligned_], tmp2, length);
        }

        gradAQueue_.EnQue(gradALocal);
        gradBQueue_.EnQue(gradBLocal);
        boxesAQueue_.FreeTensor(boxesALocal);
        boxesBQueue_.FreeTensor(boxesBLocal);
        gradOutQueue_.FreeTensor(gradOutLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t length) {
        LocalTensor<T> gradALocal = gradAQueue_.DeQue<T>();
        LocalTensor<T> gradBLocal = gradBQueue_.DeQue<T>();
        for (int i = 0; i < N; ++i) {
            DataCopyPad(gradAGM_[i][offset], gradALocal[i * nAligned_],
                {1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0});
            DataCopyPad(gradBGM_[i][offset], gradBLocal[i * nAligned_],
                {1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0});
        }
        gradAQueue_.FreeTensor(gradALocal);
        gradBQueue_.FreeTensor(gradBLocal);
    }

  private:
    TPipe *pipe_;
    TQue<TPosition::VECIN, 2> boxesAQueue_;
    TQue<TPosition::VECIN, 2> boxesBQueue_;
    TQue<TPosition::VECIN, 2> gradOutQueue_;
    TQue<TPosition::VECOUT, 2> gradAQueue_;
    TQue<TPosition::VECOUT, 2> gradBQueue_;
    TBuf<TPosition::VECCALC> area1Buf_;
    TBuf<TPosition::VECCALC> area2Buf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> hBuf_;
    TBuf<TPosition::VECCALC> overlapBuf_;
    TBuf<TPosition::VECCALC> unionBuf_;
    TBuf<TPosition::VECCALC> recUnionBuf_;
    TBuf<TPosition::VECCALC> dIouDUnionBuf_;
    TBuf<TPosition::VECCALC> dIouDAreaFactorBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> tmp2Buf_;
    TBuf<TPosition::VECCALC> tmp3Buf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> mask2Buf_;
    TBuf<TPosition::VECCALC> encWBuf_;
    TBuf<TPosition::VECCALC> encHBuf_;
    TBuf<TPosition::VECCALC> encAreaBuf_;
    TBuf<TPosition::VECCALC> dGiouDEncBuf_;
    TBuf<TPosition::VECCALC> encTmpBuf_;

    GlobalTensor<T> boxesAGM_[N];
    GlobalTensor<T> boxesBGM_[N];
    GlobalTensor<T> gradOutGM_;
    GlobalTensor<T> gradAGM_[N];
    GlobalTensor<T> gradBGM_[N];

    int32_t blkIdx_;
    int32_t coreTaskCount_;
    int64_t globalTaskOffset_;
    int64_t nSize_;
    int32_t nAligned_;
    uint32_t modeFlag_;
    float margin_;
};

extern "C" __global__ __aicore__ void bbox_overlaps_grad(
    GM_ADDR boxes_a, GM_ADDR boxes_b, GM_ADDR grad_out, GM_ADDR grad_a, GM_ADDR grad_b,
    GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    KernelBboxOverlapsGrad<DTYPE_BOXES_A, 4> op;
    op.Init(boxes_a, boxes_b, grad_out, grad_a, grad_b, &tilingData, &pipe);
    op.Process();
}

