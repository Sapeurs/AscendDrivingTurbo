/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t ALIGN_NUM = 8; // 32B / 4B (float)
constexpr uint32_t BIG_TILE_NUM = 3; // E(embed), M(mul), S(sin/cos output)
// Compatible with CANN 8.x and CANN 9.0+
#if !defined(CANN_VERSION_MAJOR ) || (CANN_VERSION_MAJOR  < 9)
constexpr AscendC::CumSumConfig kCumSumLastAxisCfg{true, false, true};
constexpr AscendC::CumSumConfig kCumSumFirstAxisCfg{false, false, true};
#else // In CANN 9.0+, kCumSumLastAxisCfg surpport more than 4 parameters
constexpr AscendC::CumSumConfig kCumSumLastAxisCfg{
    true, false, true, AscendC::CumSumAlgorithm::CUMSUM_ALGORITHM_LINEBYLINE
};
constexpr AscendC::CumSumConfig kCumSumFirstAxisCfg{
    false, false, true, AscendC::CumSumAlgorithm::CUMSUM_ALGORITHM_LINEBYLINE
};
#endif
}

class KernelSinePositionalEncoding {
public:
    __aicore__ inline KernelSinePositionalEncoding() = delete;

    __aicore__ inline KernelSinePositionalEncoding(
        GM_ADDR mask, GM_ADDR pos,
        const SinePositionalEncodingTilingData& tiling, TPipe* pipe)
        : pipe_(pipe)
    {
        InitTask(tiling);
        InitGM(mask, pos);
        InitBuffer();
    }

    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b) const
    {
        return (a + b - 1) / b;
    }
    __aicore__ inline uint32_t Align8(uint32_t a) const
    {
        return CeilDiv(a, ALIGN_NUM) * ALIGN_NUM;
    }

    __aicore__ inline void InitTask(const SinePositionalEncodingTilingData& tiling)
    {
        coreId_ = GetBlockIdx();
        usedCoreNum_ = tiling.usedCoreNum;
        B_ = tiling.batchSize;
        H_ = tiling.height;
        W_ = tiling.width;
        numFeats_ = tiling.numFeats;
        tileW_ = tiling.tileW;
        tileHForX_ = tiling.tileHForX;
        scale_ = tiling.scale;
        offset_ = tiling.offset;
        eps_ = tiling.eps;
        normalize_ = (tiling.normalize != 0);
        lnTemp_ = tiling.lnTemp;
        cumSumTmpSize_ = tiling.cumSumTmpSize;

        alignedW_ = Align8(W_);
        aColsMaxY_ = Align8(tileW_);
        perBatchY_ = CeilDiv(W_, tileW_);
        perBatchX_ = CeilDiv(H_, tileHForX_);
        unitsY_ = B_ * perBatchY_;
        unitsX_ = B_ * perBatchX_;
    }

    __aicore__ inline void InitGM(GM_ADDR mask, GM_ADDR pos)
    {
        maskGm_.SetGlobalBuffer((__gm__ float*)(mask));
        posGm_.SetGlobalBuffer((__gm__ float*)(pos));
    }

    __aicore__ inline void InitBuffer()
    {
        uint32_t yTile = H_ * aColsMaxY_;
        uint32_t xTile = tileHForX_ * alignedW_;
        uint32_t bigTile = (yTile > xTile) ? yTile : xTile;
        for (uint32_t i = 0; i < BIG_TILE_NUM; i++) {
            pipe_->InitBuffer(tileUB_[i], static_cast<uint64_t>(bigTile) * sizeof(float));
        }
        uint32_t alignedN = Align8(numFeats_);
        pipe_->InitBuffer(dimTUB_, alignedN * sizeof(float));
        uint32_t denomLen = (aColsMaxY_ > tileHForX_) ? aColsMaxY_ : tileHForX_;
        pipe_->InitBuffer(denomUB_, denomLen * sizeof(float));
        uint32_t lastRowLen = (aColsMaxY_ > alignedW_) ? aColsMaxY_ : alignedW_;
        pipe_->InitBuffer(lastRowUB_, lastRowLen * sizeof(float));
        pipe_->InitBuffer(sharedTmpUB_, cumSumTmpSize_);
    }

    // mask 载入 M 缓冲，然后 embed = 1 - mask（用 Duplicate+Sub，无 Neg API）
    __aicore__ inline void LoadNotMask(LocalTensor<float> embed, uint64_t gmBase,
        uint32_t start, uint32_t count, uint32_t rowLen, uint32_t rowUBStride)
    {
        LocalTensor<float> maskBuf = tileUB_[1].Get<float>();
        uint32_t blockLen = rowLen * sizeof(float);
        uint32_t rightPad = 0;
        if (blockLen % 32 != 0) {
            uint32_t alignedBlockLen = (blockLen + 31) & ~31u;
            rightPad = (alignedBlockLen - blockLen) / sizeof(float);
        }
        DataCopyExtParams params{1, blockLen, 0, 0, 0};
        DataCopyPadExtParams<float> padParams;
        padParams.isPad = (rightPad > 0);
        padParams.leftPadding = 0;
        padParams.rightPadding = static_cast<uint8_t>(rightPad);
        padParams.paddingValue = 0.0f;

        for (uint32_t r = 0; r < count; r++) {
            uint64_t srcOff = gmBase + static_cast<uint64_t>(r) * W_ + start;
            DataCopyPad(maskBuf[r * rowUBStride], maskGm_[srcOff], params, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t totalElems = count * rowUBStride;
        Duplicate(embed, 1.0f, totalElems);
        Sub(embed, embed, maskBuf, totalElems);
    }

    // dimT = exp(floor(i/2) * (2/numFeats) * lnTemp)
    __aicore__ inline void ComputeDimTInv()
    {
        LocalTensor<float> dimT = dimTUB_.Get<float>();
        uint32_t alignedN = Align8(numFeats_);

        CreateVecIndex(dimT, static_cast<float>(0), alignedN);
        Muls(dimT, dimT, 0.5f, alignedN);
        Floor(dimT, dimT, alignedN);
        float factor = 2.0f / numFeats_;
        Muls(dimT, dimT, factor, alignedN);
        Muls(dimT, dimT, lnTemp_, alignedN);
        Exp(dimT, dimT, alignedN);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
    }

    __aicore__ inline void CumSumH(LocalTensor<float> embed, uint32_t aCols)
    {
        AscendC::CumSumInfo info;
        info.outter = H_;
        info.inner  = aCols;
        LocalTensor<float> lastRow = lastRowUB_.Get<float>();
        LocalTensor<uint8_t> sharedTmp = sharedTmpUB_.Get<uint8_t>();
        AscendC::CumSum<float, kCumSumFirstAxisCfg>(embed, lastRow, embed, sharedTmp, info);
        SetFlag<HardEvent::V_V>(EVENT_ID2);
        WaitFlag<HardEvent::V_V>(EVENT_ID2);
    }

    __aicore__ inline void CumSumW(LocalTensor<float> embed, uint32_t rows)
    {
        AscendC::CumSumInfo info;
        info.outter = rows;
        info.inner  = alignedW_;
        LocalTensor<float> lastRow = lastRowUB_.Get<float>();
        LocalTensor<uint8_t> sharedTmp = sharedTmpUB_.Get<uint8_t>();
        AscendC::CumSum<float, kCumSumLastAxisCfg>(embed, lastRow, embed, sharedTmp, info);
        SetFlag<HardEvent::V_V>(EVENT_ID2);
        WaitFlag<HardEvent::V_V>(EVENT_ID2);
    }

    __aicore__ inline void NormalizeY(LocalTensor<float> embed, uint32_t aCols)
    {
        LocalTensor<float> denom = denomUB_.Get<float>();
        Adds(denom, embed[(H_ - 1) * aCols], 0.0f, aCols);
        Adds(denom, denom, eps_, aCols);
        for (uint32_t r = 0; r < H_; r++) {
            Adds(embed[r * aCols], embed[r * aCols], offset_, aCols);
            Div(embed[r * aCols], embed[r * aCols], denom, aCols);
            Muls(embed[r * aCols], embed[r * aCols], scale_, aCols);
        }
    }

    // X 路径归一化：标量除法保精度
    __aicore__ inline void NormalizeX(LocalTensor<float> embed, uint32_t rows)
    {
        LocalTensor<float> denom = denomUB_.Get<float>();
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        for (uint32_t r = 0; r < rows; r++) {
            float lastVal = embed.GetValue(r * alignedW_ + (W_ - 1));
            denom.SetValue(r, lastVal);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        Adds(denom, denom, eps_, rows);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        for (uint32_t r = 0; r < rows; r++) {
            float invDenom = scale_ / denom.GetValue(r);
            Adds(embed[r * alignedW_], embed[r * alignedW_], offset_, alignedW_);
            Muls(embed[r * alignedW_], embed[r * alignedW_], invDenom, alignedW_);
        }
    }

    // 逐对生成 pos（k, k+1 共享同一次 Muls）并写回 GM
    // tileUB: [0]=E(embed), [1]=M(mul), [2]=S(sin/cos output, 复用)
    // event: V_MTE3 / MTE3_V 用 EVENT_ID4，每步排空杜绝 stale flag
    __aicore__ inline void ComputePosAndWrite(LocalTensor<float> embed, uint32_t totalElems,
        uint32_t rows, uint32_t rowUBStride,
        uint64_t gmBase, uint64_t planeOff, uint32_t rowStart, uint32_t colStart, uint32_t cols)
    {
        LocalTensor<float> mulBuf = tileUB_[1].Get<float>();
        LocalTensor<float> outBuf = tileUB_[2].Get<float>();
        uint64_t planeSize = static_cast<uint64_t>(H_) * W_;
        DataCopyExtParams params{1, static_cast<uint32_t>(cols * sizeof(float)), 0, 0, 0};

        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);

        for (uint32_t j = 0; j < CeilDiv(numFeats_, 2u); j++) {
            uint32_t k = 2 * j;
            float t = 1.0f / dimTUB_.Get<float>().GetValue(k);

            Muls(mulBuf, embed, t, totalElems);

            // Sin → outBuf, 写 plane k
            Sin(outBuf, mulBuf, totalElems);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
            for (uint32_t r = 0; r < rows; r++) {
                uint64_t dstOff = gmBase + planeOff + static_cast<uint64_t>(k) * planeSize
                    + static_cast<uint64_t>(rowStart + r) * W_ + colStart;
                DataCopyPad(posGm_[dstOff], outBuf[r * rowUBStride], params);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);

            // Cos → outBuf (复用), 写 plane k+1
            if (k + 1 < numFeats_) {
                Cos(outBuf, mulBuf, totalElems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                for (uint32_t r = 0; r < rows; r++) {
                    uint64_t dstOff = gmBase + planeOff + static_cast<uint64_t>(k + 1) * planeSize
                        + static_cast<uint64_t>(rowStart + r) * W_ + colStart;
                    DataCopyPad(posGm_[dstOff], outBuf[r * rowUBStride], params);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
        }
    }

    // Y 路径单元：batch b 的列块 [wStart, wStart+cols)
    __aicore__ inline void RunYUnit(uint32_t b, uint32_t chunk)
    {
        uint32_t wStart = chunk * tileW_;
        uint32_t cols = (wStart + tileW_ > W_) ? (W_ - wStart) : tileW_;
        uint32_t aCols = Align8(cols);
        LocalTensor<float> embed = tileUB_[0].Get<float>();

        LoadNotMask(embed, static_cast<uint64_t>(b) * H_ * W_, wStart, H_, cols, aCols);
        CumSumH(embed, aCols);
        if (normalize_) {
            NormalizeY(embed, aCols);
        }
        uint64_t gmBase = static_cast<uint64_t>(b) * (numFeats_ * 2) * H_ * W_;
        ComputePosAndWrite(embed, H_ * aCols, H_, aCols, gmBase, 0, 0, wStart, cols);
    }

    // X 路径单元：batch b 的行块 [hStart, hStart+rows)
    __aicore__ inline void RunXUnit(uint32_t b, uint32_t chunk)
    {
        uint32_t hStart = chunk * tileHForX_;
        uint32_t rows = (hStart + tileHForX_ > H_) ? (H_ - hStart) : tileHForX_;
        LocalTensor<float> embed = tileUB_[0].Get<float>();

        LoadNotMask(embed, static_cast<uint64_t>(b) * H_ * W_
            + static_cast<uint64_t>(hStart) * W_, 0, rows, W_, alignedW_);
        CumSumW(embed, rows);
        if (normalize_) {
            NormalizeX(embed, rows);
        }
        uint64_t gmBase = static_cast<uint64_t>(b) * (numFeats_ * 2) * H_ * W_;
        uint64_t planeOff = static_cast<uint64_t>(numFeats_) * H_ * W_;
        ComputePosAndWrite(embed, rows * alignedW_, rows, alignedW_,
            gmBase, planeOff, hStart, 0, W_);
    }

private:
    TPipe* pipe_;
    TBuf<TPosition::VECCALC> tileUB_[BIG_TILE_NUM];
    TBuf<TPosition::VECCALC> dimTUB_, denomUB_, lastRowUB_, sharedTmpUB_;
    GlobalTensor<float> maskGm_;
    GlobalTensor<float> posGm_;

    uint32_t coreId_, usedCoreNum_;
    uint32_t B_, H_, W_, numFeats_;
    uint32_t tileW_, tileHForX_;
    uint32_t alignedW_, aColsMaxY_;
    uint32_t perBatchY_, perBatchX_;
    uint32_t unitsY_, unitsX_;
    float scale_, offset_, eps_, lnTemp_;
    bool normalize_;
    uint32_t cumSumTmpSize_;
};

__aicore__ inline void KernelSinePositionalEncoding::Process()
{
    ComputeDimTInv();
    uint32_t totalUnits = unitsY_ + unitsX_;
    for (uint32_t u = coreId_; u < totalUnits; u += usedCoreNum_) {
        if (u < unitsY_) {
            RunYUnit(u / perBatchY_, u % perBatchY_);
        } else {
            uint32_t v = u - unitsY_;
            RunXUnit(v / perBatchX_, v % perBatchX_);
        }
    }
}

extern "C" __global__ __aicore__ void sine_positional_encoding(
    GM_ADDR mask, GM_ADDR pos, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    KernelSinePositionalEncoding op(mask, pos, tiling_data, &pipe);
    op.Process();
}
