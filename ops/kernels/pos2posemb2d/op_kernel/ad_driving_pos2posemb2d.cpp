/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * pos2posemb2d kernel（Vector 实现）：
 *   freq[k]  = exp(-2*floor(k/2)/N * lnT)（lnT 由 tiling 传入，host logf 计算）
 *   emb_y[j] = sin(y*2π*freq[j] + (j mod 2)*π/2)
 *   emb_x[j] = sin(x*2π*freq[j] + (j mod 2)*π/2)
 *   out 行 = concat(emb_y, emb_x)，即 cos 项通过给 sin 参数加 π/2 奇偶偏置实现，
 *   消除 sin/cos 交错存储。
 * 同步纪律与仓库 sine_positional_encoding kernel 一致：
 *   MTE2_V（载入→矢量）、V_MTE3（矢量→写出）、MTE3_V（写出→缓冲复用）。
 */
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr float TWO_PI = 6.283185307179586f;
constexpr float PI_HALF = 1.5707963267948966f;
constexpr uint32_t ALIGN_NUM = 8; // 32B / 4B (float)
}

class KernelPos2posemb2d {
public:
    __aicore__ inline KernelPos2posemb2d() = delete;

    __aicore__ inline KernelPos2posemb2d(
        GM_ADDR pos, GM_ADDR posemb,
        const Pos2posemb2dTilingData& tiling, TPipe* pipe)
        : pipe_(pipe)
    {
        InitTask(tiling);
        InitGM(pos, posemb);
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

    __aicore__ inline void InitTask(const Pos2posemb2dTilingData& tiling)
    {
        coreId_ = GetBlockIdx();
        totalRows_ = tiling.totalRows;
        N_ = tiling.numPosFeats;
        usedCoreNum_ = tiling.usedCoreNum;
        rowsPerCore_ = tiling.rowsPerCore;
        rowsPerChunk_ = tiling.rowsPerChunk;
        lnTemp_ = tiling.lnTemp;
        freqFactor_ = tiling.freqFactor;

        aN_ = Align8(N_);
        rowStart_ = coreId_ * rowsPerCore_;
        rowEnd_ = (rowStart_ + rowsPerCore_ < totalRows_) ? (rowStart_ + rowsPerCore_) : totalRows_;
        needProcess_ = (rowStart_ < rowEnd_);
        // N % 8 == 0 时 y/x 平面行距均为 N（32B 对齐），可按块带 stride 写出
        fastStore_ = (N_ % ALIGN_NUM == 0);
    }

    __aicore__ inline void InitGM(GM_ADDR pos, GM_ADDR posemb)
    {
        posGm_.SetGlobalBuffer((__gm__ float*)(pos));
        outGm_.SetGlobalBuffer((__gm__ float*)(posemb));
    }

    __aicore__ inline void InitBuffer()
    {
        pipe_->InitBuffer(idxUB_, static_cast<uint64_t>(aN_) * sizeof(float));
        pipe_->InitBuffer(scrUB_, static_cast<uint64_t>(aN_) * sizeof(float));
        pipe_->InitBuffer(freqUB_, static_cast<uint64_t>(aN_) * sizeof(float));
        pipe_->InitBuffer(pariUB_, static_cast<uint64_t>(aN_) * sizeof(float));
        pipe_->InitBuffer(argUB_, static_cast<uint64_t>(aN_) * sizeof(float));
        pipe_->InitBuffer(posUB_, static_cast<uint64_t>(Align8(2 * rowsPerChunk_)) * sizeof(float));
        pipe_->InitBuffer(yUB_, static_cast<uint64_t>(rowsPerChunk_) * aN_ * sizeof(float));
        pipe_->InitBuffer(xUB_, static_cast<uint64_t>(rowsPerChunk_) * aN_ * sizeof(float));
    }

    // freq[k] = exp(-2*floor(k/2)/N * lnT)；pari[k] = (k - 2*floor(k/2)) * π/2（全矢量构造，精确）
    __aicore__ inline void BuildTables()
    {
        LocalTensor<float> idx = idxUB_.Get<float>();
        LocalTensor<float> scr = scrUB_.Get<float>();
        LocalTensor<float> freq = freqUB_.Get<float>();
        LocalTensor<float> pari = pariUB_.Get<float>();

        CreateVecIndex(idx, static_cast<float>(0), aN_);
        Muls(scr, idx, 0.5f, aN_);
        Floor(scr, scr, aN_); // floor(k/2)，小整数精确

        Muls(freq, scr, freqFactor_, aN_);
        Muls(freq, freq, -lnTemp_, aN_);
        Exp(freq, freq, aN_);

        Muls(scr, scr, 2.0f, aN_);
        Sub(pari, idx, scr, aN_);
        Muls(pari, pari, PI_HALF, aN_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadPos(LocalTensor<float>& posUb, uint32_t rows)
    {
        uint32_t blockLen = rows * 2 * sizeof(float);
        uint32_t alignedLen = Align8(2 * rows) * sizeof(float);
        DataCopyExtParams params{1, blockLen, 0, 0, 0};
        DataCopyPadExtParams<float> padParams;
        padParams.isPad = (alignedLen > blockLen);
        padParams.leftPadding = 0;
        padParams.rightPadding = static_cast<uint8_t>((alignedLen - blockLen) / sizeof(float));
        padParams.paddingValue = 0.0f;
        DataCopyPad(posUb, posGm_[static_cast<uint64_t>(chunkStart_) * 2], params, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void ComputeChunk(LocalTensor<float>& posUb, LocalTensor<float>& yUb,
        LocalTensor<float>& xUb, uint32_t rows)
    {
        LocalTensor<float> freq = freqUB_.Get<float>();
        LocalTensor<float> pari = pariUB_.Get<float>();
        LocalTensor<float> arg = argUB_.Get<float>();

        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; r++) {
            float y2pi = posUb.GetValue(2 * r + 1) * TWO_PI;
            float x2pi = posUb.GetValue(2 * r) * TWO_PI;
            // emb_y
            Muls(arg, freq, y2pi, N_);
            Add(arg, arg, pari, N_);
            Sin(yUb[r * aN_], arg, N_);
            // emb_x
            Muls(arg, freq, x2pi, N_);
            Add(arg, arg, pari, N_);
            Sin(xUb[r * aN_], arg, N_);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreChunk(LocalTensor<float>& yUb, LocalTensor<float>& xUb, uint32_t rows)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        uint64_t gmBase = static_cast<uint64_t>(chunkStart_) * N_ * 2;
        const uint32_t blockLen = N_ * 4; // sizeof(float)
        if (fastStore_) {
            // y 平面: 行距 N fp32（srcStride=0），GM 行距 2N → dstStride = N/8 个 32B 块
            DataCopyExtParams params{static_cast<uint16_t>(rows), blockLen, 0,
                static_cast<uint16_t>(N_ / ALIGN_NUM), 0};
            DataCopyPad(outGm_[gmBase], yUb, params);
            DataCopyPad(outGm_[gmBase + N_], xUb, params);
        } else {
            DataCopyExtParams params{1, blockLen, 0, 0, 0};
            for (uint32_t r = 0; r < rows; r++) {
                DataCopyPad(outGm_[gmBase + static_cast<uint64_t>(r) * N_ * 2], yUb[r * aN_], params);
                DataCopyPad(outGm_[gmBase + static_cast<uint64_t>(r) * N_ * 2 + N_], xUb[r * aN_], params);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
    }

private:
    TPipe* pipe_;
    TBuf<TPosition::VECCALC> idxUB_, scrUB_, freqUB_, pariUB_, argUB_;
    TBuf<TPosition::VECCALC> posUB_, yUB_, xUB_;
    GlobalTensor<float> posGm_;
    GlobalTensor<float> outGm_;

    uint32_t coreId_, usedCoreNum_;
    uint32_t totalRows_, N_, aN_;
    uint32_t rowsPerCore_, rowsPerChunk_;
    uint32_t rowStart_, rowEnd_, chunkStart_;
    float lnTemp_;
    float freqFactor_;
    bool needProcess_;
    bool fastStore_;
};

__aicore__ inline void KernelPos2posemb2d::Process()
{
    if (!needProcess_) {
        return;
    }
    BuildTables();
    LocalTensor<float> posUb = posUB_.Get<float>();
    LocalTensor<float> yUb = yUB_.Get<float>();
    LocalTensor<float> xUb = xUB_.Get<float>();
    for (chunkStart_ = rowStart_; chunkStart_ < rowEnd_; chunkStart_ += rowsPerChunk_) {
        uint32_t rows = (chunkStart_ + rowsPerChunk_ < rowEnd_) ? rowsPerChunk_ : (rowEnd_ - chunkStart_);
        LoadPos(posUb, rows);
        ComputeChunk(posUb, yUb, xUb, rows);
        StoreChunk(yUb, xUb, rows);
    }
}

extern "C" __global__ __aicore__ void ad_driving_pos2posemb2d(
    GM_ADDR pos, GM_ADDR posemb, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    KernelPos2posemb2d op(pos, posemb, tiling_data, &pipe);
    op.Process();
}
