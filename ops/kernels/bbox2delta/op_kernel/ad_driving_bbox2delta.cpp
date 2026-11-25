/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Bbox2Delta Kernel（proposals/gt 行主序直读，output 通道主序）：
 *   proposals : [N, 4]   行主序 (x1, y1, x2, y2)
 *   gt        : [N, 4]   行主序 (x1, y1, x2, y2)
 *   output    : [4, nPad] 通道主序 (dx, dy, dw, dh)
 * 行主序 [rows,4] 交织整载 + V 管线 GatherMask mod-4 位图解交织（同 delta2bbox 路线）。
 * 计算 center/size -> div/log -> normalize，全程 dst!=src。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

constexpr uint32_t TILE_MAX = 1024;

class KernelBbox2Delta {
public:
    __aicore__ inline KernelBbox2Delta() {}

    __aicore__ inline void Init(GM_ADDR proposals, GM_ADDR gt, GM_ADDR output,
                                Bbox2DeltaTilingData* tiling)
    {
        n_ = tiling->n;
        nPad_ = (n_ + 7) / 8 * 8;
        usedCoreNum_ = tiling->used_core_num;
        blockRows_ = tiling->block_rows;
        lastRows_ = tiling->last_rows;
        tileRows_ = tiling->tile_rows;
        means_[0] = tiling->means0; means_[1] = tiling->means1;
        means_[2] = tiling->means2; means_[3] = tiling->means3;
        stds_[0] = tiling->stds0;   stds_[1] = tiling->stds1;
        stds_[2] = tiling->stds2;   stds_[3] = tiling->stds3;
        invStds_[0] = 1.0f / stds_[0];
        invStds_[1] = 1.0f / stds_[1];
        invStds_[2] = 1.0f / stds_[2];
        invStds_[3] = 1.0f / stds_[3];

        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            rows_ = 0;
            return;
        }
        if (coreIdx < usedCoreNum_ - 1) {
            rows_ = blockRows_;
            rowStart_ = coreIdx * blockRows_;
        } else {
            rows_ = lastRows_;
            rowStart_ = (usedCoreNum_ - 1) * blockRows_;
        }

        propsGm_.SetGlobalBuffer((__gm__ float*)proposals);
        gtGm_.SetGlobalBuffer((__gm__ float*)gt);
        outGm_.SetGlobalBuffer((__gm__ float*)output);

        const uint32_t per = TILE_MAX * sizeof(float);
        pipe.InitBuffer(propBuf_, 4 * per);       // proposals 4 channels
        pipe.InitBuffer(gtBuf_, 4 * per);         // gt 4 channels
        pipe.InitBuffer(tmpBuf_, 4 * per);        // intermediate (pw, ph, gw, gh)
        pipe.InitBuffer(outBuf_, 4 * per);        // output 4 channels
        pipe.InitBuffer(propIntlvBuf_, 4 * per);  // proposals interleaved load buffer
        pipe.InitBuffer(gtIntlvBuf_, 4 * per);    // gt interleaved load buffer
        pipe.InitBuffer(maskBuf_, 16 * sizeof(uint32_t));

        LocalTensor<uint32_t> mask = maskBuf_.Get<uint32_t>();
        const uint32_t loopsM = (rows_ + tileRows_ - 1) / tileRows_;
        const uint32_t tailLen = rows_ - (loopsM - 1) * tileRows_;
        const uint32_t tailTotal = tailLen * 4;
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t pat = 0x11111111u << j;
            mask.SetValue(j * 2 + 0, pat);
            mask.SetValue(j * 2 + 1, pat);
            for (uint32_t wi = 0; wi < 2; wi++) {
                const uint32_t bitLo = (tailTotal / 64) * 64 + wi * 32;
                const uint32_t remain = (tailTotal > bitLo) ? (tailTotal - bitLo) : 0;
                const uint32_t keep = (remain >= 32) ? 0xFFFFFFFFu : ((1u << remain) - 1u);
                mask.SetValue(8 + j * 2 + wi, pat & keep);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process()
    {
        if (rows_ == 0) {
            return;
        }
        const uint32_t loops = (rows_ + tileRows_ - 1) / tileRows_;
        for (uint32_t l = 0; l < loops; l++) {
            uint32_t off = l * tileRows_;
            uint32_t len = (l == loops - 1) ? (rows_ - off) : tileRows_;
            ComputeTile(off, len);
        }
    }

private:
    GlobalTensor<float> propsGm_, gtGm_, outGm_;
    TPipe pipe;
    TBuf<TPosition::VECCALC> propBuf_, gtBuf_, tmpBuf_, outBuf_;
    TBuf<TPosition::VECCALC> propIntlvBuf_, gtIntlvBuf_, maskBuf_;

    uint32_t n_, nPad_, usedCoreNum_, blockRows_, lastRows_, tileRows_;
    uint32_t rows_, rowStart_;
    float means_[4], stds_[4], invStds_[4];

    __aicore__ inline void LoadRows4(GlobalTensor<float>& gm,
                                      LocalTensor<float> intlv,
                                      int eventId,
                                      LocalTensor<float> x1,
                                      LocalTensor<float> y1,
                                      LocalTensor<float> x2,
                                      LocalTensor<float> y2,
                                      uint32_t base, uint32_t len)
    {
        const uint32_t total = len * 4;
        DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = total * sizeof(float);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPadExtParams<float> pad;
        pad.isPad = true;
        pad.leftPadding = 0;
        pad.rightPadding = 0;
        pad.paddingValue = 0;
        DataCopyPad(intlv, gm[base * 4], p, pad);
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        LocalTensor<float> dsts[4] = {x1, y1, x2, y2};
        LocalTensor<uint32_t> mask = maskBuf_.Get<uint32_t>();
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t dstOff = 0;
            for (uint32_t w = 0; w * 64 < total; w++) {
                const bool full = ((w + 1) * 64 <= total);
                uint64_t rsvdCnt = 0;
                GatherMask(dsts[j][dstOff], intlv[w * 64],
                           (full ? mask[j * 2] : mask[8 + j * 2]),
                           false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                dstOff += static_cast<uint32_t>(rsvdCnt);
            }
        }
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
    }

    __aicore__ inline void StoreVec(GlobalTensor<float>& gm, uint32_t base,
                                    LocalTensor<float>& src, uint32_t len)
    {
        DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = len * sizeof(float);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(gm[base], src, p);
    }

    __aicore__ inline void ComputeTile(uint32_t off, uint32_t len)
    {
        uint32_t vlen = ((len + 7) / 8) * 8;
        uint32_t base = rowStart_ + off;

        // proposals 4 channels: px1, py1, px2, py2
        LocalTensor<float> px1 = propBuf_.Get<float>();
        LocalTensor<float> py1 = px1[vlen];
        LocalTensor<float> px2 = py1[vlen];
        LocalTensor<float> py2 = px2[vlen];

        // gt 4 channels: gx1, gy1, gx2, gy2
        LocalTensor<float> gx1 = gtBuf_.Get<float>();
        LocalTensor<float> gy1 = gx1[vlen];
        LocalTensor<float> gx2 = gy1[vlen];
        LocalTensor<float> gy2 = gx2[vlen];

        // intermediate: pw, ph, gw, gh
        LocalTensor<float> pw = tmpBuf_.Get<float>();
        LocalTensor<float> ph = pw[vlen];
        LocalTensor<float> gw = ph[vlen];
        LocalTensor<float> gh = gw[vlen];

        // output 4 channels: dx, dy, dw, dh
        LocalTensor<float> o0 = outBuf_.Get<float>();
        LocalTensor<float> o1 = o0[vlen];
        LocalTensor<float> o2 = o1[vlen];
        LocalTensor<float> o3 = o2[vlen];

        // Load proposals and gt (both [N,4] row-major interleaved)
        LocalTensor<float> propIntlv = propIntlvBuf_.Get<float>();
        LocalTensor<float> gtIntlv = gtIntlvBuf_.Get<float>();
        LoadRows4(propsGm_, propIntlv, 0, px1, py1, px2, py2, base, len);
        LoadRows4(gtGm_, gtIntlv, 1, gx1, gy1, gx2, gy2, base, len);

        // proposals: pw = px2 - px1, ph = py2 - py1
        Sub(pw, px2, px1, vlen);
        Sub(ph, py2, py1, vlen);
        // proposals center: px = (px1 + px2) * 0.5, py = (py1 + py2) * 0.5 (in-place on px1, py1)
        Add(px1, px1, px2, vlen);
        Muls(px1, px1, 0.5f, vlen);  // px1 = px
        Add(py1, py1, py2, vlen);
        Muls(py1, py1, 0.5f, vlen);  // py1 = py

        // gt: gw = gx2 - gx1, gh = gy2 - gy1
        Sub(gw, gx2, gx1, vlen);
        Sub(gh, gy2, gy1, vlen);
        // gt center: gx = (gx1 + gx2) * 0.5, gy = (gy1 + gy2) * 0.5 (in-place on gx1, gy1)
        Add(gx1, gx1, gx2, vlen);
        Muls(gx1, gx1, 0.5f, vlen);  // gx1 = gx
        Add(gy1, gy1, gy2, vlen);
        Muls(gy1, gy1, 0.5f, vlen);  // gy1 = gy

        // dx = (gx - px) / pw
        Sub(o0, gx1, px1, vlen);
        Div(o0, o0, pw, vlen);
        // dy = (gy - py) / ph
        Sub(o1, gy1, py1, vlen);
        Div(o1, o1, ph, vlen);
        // dw = log(gw / pw)
        Div(o2, gw, pw, vlen);
        Ln(o2, o2, vlen);
        // dh = log(gh / ph)
        Div(o3, gh, ph, vlen);
        Ln(o3, o3, vlen);

        // normalize: deltas = (deltas - means) / stds = (deltas + (-means)) * (1/stds)
        Adds(o0, o0, -means_[0], vlen);
        Muls(o0, o0, invStds_[0], vlen);
        Adds(o1, o1, -means_[1], vlen);
        Muls(o1, o1, invStds_[1], vlen);
        Adds(o2, o2, -means_[2], vlen);
        Muls(o2, o2, invStds_[2], vlen);
        Adds(o3, o3, -means_[3], vlen);
        Muls(o3, o3, invStds_[3], vlen);

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        // Store output [4, nPad] channel-major
        StoreVec(outGm_, 0 * nPad_ + base, o0, len); // dx
        StoreVec(outGm_, 1 * nPad_ + base, o1, len); // dy
        StoreVec(outGm_, 2 * nPad_ + base, o2, len); // dw
        StoreVec(outGm_, 3 * nPad_ + base, o3, len); // dh
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
};

extern "C" __global__ __aicore__ void ad_driving_bbox2delta(GM_ADDR proposals, GM_ADDR gt,
                                                            GM_ADDR output, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelBbox2Delta op;
    op.Init(proposals, gt, output, &tilingData);
    op.Process();
}

