/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Delta2BBox 反向 Kernel（rois 恒行主序直读 + deltas/grad_out 双布局，全程二元向量算子 dst!=src，rois 累加走 Axpy）：
 *   grad_out    : deltas_row_major=1 时 [N, C*4] 行主序直通（同前向白名单 S∈{4,8,16,32}
 *                 ——OD-120 GatherMask 每调用 keep 须 8 倍数；GM 交织整载 + 两段级联提取）；
 *                 =0 时 [C*4, N] 通道主序（cols=64/方阵等由 csrc transpose 归一老路径）
 *   rois        : [N, 4] 恒行主序（同前向契约：autograd 链路天然行主序连续，
 *                 LoadRows4 交织整载 + GatherMask mod-4 分离，免 transpose）
 *   deltas      : 同 grad_out 双布局
 *   grad_deltas : [C*4, nPad] （写端通道主序——AscendC 无 scatter 交织写原语）
 *   grad_rois   : [4,   nPad]  跨类别求和
 *
 * 每个 (框 n, 类别 cl) 先重算前向中间量，再逐段链式求导：
 *   denorm  = deltas*stds + means
 *   dwh     = clamp(denorm_dwh)            （add_ctr: 仅上界；否则双向）
 *   M       = pwh * denorm_dxy             （add_ctr: clamp ±ctr）
 *   A=gx    = pxy + M ;  E=exp(dwh) ;  Bx=0.5*pwh*E
 *   o0=A-Bx, o2=A+Bx（y 轴同构）；clip_border 时对角点 clamp
 * 反向（x 轴，y 轴对称）：
 *   dAx = g0'+g2', dBx = g2'-g0'     （g' 为经 clip 掩码后的上游梯度）
 *   grad_dx  = (dAx*ctrMask) * pwh * stds0
 *   grad_dw  = dBx * Bx * dwhMask * stds2
 *   grad_w   = dAx*ctrMask*dx + dBx*0.5*E
 *   grad_px  = dAx ; grad_x1r = 0.5*grad_px - grad_w ; grad_x2r = 0.5*grad_px + grad_w
 * clamp/clip 用 CompareScalar+Select 生成 straight-through 掩码，与 torch.autograd 对齐。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

constexpr uint32_t TILE_MAX = 512; // 与 host TILE_ROWS_GRAD 一致

class KernelDelta2BBoxGrad {
public:
    __aicore__ inline KernelDelta2BBoxGrad() {}

    __aicore__ inline void Init(GM_ADDR gradOut, GM_ADDR rois, GM_ADDR deltas,
                                GM_ADDR gradDeltas, GM_ADDR gradRois,
                                Delta2BBoxTilingData* tiling)
    {
        n_ = tiling->n;
        nPad_ = (n_ + 7) / 8 * 8;
        c_ = tiling->c;
        usedCoreNum_ = tiling->used_core_num;
        blockRows_ = tiling->block_rows;
        lastRows_ = tiling->last_rows;
        tileRows_ = tiling->tile_rows;
        means_[0] = tiling->means0; means_[1] = tiling->means1;
        means_[2] = tiling->means2; means_[3] = tiling->means3;
        stds_[0] = tiling->stds0; stds_[1] = tiling->stds1;
        stds_[2] = tiling->stds2; stds_[3] = tiling->stds3;
        maxRatio_ = tiling->max_ratio;
        ctrClamp_ = tiling->ctr_clamp;
        maxH_ = tiling->max_h;
        maxW_ = tiling->max_w;
        clipBorder_ = (tiling->clip_border != 0);
        addCtrClamp_ = (tiling->add_ctr_clamp != 0);
        S_ = c_ * 4;
        deltasRowMajor_ = (tiling->deltas_row_major != 0);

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

        gradOutGm_.SetGlobalBuffer((__gm__ float*)gradOut);
        roisGm_.SetGlobalBuffer((__gm__ float*)rois);
        deltasGm_.SetGlobalBuffer((__gm__ float*)deltas);
        gradDeltasGm_.SetGlobalBuffer((__gm__ float*)gradDeltas);
        gradRoisGm_.SetGlobalBuffer((__gm__ float*)gradRois);

        const uint32_t per = TILE_MAX * sizeof(float);
        pipe.InitBuffer(roisBuf_, 4 * per);      // x1,y1,x2,y2
        pipe.InitBuffer(pxyBuf_, 4 * per);       // pxyx,pxyy,pwhw,pwhh
        pipe.InitBuffer(roisGradBuf_, 4 * per);  // grx1,gry1,grx2,gry2（跨类累加）
        pipe.InitBuffer(delBuf_, 4 * per);       // d0,d1,d2,d3
        pipe.InitBuffer(gradBuf_, 4 * per);      // g0,g1,g2,g3
        pipe.InitBuffer(tmpABuf_, 4 * per);      // Mx,My,gx,gy
        pipe.InitBuffer(tmpBBuf_, 4 * per);      // E2,E3,Bx,By
        pipe.InitBuffer(tmpCBuf_, 4 * per);      // dAx,dBx,dAy,dBy
        pipe.InitBuffer(tmpDBuf_, 4 * per);      // dAxM,dAyM,tmp,tmp
        pipe.InitBuffer(tmpEBuf_, 4 * per);      // gradWx,gradWy,tmp,tmp
        pipe.InitBuffer(tmpFBuf_, 4 * per);      // hpx,hpy,tmp,tmp
        pipe.InitBuffer(outBuf_, 4 * per);       // grad channel 输出
        pipe.InitBuffer(oBuf_, 4 * per);         // o0p,o1p,o2p,o3p（clip 前角点）
        pipe.InitBuffer(maskBuf_, 10 * TILE_MAX * sizeof(uint8_t));  // CompareScalar 掩码每元素 1 字节（knn_query/fps 先例），10 槽 × TILE_MAX
        pipe.InitBuffer(intlvBuf_, 4 * per);      // rois 行主序交织块 [len,4]（LoadRows4）
        pipe.InitBuffer(deltaIntlvBuf_, 4 * per); // 行主序 deltas 交织块 [len,S]（LoadIntlv）
        pipe.InitBuffer(gradIntlvBuf_, 4 * per);  // 行主序 grad_out 交织块 [len,S]（LoadIntlv）
        pipe.InitBuffer(subBuf_, 4 * per);       // Gather4 Stage1 列组提取子块 [len,4]
        pipe.InitBuffer(gmaskBuf_, 48 * sizeof(uint32_t));  // GatherMask 位图：16 word mod-4 相位 + 4*c word 列组

        // 核级一次构造 GatherMask 位图（同前向）：rows_/tileRows_ 已知，尾窗 keep 清零防 UB 越界读。
        // 16 word：mod-4 相位 j 的 64 位窗口位图（位 r*4+j）×2 窗；
        // 32 word：S>4 行主序第 cl 列组（r*S+4cl+j 位）×2 窗。全 0 word 时 GatherMask 返回 0，
        // 不算违规（OD-120 只要求调用落点 32B 对齐 + keep 8 倍数——位图含全 0 word 无 8 倍数约束）。
        LocalTensor<uint32_t> gmask = gmaskBuf_.Get<uint32_t>();
        const uint32_t loopsM = (rows_ + tileRows_ - 1) / tileRows_;
        const uint32_t tailLen = rows_ - (loopsM - 1) * tileRows_;
        const uint32_t tailTotal = tailLen * 4;
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t pat = 0x11111111u << j;
            gmask.SetValue(j * 2 + 0, pat);                       // 满窗：位 r*4+j（r=0..15）
            gmask.SetValue(j * 2 + 1, pat);                       // 满窗：位 r*4+j（r=16..31）
            for (uint32_t wi = 0; wi < 2; wi++) {                 // 尾窗 keep
                const uint32_t bitLo = (tailTotal / 64) * 64 + wi * 32;
                const uint32_t remain = (tailTotal > bitLo) ? (tailTotal - bitLo) : 0;
                const uint32_t keep = (remain >= 32) ? 0xFFFFFFFFu : ((1u << remain) - 1u);
                gmask.SetValue(8 + j * 2 + wi, pat & keep);
            }
        }
        if (deltasRowMajor_ && S_ > 4) {
            const uint32_t tailTotalD = tailLen * S_;
            const uint32_t rMax = 64 / S_;                        // 8/4/2
            for (uint32_t k = 0; k < c_; k++) {
                uint32_t m[2] = {0, 0};
                for (uint32_t r = 0; r < rMax; r++) {
                    for (uint32_t jj = 0; jj < 4; jj++) {
                        const uint32_t q = r * S_ + k * 4 + jj;   // 列组内 4 连续 bit
                        m[q / 32] |= (1u << (q % 32));
                    }
                }
                gmask.SetValue(16 + k * 4 + 0, m[0]);
                gmask.SetValue(16 + k * 4 + 1, m[1]);
                for (uint32_t wi = 0; wi < 2; wi++) {             // 尾窗 keep
                    const uint32_t bitLo = (tailTotalD / 64) * 64 + wi * 32;
                    const uint32_t remain = (tailTotalD > bitLo) ? (tailTotalD - bitLo) : 0;
                    const uint32_t keep = (remain >= 32) ? 0xFFFFFFFFu : ((1u << remain) - 1u);
                    gmask.SetValue(16 + k * 4 + 2 + wi, m[wi] & keep);
                }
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
    GlobalTensor<float> gradOutGm_, roisGm_, deltasGm_, gradDeltasGm_, gradRoisGm_;
    TPipe pipe;
    TBuf<TPosition::VECCALC> roisBuf_, pxyBuf_, roisGradBuf_, delBuf_, gradBuf_;
    TBuf<TPosition::VECCALC> tmpABuf_, tmpBBuf_, tmpCBuf_, tmpDBuf_, tmpEBuf_, tmpFBuf_;
    TBuf<TPosition::VECCALC> outBuf_, oBuf_, maskBuf_;
    TBuf<TPosition::VECCALC> intlvBuf_, deltaIntlvBuf_, gradIntlvBuf_, subBuf_, gmaskBuf_;

    uint32_t n_, nPad_, c_, S_, usedCoreNum_, blockRows_, lastRows_, tileRows_;
    uint32_t rows_, rowStart_;
    float means_[4], stds_[4], maxRatio_, ctrClamp_;
    uint32_t maxH_, maxW_;
    bool clipBorder_, addCtrClamp_, deltasRowMajor_;

    __aicore__ inline void LoadVec(LocalTensor<float>& dst, GlobalTensor<float>& gm,
                                   uint32_t base, uint32_t len)
    {
        DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = len * sizeof(float);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPadExtParams<float> pad;
        pad.isPad = true;
        pad.leftPadding = 0;
        pad.rightPadding = 0;
        pad.paddingValue = 0;
        DataCopyPad(dst, gm[base], p, pad);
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

    // [rois 行主序直读] [len,4] GM 交织块整载到 intlvBuf_（1 次 DataCopyPad 替 4 次
    // 通道主序 LoadVec——MTE2 效率：连续大块搬运优于 4 小块；GM 仅读 1 次），
    // 随后 GatherMask mod-4 相位分离（位 r*4+j）——AscendC 无读端 scatter 原语，
    // GatherMask 是唯一交织提取原语（前向已实证）。掩码位图在 Init 构造。
    // 事件对 id0：与通道主序 deltas/grad_out LoadVec 复用同一对（程序序串行）。
    __aicore__ inline void LoadRows4(GlobalTensor<float>& gm, LocalTensor<float> x1,
                                      LocalTensor<float> y1, LocalTensor<float> x2,
                                      LocalTensor<float> y2, uint32_t base, uint32_t len)
    {
        const uint32_t total = len * 4;
        LocalTensor<float> intlv = intlvBuf_.Get<float>();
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
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);   // MTE2(交织块) 就绪后 V 才能读

        Separate4(intlv, x1, y1, x2, y2, len);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);   // V(intlv 读) 完成后 MTE2 才能重写 intlv（rois 专用 id0）
    }

    // [mod-4 分离原语] [rows,4] 交织 UB 块 → 4 通道平面（LoadRows4 内层提取段，供
    // Gather4 Stage2 复用：deltaIntlv/gradIntlv S=4 直取 / sub 子块同构分离共用同一位图与窗口纪律）。
    __aicore__ inline void Separate4(LocalTensor<float>& src, LocalTensor<float> x1,
                                     LocalTensor<float> y1, LocalTensor<float> x2,
                                     LocalTensor<float> y2, uint32_t len)
    {
        const uint32_t total = len * 4;
        LocalTensor<float> dsts[4] = {x1, y1, x2, y2};
        LocalTensor<uint32_t> mask = gmaskBuf_.Get<uint32_t>();
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t dstOff = 0;
            for (uint32_t w = 0; w * 64 < total; w++) {
                const bool full = ((w + 1) * 64 <= total);
                uint64_t rsvdCnt = 0;
                GatherMask(dsts[j][dstOff], src[w * 64], (full ? mask[j * 2] : mask[8 + j * 2]),
                           false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                dstOff += static_cast<uint32_t>(rsvdCnt);
            }
        }
    }

    // [行主序 deltas/grad_out 载入] tile 级一次载入 [len, S] 交织块（id1 事件对，与
    // rois 的 intlv/id0 完全独立；deltas 与 grad_out 两次调用共享 id1——程序序串行）。
    // cl 循环内 Gather4 只做 V 相位提取，GM 仅读 1 次。
    __aicore__ inline void LoadIntlv(TBuf<TPosition::VECCALC>& buf, GlobalTensor<float>& gm,
                                     uint32_t base, uint32_t len)
    {
        const uint32_t total = len * S_;
        LocalTensor<float> intlv = buf.Get<float>();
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
        DataCopyPad(intlv, gm[base * S_], p, pad);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);   // MTE2(交织块) 就绪后 V 才能读
    }

    // [行主序 deltas/grad_out 解交织] 两段级联（OD-120：每调用 keep 必须 8 的倍数）：
    //   S=4：intlv 即 [len,4] 交织，直接 Separate4（C=1 实证路径）。
    //   S>4：Stage1 列组位图提取第 cl 通道组 4 连列 → sub [len,4]（keep=(64/S)*4∈{32,16,8}，
    //     dst 落点 128B/64B/32B 对齐推进）；Stage2 Separate4 分离 sub → d0..d3（keep=16/窗）。
    //   两段全 V 管线，无中间事件对（V 程序序保证 sub RAW）；GM 仅读 1 次。
    __aicore__ inline void Gather4(LocalTensor<float>& src, LocalTensor<float>& d0,
                                    LocalTensor<float>& d1, LocalTensor<float>& d2,
                                    LocalTensor<float>& d3, uint32_t cl, uint32_t len)
    {
        if (S_ == 4) {
            Separate4(src, d0, d1, d2, d3, len);
            return;
        }
        const uint32_t total = len * S_;
        LocalTensor<float> sub = subBuf_.Get<float>();
        LocalTensor<uint32_t> mask = gmaskBuf_.Get<uint32_t>();
        uint32_t subOff = 0;
        for (uint32_t w = 0; w * 64 < total; w++) {
            const bool full = ((w + 1) * 64 <= total);
            uint64_t rsvdCnt = 0;
            GatherMask(sub[subOff], src[w * 64],
                       (full ? mask[16 + cl * 4] : mask[16 + cl * 4 + 2]),
                       false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            subOff += static_cast<uint32_t>(rsvdCnt);
        }
        Separate4(sub, d0, d1, d2, d3, len);
    }

    __aicore__ inline void ComputeTile(uint32_t off, uint32_t len)
    {
        const uint32_t vlen = ((len + 7) / 8) * 8;
        const uint32_t base = rowStart_ + off;

        LocalTensor<float> x1 = roisBuf_.Get<float>();
        LocalTensor<float> y1 = x1[vlen];
        LocalTensor<float> x2 = y1[vlen];
        LocalTensor<float> y2 = x2[vlen];

        LocalTensor<float> pxyx = pxyBuf_.Get<float>();
        LocalTensor<float> pxyy = pxyx[vlen];
        LocalTensor<float> pwhw = pxyy[vlen];
        LocalTensor<float> pwhh = pwhw[vlen];

        LocalTensor<float> grx1 = roisGradBuf_.Get<float>();
        LocalTensor<float> gry1 = grx1[vlen];
        LocalTensor<float> grx2 = gry1[vlen];
        LocalTensor<float> gry2 = grx2[vlen];

        LocalTensor<float> d0 = delBuf_.Get<float>();
        LocalTensor<float> d1 = d0[vlen];
        LocalTensor<float> d2 = d1[vlen];
        LocalTensor<float> d3 = d2[vlen];

        LocalTensor<float> g0 = gradBuf_.Get<float>();
        LocalTensor<float> g1 = g0[vlen];
        LocalTensor<float> g2 = g1[vlen];
        LocalTensor<float> g3 = g2[vlen];

        LocalTensor<float> Mx = tmpABuf_.Get<float>();
        LocalTensor<float> My = Mx[vlen];
        LocalTensor<float> gx = My[vlen];
        LocalTensor<float> gy = gx[vlen];

        LocalTensor<float> E2 = tmpBBuf_.Get<float>();
        LocalTensor<float> E3 = E2[vlen];
        LocalTensor<float> Bx = E3[vlen];
        LocalTensor<float> By = Bx[vlen];

        LocalTensor<float> dAx = tmpCBuf_.Get<float>();
        LocalTensor<float> dBx = dAx[vlen];
        LocalTensor<float> dAy = dBx[vlen];
        LocalTensor<float> dBy = dAy[vlen];

        LocalTensor<float> dAxM = tmpDBuf_.Get<float>();
        LocalTensor<float> dAyM = dAxM[vlen];
        LocalTensor<float> tD2 = dAyM[vlen];
        LocalTensor<float> tD3 = tD2[vlen];

        LocalTensor<float> gradWx = tmpEBuf_.Get<float>();
        LocalTensor<float> gradWy = gradWx[vlen];
        LocalTensor<float> tE2 = gradWy[vlen];
        LocalTensor<float> tE3 = tE2[vlen];

        LocalTensor<float> hpx = tmpFBuf_.Get<float>();
        LocalTensor<float> hpy = hpx[vlen];
        LocalTensor<float> tF2 = hpy[vlen];

        LocalTensor<float> out0 = outBuf_.Get<float>();
        LocalTensor<float> out1 = out0[vlen];
        LocalTensor<float> out2 = out1[vlen];
        LocalTensor<float> out3 = out2[vlen];

        LocalTensor<float> o0p = oBuf_.Get<float>();
        LocalTensor<float> o1p = o0p[vlen];
        LocalTensor<float> o2p = o1p[vlen];
        LocalTensor<float> o3p = o2p[vlen];

        LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();
        const uint32_t mSlot = TILE_MAX;  // 掩码每元素 1 字节（knn_query 先例 CHUNK*sizeof(uint8_t)），vlen≤TILE_MAX 故每槽 TILE_MAX 字节
        // CompareScalar count 须 64 元素对齐（kinectics 先例）；尾部掩码垃圾不被 Select(vlen) 消费，
        // compare 源过读上限 3*vlen+64 对齐 ≤ 4*TILE_MAX 恒在 delBuf_/oBuf_ 边界内
        const uint32_t cCnt = (vlen + 63U) & ~63U;
        LocalTensor<uint8_t> mDw2lo = mask[0 * mSlot];
        LocalTensor<uint8_t> mDw2hi = mask[1 * mSlot];
        LocalTensor<uint8_t> mDw3lo = mask[2 * mSlot];
        LocalTensor<uint8_t> mDw3hi = mask[3 * mSlot];
        LocalTensor<uint8_t> mCtrXlo = mask[4 * mSlot];
        LocalTensor<uint8_t> mCtrXhi = mask[5 * mSlot];
        LocalTensor<uint8_t> mCtrYlo = mask[6 * mSlot];
        LocalTensor<uint8_t> mCtrYhi = mask[7 * mSlot];
        LocalTensor<uint8_t> mClipLo = mask[8 * mSlot];
        LocalTensor<uint8_t> mClipHi = mask[9 * mSlot];

        // rois 梯度累加器清零（本 tile 跨类别累加，末尾一次写回）
        Duplicate(grx1, 0.0f, vlen);
        Duplicate(gry1, 0.0f, vlen);
        Duplicate(grx2, 0.0f, vlen);
        Duplicate(gry2, 0.0f, vlen);

        // rois 恒行主序 [N,4]：交织整载 + GatherMask mod-4 分离（同前向 LoadRows4，
        // 1 次 DataCopyPad 替 4 次通道 LoadVec，免桥接层 transpose）
        LoadRows4(roisGm_, x1, y1, x2, y2, base, len);

        Add(pxyx, x1, x2, vlen);
        Muls(pxyx, pxyx, 0.5f, vlen);
        Add(pxyy, y1, y2, vlen);
        Muls(pxyy, pxyy, 0.5f, vlen);
        Sub(pwhw, x2, x1, vlen);
        Sub(pwhh, y2, y1, vlen);

        // 行主序 deltas/grad_out：tile 级各一次交织整载（id1 事件对），cl 循环纯 V 提取
        LocalTensor<float> deltaIntlv = deltaIntlvBuf_.Get<float>();
        LocalTensor<float> gradIntlv = gradIntlvBuf_.Get<float>();
        if (deltasRowMajor_) {
            LoadIntlv(deltaIntlvBuf_, deltasGm_, base, len);
            LoadIntlv(gradIntlvBuf_, gradOutGm_, base, len);
        }

        for (uint32_t cl = 0; cl < c_; cl++) {
            if (deltasRowMajor_) {
                // 两段级联解交织（S=4 直接 mod-4；S>4 先列组提取再 mod-4），GM 0 读
                Gather4(deltaIntlv, d0, d1, d2, d3, cl, len);
                Gather4(gradIntlv, g0, g1, g2, g3, cl, len);
            } else {
                LoadVec(d0, deltasGm_, (cl * 4 + 0) * n_ + base, len);
                LoadVec(d1, deltasGm_, (cl * 4 + 1) * n_ + base, len);
                LoadVec(d2, deltasGm_, (cl * 4 + 2) * n_ + base, len);
                LoadVec(d3, deltasGm_, (cl * 4 + 3) * n_ + base, len);
                LoadVec(g0, gradOutGm_, (cl * 4 + 0) * n_ + base, len);
                LoadVec(g1, gradOutGm_, (cl * 4 + 1) * n_ + base, len);
                LoadVec(g2, gradOutGm_, (cl * 4 + 2) * n_ + base, len);
                LoadVec(g3, gradOutGm_, (cl * 4 + 3) * n_ + base, len);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
            }

            // denorm（就地标量算子安全）
            Muls(d0, d0, stds_[0], vlen); Adds(d0, d0, means_[0], vlen);
            Muls(d1, d1, stds_[1], vlen); Adds(d1, d1, means_[1], vlen);
            Muls(d2, d2, stds_[2], vlen); Adds(d2, d2, means_[2], vlen);
            Muls(d3, d3, stds_[3], vlen); Adds(d3, d3, means_[3], vlen);

            // dwh clamp 掩码（clamp 前比较）+ 就地 clamp
            if (addCtrClamp_) {
                CompareScalar(mDw2hi, d2, maxRatio_, CMPMODE::LE, cCnt);
                CompareScalar(mDw3hi, d3, maxRatio_, CMPMODE::LE, cCnt);
                Mins(d2, d2, maxRatio_, vlen);
                Mins(d3, d3, maxRatio_, vlen);
            } else {
                CompareScalar(mDw2lo, d2, -maxRatio_, CMPMODE::GE, cCnt);
                CompareScalar(mDw2hi, d2, maxRatio_, CMPMODE::LE, cCnt);
                CompareScalar(mDw3lo, d3, -maxRatio_, CMPMODE::GE, cCnt);
                CompareScalar(mDw3hi, d3, maxRatio_, CMPMODE::LE, cCnt);
                Maxs(d2, d2, -maxRatio_, vlen); Mins(d2, d2, maxRatio_, vlen);
                Maxs(d3, d3, -maxRatio_, vlen); Mins(d3, d3, maxRatio_, vlen);
            }

            // M = pwh*dxy；add_ctr 时掩码 + 就地 clamp
            Mul(Mx, pwhw, d0, vlen);
            Mul(My, pwhh, d1, vlen);
            if (addCtrClamp_) {
                CompareScalar(mCtrXlo, Mx, -ctrClamp_, CMPMODE::GE, cCnt);
                CompareScalar(mCtrXhi, Mx, ctrClamp_, CMPMODE::LE, cCnt);
                CompareScalar(mCtrYlo, My, -ctrClamp_, CMPMODE::GE, cCnt);
                CompareScalar(mCtrYhi, My, ctrClamp_, CMPMODE::LE, cCnt);
                Maxs(Mx, Mx, -ctrClamp_, vlen); Mins(Mx, Mx, ctrClamp_, vlen);
                Maxs(My, My, -ctrClamp_, vlen); Mins(My, My, ctrClamp_, vlen);
            }

            // 中心
            Add(gx, Mx, pxyx, vlen);
            Add(gy, My, pxyy, vlen);

            // exp 与半宽高 B
            Exp(E2, d2, vlen);
            Exp(E3, d3, vlen);
            Mul(Bx, E2, pwhw, vlen);
            Muls(Bx, Bx, 0.5f, vlen);
            Mul(By, E3, pwhh, vlen);
            Muls(By, By, 0.5f, vlen);

            // clip 前角点
            Sub(o0p, gx, Bx, vlen);
            Add(o2p, gx, Bx, vlen);
            Sub(o1p, gy, By, vlen);
            Add(o3p, gy, By, vlen);

            // clip_border straight-through 掩码（与 torch.clamp 反向一致：pre∈[0,max] 才回传）
            if (clipBorder_ && maxW_ > 0) {
                CompareScalar(mClipLo, o0p, 0.0f, CMPMODE::GE, cCnt);
                Select(g0, mClipLo, g0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipHi, o0p, static_cast<float>(maxW_), CMPMODE::LE, cCnt);
                Select(g0, mClipHi, g0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipLo, o2p, 0.0f, CMPMODE::GE, cCnt);
                Select(g2, mClipLo, g2, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipHi, o2p, static_cast<float>(maxW_), CMPMODE::LE, cCnt);
                Select(g2, mClipHi, g2, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            }
            if (clipBorder_ && maxH_ > 0) {
                CompareScalar(mClipLo, o1p, 0.0f, CMPMODE::GE, cCnt);
                Select(g1, mClipLo, g1, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipHi, o1p, static_cast<float>(maxH_), CMPMODE::LE, cCnt);
                Select(g1, mClipHi, g1, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipLo, o3p, 0.0f, CMPMODE::GE, cCnt);
                Select(g3, mClipLo, g3, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                CompareScalar(mClipHi, o3p, static_cast<float>(maxH_), CMPMODE::LE, cCnt);
                Select(g3, mClipHi, g3, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            }

            // dA / dB（A=中心，B=半宽高）
            Add(dAx, g0, g2, vlen);
            Sub(dBx, g2, g0, vlen);
            Add(dAy, g1, g3, vlen);
            Sub(dBy, g3, g1, vlen);

            // 中心梯度经 ctr clamp 掩码
            if (addCtrClamp_) {
                Select(dAxM, mCtrXlo, dAx, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                Select(dAxM, mCtrXhi, dAxM, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                Select(dAyM, mCtrYlo, dAy, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                Select(dAyM, mCtrYhi, dAyM, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            } else {
                Adds(dAxM, dAx, 0.0f, vlen);
                Adds(dAyM, dAy, 0.0f, vlen);
            }

            // grad_dx / grad_dy（经仿射 stds）
            Mul(out0, dAxM, pwhw, vlen);
            Muls(out0, out0, stds_[0], vlen);
            Mul(out1, dAyM, pwhh, vlen);
            Muls(out1, out1, stds_[1], vlen);

            // grad_w 的 M 分支：dAxM*dx（x 轴）、dAyM*dy（y 轴）
            Mul(tD2, dAxM, d0, vlen);
            Mul(tD3, dAyM, d1, vlen);

            // grad_dw（dB*Bx，经 dwh clamp 掩码 + stds2）
            Mul(tE2, dBx, Bx, vlen);
            if (addCtrClamp_) {
                Select(tE2, mDw2hi, tE2, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            } else {
                Select(tE2, mDw2lo, tE2, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                Select(tE2, mDw2hi, tE2, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            }
            Muls(out2, tE2, stds_[2], vlen);

            // grad_dh（dB*By，经 dwh clamp 掩码 + stds3）
            Mul(tE3, dBy, By, vlen);
            if (addCtrClamp_) {
                Select(tE3, mDw3hi, tE3, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            } else {
                Select(tE3, mDw3lo, tE3, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
                Select(tE3, mDw3hi, tE3, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vlen);
            }
            Muls(out3, tE3, stds_[3], vlen);

            // grad_w 的 B 分支：dB*0.5*E
            Muls(tE2, E2, 0.5f, vlen);
            Mul(tE2, tE2, dBx, vlen);
            Muls(tE3, E3, 0.5f, vlen);
            Mul(tE3, tE3, dBy, vlen);

            // 合流为 grad_w（pwh 梯度）
            Add(gradWx, tD2, tE2, vlen);
            Add(gradWy, tD3, tE3, vlen);

            // rois 梯度累加：grad_x1r=0.5*gx_grad - grad_w, grad_x2r=0.5*gx_grad + grad_w
            Muls(hpx, dAx, 0.5f, vlen);
            Muls(hpy, dAy, 0.5f, vlen);
            Sub(tF2, hpx, gradWx, vlen);
            Axpy(grx1, tF2, 1.0f, vlen);
            Add(tF2, hpx, gradWx, vlen);
            Axpy(grx2, tF2, 1.0f, vlen);
            Sub(tF2, hpy, gradWy, vlen);
            Axpy(gry1, tF2, 1.0f, vlen);
            Add(tF2, hpy, gradWy, vlen);
            Axpy(gry2, tF2, 1.0f, vlen);

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            StoreVec(gradDeltasGm_, (cl * 4 + 0) * nPad_ + base, out0, len);
            StoreVec(gradDeltasGm_, (cl * 4 + 1) * nPad_ + base, out1, len);
            StoreVec(gradDeltasGm_, (cl * 4 + 2) * nPad_ + base, out2, len);
            StoreVec(gradDeltasGm_, (cl * 4 + 3) * nPad_ + base, out3, len);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        // 尾 cl 后守卫：V 读尽 deltaIntlv/gradIntlv 两交织块 → 下 tile MTE2 才能重写
        // （行主序分支 MTE2 无其他事件对可托付，bev_pool_v3_grad 先例同款）
        if (deltasRowMajor_) {
            SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(1);
        }

        // rois 梯度累加器写回（跨类求和结果）
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        StoreVec(gradRoisGm_, 0 * nPad_ + base, grx1, len);
        StoreVec(gradRoisGm_, 1 * nPad_ + base, gry1, len);
        StoreVec(gradRoisGm_, 2 * nPad_ + base, grx2, len);
        StoreVec(gradRoisGm_, 3 * nPad_ + base, gry2, len);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
    }
};

extern "C" __global__ __aicore__ void ad_driving_delta2bbox_grad(GM_ADDR gradOut, GM_ADDR rois,
                                                                 GM_ADDR deltas, GM_ADDR gradDeltas,
                                                                 GM_ADDR gradRois, GM_ADDR workspace,
                                                                 GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelDelta2BBoxGrad op;
    op.Init(gradOut, rois, deltas, gradDeltas, gradRois, &tilingData);
    op.Process();
}
