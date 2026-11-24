/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Delta2BBox Kernel（rois 行主序直读 + deltas/output 通道主序，全程 dst!=src）：
 *   rois   : [N, 4]   行主序（上游 Faster R-CNN 天然布局，免上游 InplaceCopy_Transpose）
 *   deltas : deltas_row_major=1 时 [N, C*4] 行主序直通（免 transpose，c∈{1,2,4,8}，
 *            即 S=C*4 ∈ {4,8,16,32}——OD-120 每调用 keep 须 8 倍数，S=64 列组 keep=4
 *            违规不入白名单；其余 C 由 csrc 归一 transpose 走通道主序老路径）；
 *            deltas_row_major=0 时 [C*4, N] 通道主序。
 *   output : [C*4, N] 通道主序
 * rois/行主序 deltas 通道向量不 GM 连续：MTE2 整载交织块（S*len 连续）+ V 管线 GatherMask
 * 解交织（实证路线，见 LoadRows4 注释）：rois 用 intlvBuf_/id0 事件对 mod-4 分离；
 * 行主序 deltas 用 deltaIntlvBuf_/id1 事件对（tile 级一次载入，cl 循环内两段级联：
 * S=4 直接 mod-4 分离；S>4 先列组位图提取 [len,4] 子块（keep=(64/S)*4）再 mod-4 分离，
 * 尾 cl 后 V_MTE2 守卫）；通道主序 deltas/output 仍逐通道连续 DataCopyPad。
 * 计算所有二元向量算子 dst!=src，避免 Exp/Mul/Add/Sub 就地别名的未定义行为。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

constexpr uint32_t TILE_MAX = 1024;

class KernelDelta2BBox {
public:
    __aicore__ inline KernelDelta2BBox() {}

    __aicore__ inline void Init(GM_ADDR rois, GM_ADDR deltas, GM_ADDR output,
                                Delta2BBoxTilingData* tiling)
    {
        n_ = tiling->n;
        // [精度 fix] 输出行距 = align8(n)，与 csrc out_cm [cols,nPad] 及 host
        // InferShape 契约一致（host 故意不进 tiling，kernel 本地推导零耦合）。
        nPad_ = (n_ + 7) / 8 * 8;
        c_ = tiling->c;
        S_ = c_ * 4;
        deltasRowMajor_ = (tiling->deltas_row_major != 0);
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

        roisGm_.SetGlobalBuffer((__gm__ float*)rois);
        deltasGm_.SetGlobalBuffer((__gm__ float*)deltas);
        outGm_.SetGlobalBuffer((__gm__ float*)output);

        const uint32_t per = TILE_MAX * sizeof(float);
        pipe.InitBuffer(roisBuf_, 4 * per);
        pipe.InitBuffer(delBuf_, 4 * per);
        pipe.InitBuffer(pxyBuf_, 4 * per);
        pipe.InitBuffer(tmpBuf_, 4 * per);
        pipe.InitBuffer(outBuf_, 4 * per);
        pipe.InitBuffer(intlvBuf_, 4 * per);              // rois 行主序交织载入块 [x1,y1,x2,y2]*len
        pipe.InitBuffer(deltaIntlvBuf_, 4 * per);        // 行主序 deltas 交织载入块 [len, S]（独立 id1 事件对）
        pipe.InitBuffer(subBuf_, 4 * per);               // Stage1 列组提取子块 [len, 4]（S>4 级联中转）
        // GatherMask mode2 位图：rois mod-4 16 word（4 相位 × 满窗/尾窗 × 2）+ 行主序 deltas
        // 列组 4*c word（c_max=8 → 满窗/尾窗 × 2）→ 16+32=48 word。
        pipe.InitBuffer(maskBuf_, 48 * sizeof(uint32_t));

        // 核级一次构造 GatherMask 位图（S SetValue；S→V 可见性靠尾部 PipeBarrier，
        // 先例 attention_step1_v2.cpp BuildGatherMask）：
        // - mod-4 相位满窗掩码：窗基址（rep*64）与 word 基址（+wi*32）均 %4==0，
        //   故每 word 位图恒 0x11111111<<j（bit b ∈ j 相位），跨窗跨 word 不变。
        // - 尾窗掩码：尾 tile 4*tailLen 元素尾窗的超界 keep 位清零，保证各通道
        //   dst 恰收 len 元素（不清零会把 UB pad 区垃圾 pack 进通道段尾溢出）。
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
        // 行主序 deltas 列组位图（槽位 16 起，每 cl 4 word：满窗 m0/m1 + 尾窗 m0/m1）：
        // OD-120 GatherMask dst 落点必须恒 32B 对齐（query_and_group opt3 实证）→ 每调用
        // keep=popcount 必须 8 的倍数（dot_prod_v3_grad "kept=8 倍数合法域"二分实证）。
        // 逐相位提取 keep=64/S（S=16→4、S=32→2）违规；改为两段级联：
        //   Stage1 列组提取：每窗选 4 连列 bit r*S+4k+j'（keep=(64/S)*4∈{16,8}）→ [len,4] 交织子块；
        //   Stage2 mod-4 分离：子块与 rois [len,4] 同构，复用槽位 0-15 位图分离 d0..d3。
        // S=4（C=1）Stage1 退化为全选，直接走 Stage2=上轮已验证路径；S=64（keep=4 违规）
        // 不进直通白名单（host 判型 c∈{1,2,4,8}），走 csrc transpose 老路径。
        if (deltasRowMajor_ && S_ > 4) {
            const uint32_t tailTotalD = tailLen * S_;
            const uint32_t rMax = 64 / S_;
            for (uint32_t k = 0; k < c_; k++) {
                uint32_t m[2] = {0, 0};
                for (uint32_t r = 0; r < rMax; r++) {
                    for (uint32_t jj = 0; jj < 4; jj++) {
                        const uint32_t q = r * S_ + k * 4 + jj;
                        m[q / 32] |= (1u << (q % 32));
                    }
                }
                mask.SetValue(16 + k * 4 + 0, m[0]);
                mask.SetValue(16 + k * 4 + 1, m[1]);
                for (uint32_t wi = 0; wi < 2; wi++) {
                    const uint32_t bitLo = (tailTotalD / 64) * 64 + wi * 32;
                    const uint32_t remain = (tailTotalD > bitLo) ? (tailTotalD - bitLo) : 0;
                    const uint32_t keep = (remain >= 32) ? 0xFFFFFFFFu : ((1u << remain) - 1u);
                    mask.SetValue(16 + k * 4 + 2 + wi, m[wi] & keep);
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
    GlobalTensor<float> roisGm_, deltasGm_, outGm_;
    TPipe pipe;
    TBuf<TPosition::VECCALC> roisBuf_, delBuf_, pxyBuf_, tmpBuf_, outBuf_;
    TBuf<TPosition::VECCALC> intlvBuf_, deltaIntlvBuf_, subBuf_, maskBuf_;

    uint32_t n_, nPad_, c_, S_, usedCoreNum_, blockRows_, lastRows_, tileRows_;
    uint32_t rows_, rowStart_;
    bool deltasRowMajor_;
    float means_[4], stds_[4], maxRatio_, ctrClamp_;
    uint32_t maxH_, maxW_;
    bool clipBorder_, addCtrClamp_;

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

    // [实证路线] 行主序 [rows,4] 交织整载 + GatherMask mod-4 位图解交织出 4 通道平面。
    // 不能用 2D DataCopyPad（blockCount=len, blockLen=4B, srcStride=16B）随路解交织：
    // 本栈 Ascend910_9382/CANN 9.0.0 系子-32B blockLen 的 2D srcStride 不生效，每 lane 收
    // block0（query_and_group.cpp T4 取证实锤，faults.md F1）。故走 1D 连续交织载入 +
    // V 管线 GatherMask mode2（仓内上板先例 dot_prod_with_idx_grad.cpp GatherTJ:251-263 /
    // attention_step1_v2.cpp opt3:202-205：64 元素窗、2-word 位图、GatherMaskParams(1,1,8,0)、
    // 单 rep 手动循环规避多 rep dst 非 32B 对齐 507035 陷阱；dst 偏移累加 rsvdCnt）。
    // 满窗用核级常量相位掩码 mask[j*2]，尾窗（4*len 超 64 整除）用清零掩码 mask[8+j*2]。
    // src 每 rep 基址 intlv[w*64]（256B 对齐）；intlv 尾部 pad 区读不写 dst（掩码已清零）。
    // 尾部 V_MTE2 事件对（bev_pool_v3_grad.cpp:266 同款）：GatherMask 读 intlv 完成 →
    // 才允许下一次 MTE2 重写 intlv（rois 载入与 C=1 deltas 载入复用同一 intlv 缓冲，
    // 跨 tile 复用则由 cl 循环尾部 V_MTE3 等待传递覆盖）。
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

        LocalTensor<float> dsts[4] = {x1, y1, x2, y2};
        LocalTensor<uint32_t> mask = maskBuf_.Get<uint32_t>();
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t dstOff = 0;
            for (uint32_t w = 0; w * 64 < total; w++) {
                const bool full = ((w + 1) * 64 <= total);
                uint64_t rsvdCnt = 0;
                GatherMask(dsts[j][dstOff], intlv[w * 64], (full ? mask[j * 2] : mask[8 + j * 2]),
                           false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
                dstOff += static_cast<uint32_t>(rsvdCnt);
            }
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);   // V(intlv 读) 完成后 MTE2 才能重写 intlv（rois 专用 id0）
    }

    // [mod-4 分离原语] [rows,4] 交织 UB 块 → 4 通道平面（LoadRows4 内层提取段，供
    // Stage2 复用：deltaIntlv S=4 直取 / sub 子块同构分离共用同一位图与窗口纪律）。
    __aicore__ inline void Separate4(LocalTensor<float>& src, LocalTensor<float> x1,
                                     LocalTensor<float>& y1, LocalTensor<float>& x2,
                                     LocalTensor<float>& y2, uint32_t len)
    {
        const uint32_t total = len * 4;
        LocalTensor<float> dsts[4] = {x1, y1, x2, y2};
        LocalTensor<uint32_t> mask = maskBuf_.Get<uint32_t>();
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

    // [行主序 deltas 载入] tile 级一次载入 [len, S] 交织块到 deltaIntlv（id1 事件对，
    // 与 rois 的 intlv/id0 完全独立）。cl 循环内 Gather4 只做 V 相位提取，GM 仅读 1 次。
    __aicore__ inline void LoadInterleaved(GlobalTensor<float>& gm, uint32_t base, uint32_t len)
    {
        const uint32_t total = len * S_;
        LocalTensor<float> intlv = deltaIntlvBuf_.Get<float>();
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
        WaitFlag<HardEvent::MTE2_V>(1);   // MTE2(deltas 交织块) 就绪后 V 才能读
    }

    // [行主序 deltas 解交织] 两段级联（OD-120：每调用 keep 必须 8 的倍数）：
    //   S=4：deltaIntlv 即 [len,4] 交织，直接 Separate4（上轮 C=1 实证路径）。
    //   S>4：Stage1 列组位图提取 k 通道组 4 连列 → sub [len,4]（keep=(64/S)*4∈{16,8}，
    //     dst 落点 64B/32B 对齐推进）；Stage2 Separate4 分离 sub → d0..d3（keep=16/窗）。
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
        LocalTensor<uint32_t> mask = maskBuf_.Get<uint32_t>();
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
        uint32_t vlen = ((len + 7) / 8) * 8;
        uint32_t base = rowStart_ + off;

        // rois 4 通道
        LocalTensor<float> x1 = roisBuf_.Get<float>();
        LocalTensor<float> y1 = x1[vlen];
        LocalTensor<float> x2 = y1[vlen];
        LocalTensor<float> y2 = x2[vlen];

        // deltas 4 通道（denorm/clamp 后就地，Muls/Adds/Maxs/Mins 支持 in-place）
        LocalTensor<float> d0 = delBuf_.Get<float>();
        LocalTensor<float> d1 = d0[vlen];
        LocalTensor<float> d2 = d1[vlen];
        LocalTensor<float> d3 = d2[vlen];

        // 中间量
        LocalTensor<float> pxyx = pxyBuf_.Get<float>();
        LocalTensor<float> pxyy = pxyx[vlen];
        LocalTensor<float> pwhw = pxyy[vlen];
        LocalTensor<float> pwhh = pwhw[vlen];

        LocalTensor<float> ta = tmpBuf_.Get<float>();
        LocalTensor<float> tb = ta[vlen];
        LocalTensor<float> tc = tb[vlen];
        LocalTensor<float> td = tc[vlen];

        // 输出 4 通道
        LocalTensor<float> o0 = outBuf_.Get<float>();
        LocalTensor<float> o1 = o0[vlen];
        LocalTensor<float> o2 = o1[vlen];
        LocalTensor<float> o3 = o2[vlen];

        LoadRows4(roisGm_, x1, y1, x2, y2, base, len); // 行主序交织 → GatherMask 解交织

        Add(pxyx, x1, x2, vlen);
        Muls(pxyx, pxyx, 0.5f, vlen);
        Add(pxyy, y1, y2, vlen);
        Muls(pxyy, pxyy, 0.5f, vlen);
        Sub(pwhw, x2, x1, vlen);
        Sub(pwhh, y2, y1, vlen);

        // 行主序 deltas：tile 级一次载入交织块，cl 循环只做 V 相位提取（c=1 是 S=4 特例）
        if (deltasRowMajor_) {
            LoadInterleaved(deltasGm_, base, len);
        }
        LocalTensor<float> deltaIntlv = deltaIntlvBuf_.Get<float>();

        for (uint32_t cl = 0; cl < c_; cl++) {
            if (deltasRowMajor_) {
                Gather4(deltaIntlv, d0, d1, d2, d3, cl, len);
            } else {
                // 通道主序 deltas [C*4,N]（csrc 已转置/方阵归一），沿用连续向量载入
                LoadVec(d0, deltasGm_, (cl * 4 + 0) * n_ + base, len);
                LoadVec(d1, deltasGm_, (cl * 4 + 1) * n_ + base, len);
                LoadVec(d2, deltasGm_, (cl * 4 + 2) * n_ + base, len);
                LoadVec(d3, deltasGm_, (cl * 4 + 3) * n_ + base, len);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);   // MTE2(deltas) 就绪
            }

            // denorm = deltas*stds + means（Muls/Adds 就地安全）
            Muls(d0, d0, stds_[0], vlen); Adds(d0, d0, means_[0], vlen);
            Muls(d1, d1, stds_[1], vlen); Adds(d1, d1, means_[1], vlen);
            Muls(d2, d2, stds_[2], vlen); Adds(d2, d2, means_[2], vlen);
            Muls(d3, d3, stds_[3], vlen); Adds(d3, d3, means_[3], vlen);

            // dw/dh clamp：对齐 mmdet golden——add_ctr_clamp 时仅 clamp 上界
            // （torch.clamp(dwh, max=max_ratio) 无 min），否则双向 clamp。
            if (addCtrClamp_) {
                Mins(d2, d2, maxRatio_, vlen);
                Mins(d3, d3, maxRatio_, vlen);
            } else {
                Maxs(d2, d2, -maxRatio_, vlen); Mins(d2, d2, maxRatio_, vlen);
                Maxs(d3, d3, -maxRatio_, vlen); Mins(d3, d3, maxRatio_, vlen);
            }

            // dxy_wh = pwh * dxy
            Mul(ta, pwhw, d0, vlen);
            Mul(tb, pwhh, d1, vlen);
            if (addCtrClamp_) {
                Maxs(ta, ta, -ctrClamp_, vlen); Mins(ta, ta, ctrClamp_, vlen);
                Maxs(tb, tb, -ctrClamp_, vlen); Mins(tb, tb, ctrClamp_, vlen);
            }

            // gx/gy
            Add(tc, ta, pxyx, vlen);
            Add(ta, tb, pxyy, vlen);

            // gw/gh
            Exp(td, d2, vlen);
            Mul(d2, td, pwhw, vlen);
            Exp(td, d3, vlen);
            Mul(d3, td, pwhh, vlen);

            // x1 = gx - gw*0.5 ; x2 = gx + gw*0.5
            Muls(td, d2, 0.5f, vlen);
            Sub(o0, tc, td, vlen);
            Add(o2, tc, td, vlen);
            // y1 = gy - gh*0.5 ; y2 = gy + gh*0.5
            Muls(td, d3, 0.5f, vlen);
            Sub(o1, ta, td, vlen);
            Add(o3, ta, td, vlen);

            if (clipBorder_ && maxW_ > 0) {
                Maxs(o0, o0, 0.0f, vlen); Mins(o0, o0, static_cast<float>(maxW_), vlen);
                Maxs(o2, o2, 0.0f, vlen); Mins(o2, o2, static_cast<float>(maxW_), vlen);
            }
            if (clipBorder_ && maxH_ > 0) {
                Maxs(o1, o1, 0.0f, vlen); Mins(o1, o1, static_cast<float>(maxH_), vlen);
                Maxs(o3, o3, 0.0f, vlen); Mins(o3, o3, static_cast<float>(maxH_), vlen);
            }

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);   // V 算完 MTE3 才能存

            // [精度 fix] 输出行距必须用 nPad_（输出张量是 [cols, nPad] 布局）而非 n_：
            // N%8!=0 时用 n_ 会导致通道 k 整体错位 k*(nPad-n) 行 + 跨通道污染 +
            // 尾部读未初始化内存；改用 nPad_ 后尾核 32B 多写事务正好落本通道
            // [n, nPad) pad 区（桥接层 narrow 丢弃），不再覆盖下一通道头部。
            StoreVec(outGm_, (cl * 4 + 0) * nPad_ + base, o0, len); // x1
            StoreVec(outGm_, (cl * 4 + 1) * nPad_ + base, o1, len); // y1
            StoreVec(outGm_, (cl * 4 + 2) * nPad_ + base, o2, len); // x2
            StoreVec(outGm_, (cl * 4 + 3) * nPad_ + base, o3, len); // y2
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0); // MTE3 存完，buffer 才允许下轮复用
        }

        if (deltasRowMajor_) {
            SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(1);   // 全 cl gather 完成后，下一 tile 的 MTE2 才能重写 deltaIntlv
        }
    }
};

extern "C" __global__ __aicore__ void ad_driving_delta2bbox(GM_ADDR rois, GM_ADDR deltas,
                                                            GM_ADDR output, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelDelta2BBox op;
    op.Init(rois, deltas, output, &tilingData);
    op.Process();
}
