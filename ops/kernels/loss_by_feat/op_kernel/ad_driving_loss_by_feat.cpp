/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * loss_by_feat v1 - DEVICE kernel, vector-only data plane.
 *
 * HARD INVARIANT: the data plane uses SIMD vector APIs only.
 *   - no LocalTensor/GlobalTensor GetValue / SetValue
 *   - no Duplicate            (constants are built with Muls(src,0)+Adds)
 *   - no PipeBarrier<PIPE_ALL>(cross-pipe order via SetFlag/WaitFlag<HardEvent>)
 *   - per-GT runtime scalars arrive wrapper-packed in 8 identical lanes and are
 *     broadcast with Brcb (no scalar read-back).
 *
 * Emitted (all dense, static shapes):
 *   cost[B,G,Np]      cls + 3*(-ln(iou+eps)) + infCost*(1-both) + infPad*(1-valid)
 *   iou [B,G,Np]      pairwise IoU
 *   ign_mask[B,Np]    1.0 inside an ignore box/centre box
 *   argmin_gt[B,Np]   gt of min cost over ALL gts (reference conflict rule)
 *   argmin_iou[B,Np]  iou of that argmin
 *
 * Top-k / dynk / finalisation runs on these matrices in the framework: element
 * selection needs data-dependent gather, which has no SIMD primitive.
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kAlign = 8;         // 32B / sizeof(float)
constexpr uint32_t kConsts = 8;        // 8 constants per gt/ignore row
// One constant occupies kAlign DataBlocks (= kAlign*kAlign floats) so a single
// Brcb call can fill kAlign*64 lanes: Brcb writes one 32B block per source
// element and walks the source once per repeat (see the Brcb pseudocode).
constexpr uint32_t kConstLanes = kAlign * kAlign;                  // 64 floats
constexpr uint32_t kConstBytes = kConsts * kConstLanes * sizeof(float); // 2KB
constexpr float kStepGain = 1.0e38f;   // exact 0/1 step for normal positives
constexpr float kBigInit = 1.0e30f;

// PITFALL (cost us the whole mask/argmin plane on board): `Mins`/`Maxs` are the
// *scalar* forms. Their 4-arg overload also accepts two full LocalTensors, but
// arch35 forwards it to MinsImpl<..., BinaryConfig::scalarTensorIndex> whose
// default is 1, i.e. the third operand is treated as a "scalar tensor" and only
// src1[0] is broadcast. `Mins(dst, a, b, n)` with a full `b` therefore computes
// min(a, b[0]) lane-by-lane -- no compile error, silently wrong for every lane
// whose b[i] < b[0]. Element-wise min/max of two tensors must use
// `Min`/`Max`, never `Mins`/`Maxs`.
} // namespace

class LossByFeatV1Kernel {
  public:
    __aicore__ inline LossByFeatV1Kernel() = default;

    __aicore__ inline void Init(GM_ADDR cls, GM_ADDR obj, GM_ADDR dx, GM_ADDR dy, GM_ADDR dw, GM_ADDR dh,
        GM_ADDR px, GM_ADDR py, GM_ADDR sw, GM_ADDR sh, GM_ADDR gtConst, GM_ADDR ignConst,
        GM_ADDR cost, GM_ADDR iou, GM_ADDR ignMask, GM_ADDR validMask,
        GM_ADDR argGt, GM_ADDR argIou, GM_ADDR tiling) {
        GET_TILING_DATA(tilingData, tiling);
        batch = tilingData.batch;
        numPriors = tilingData.numPriors;
        maxGt = tilingData.maxGt;
        maxIgn = tilingData.maxIgn;
        pcChunk = tilingData.pcChunk;
        nChunks = tilingData.nChunks;
        infCost = tilingData.infCost;
        iouEps = tilingData.iouEps;
        centerRadius = tilingData.centerRadius;
        clsWeight = tilingData.clsWeight;
        iouWeight = tilingData.iouWeight;
        logClamp = tilingData.logClamp;
        infPad = tilingData.infPad;

        const int64_t total = static_cast<int64_t>(batch) * numPriors;
        clsGm.SetGlobalBuffer((__gm__ float *)cls, total);
        objGm.SetGlobalBuffer((__gm__ float *)obj, total);
        dxGm.SetGlobalBuffer((__gm__ float *)dx, total);
        dyGm.SetGlobalBuffer((__gm__ float *)dy, total);
        dwGm.SetGlobalBuffer((__gm__ float *)dw, total);
        dhGm.SetGlobalBuffer((__gm__ float *)dh, total);
        // Prior geometry is shared by every image: one [Np] copy, not [B, Np].
        pxGm.SetGlobalBuffer((__gm__ float *)px, numPriors);
        pyGm.SetGlobalBuffer((__gm__ float *)py, numPriors);
        swGm.SetGlobalBuffer((__gm__ float *)sw, numPriors);
        shGm.SetGlobalBuffer((__gm__ float *)sh, numPriors);
        gtConstGm.SetGlobalBuffer((__gm__ float *)gtConst,
            static_cast<int64_t>(batch) * maxGt * kConsts * kAlign);
        ignConstGm.SetGlobalBuffer((__gm__ float *)ignConst,
            static_cast<int64_t>(batch) * maxIgn * kConsts * kAlign);
        const int64_t rows = static_cast<int64_t>(batch) * maxGt * numPriors;
        costGm.SetGlobalBuffer((__gm__ float *)cost, rows);
        iouGm.SetGlobalBuffer((__gm__ float *)iou, rows);
        ignMaskGm.SetGlobalBuffer((__gm__ float *)ignMask, total);
        validMaskGm.SetGlobalBuffer((__gm__ float *)validMask, total);
        argGtGm.SetGlobalBuffer((__gm__ float *)argGt, total);
        argIouGm.SetGlobalBuffer((__gm__ float *)argIou, total);

        const uint32_t bytes = pcChunk * sizeof(float);
        // Brcb writes kAlign destination blocks (kAlign*kAlign floats) per
        // repeat, and with dstBlkRepStride=1 those blocks overlap, so the
        // touched span is (rep-1)*kAlign + kAlign*kAlign elements -- up to
        // kAlign times the repeat count. Size the broadcast tiles for the worst
        // case so a chunk-sized tile can never be overrun into the next buffer.
        const uint32_t bcastBytes = (pcChunk + kAlign * kAlign) * sizeof(float);
        pipe.InitBuffer(tbCls, bytes);
        pipe.InitBuffer(tbObj, bytes);
        pipe.InitBuffer(tbDx, bytes);
        pipe.InitBuffer(tbDy, bytes);
        pipe.InitBuffer(tbDw, bytes);
        pipe.InitBuffer(tbDh, bytes);
        pipe.InitBuffer(tbPx, bytes);
        pipe.InitBuffer(tbPy, bytes);
        pipe.InitBuffer(tbSw, bytes);
        pipe.InitBuffer(tbSh, bytes);
        pipe.InitBuffer(tbCx, bytes);
        pipe.InitBuffer(tbCcx, bytes);
        pipe.InitBuffer(tbCcy, bytes);
        pipe.InitBuffer(tbCy, bytes);
        pipe.InitBuffer(tbHw, bytes);
        pipe.InitBuffer(tbHh, bytes);
        pipe.InitBuffer(tbX1, bytes);
        pipe.InitBuffer(tbY1, bytes);
        pipe.InitBuffer(tbX2, bytes);
        pipe.InitBuffer(tbY2, bytes);
        pipe.InitBuffer(tbArea, bytes);
        pipe.InitBuffer(tbRsW, bytes);
        pipe.InitBuffer(tbRsH, bytes);
        pipe.InitBuffer(tbClsCost, bytes);
        pipe.InitBuffer(tbIgnAcc, bytes);
        pipe.InitBuffer(tbValidAcc, bytes);
        pipe.InitBuffer(tbIou, bytes);
        pipe.InitBuffer(tbCost, bytes);
        pipe.InitBuffer(tbT1, bytes);
        pipe.InitBuffer(tbT2, bytes);
        pipe.InitBuffer(tbT3, bytes);
        pipe.InitBuffer(tbT4, bytes);
        pipe.InitBuffer(tbSelCost, bytes);
        pipe.InitBuffer(tbSelG, bytes);
        pipe.InitBuffer(tbSelIou, bytes);
        for (uint32_t k = 0; k < kConsts; ++k) {
            pipe.InitBuffer(tbBc[k], bcastBytes);
        }
        pipe.InitBuffer(tbConst, kConstBytes);
    }

    __aicore__ inline void Process() {
        if (pcChunk == 0 || nChunks == 0) {
            return;
        }
        const uint32_t block = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        if (blockNum == 0) {
            return;
        }
        const uint32_t units = batch * nChunks;
        for (uint32_t unit = block; unit < units; unit += blockNum) {
            ProcessUnit(unit / nChunks, unit % nChunks);
        }
    }

  private:
    __aicore__ inline void Step01(const LocalTensor<float> &dst, const LocalTensor<float> &src,
        const LocalTensor<float> &tmp, uint32_t n) {
        Maxs(tmp, src, 0.0f, n);
        Muls(tmp, tmp, kStepGain, n);
        Mins(dst, tmp, 1.0f, n);
    }

    __aicore__ inline void SyncMte2ToV() {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(e);
        WaitFlag<HardEvent::MTE2_V>(e);
    }

    __aicore__ inline void SyncVToMte3() {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(e);
        WaitFlag<HardEvent::V_MTE3>(e);
    }

    __aicore__ inline void SyncMte3ToV() {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(e);
        WaitFlag<HardEvent::MTE3_V>(e);
    }

    __aicore__ inline void SyncVToMte2() {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(e);
        WaitFlag<HardEvent::V_MTE2>(e);
    }

    __aicore__ inline void LoadConsts(GlobalTensor<float> gm, int64_t row) {
        LocalTensor<float> cst = tbConst.Get<float>();
        DataCopyPadParams pad{false, 0, 0, 0};
        DataCopyParams cp{1, static_cast<uint16_t>(kConstBytes), 0, 0};
        DataCopyPad(cst, gm[row * (kConsts * kConstLanes)], cp, pad);
    }

    // Broadcast constant k (one scalar per gt) to all `cur` lanes.
    //
    // Brcb semantics (authoritative pseudocode):
    //   for i in range(repeat): for j in range(8):
    //       dst_block(i*dstRepStride + j*dstBlkStride) = src[i*8 + j]
    // i.e. one *source element* fills one 32B DataBlock, and the source advances
    // by 8 elements per repeat. So the source must hold kAlign*kAlign copies of
    // the same scalar (that is how tbConst is packed), and consecutive repeats
    // must be laid out contiguously: dstBlkStride=1, dstRepStride=kAlign.
    // One call therefore fills kAlign*kAlign = 64 lanes per constant slot, and
    // up to kAlign repeats => 512 lanes in a single instruction.
    __aicore__ inline void BcastConsts(uint32_t cur) {
        LocalTensor<float> cst = tbConst.Get<float>();
        BrcbRepeatParams bp(1, kAlign);              // dstBlkStride=1, dstRepStride=8
        for (uint32_t k = 0; k < kConsts; ++k) {
            LocalTensor<float> dst = tbBc[k].Get<float>();
            const LocalTensor<float> src = cst[k * kConstLanes];
            uint32_t off = 0;
            while (off < cur) {
                uint32_t reps = (cur - off + kConstLanes - 1) / kConstLanes;
                if (reps > kAlign) {
                    reps = kAlign;                   // src has 8*8 elements -> at most 8 repeats
                }
                Brcb(dst[off], src, static_cast<uint8_t>(reps), bp);
                off += reps * kConstLanes;
            }
        }
    }

    __aicore__ inline void ProcessUnit(uint32_t img, uint32_t chunk) {
        const uint32_t off = chunk * pcChunk;
        const uint32_t cur = (off + pcChunk <= numPriors) ? pcChunk : (numPriors - off);
        const int64_t base = static_cast<int64_t>(img) * numPriors + off;
        const uint16_t nBytes = static_cast<uint16_t>(cur * sizeof(float));
        DataCopyParams cp{1, nBytes, 0, 0};
        DataCopyPadParams pad{false, 0, 0, 0};

        // previous unit's vector reads / MTE3 writes must be drained
        SyncVToMte2();
        SyncMte3ToV();

        DataCopyPad(tbCls.Get<float>(), clsGm[base], cp, pad);
        DataCopyPad(tbObj.Get<float>(), objGm[base], cp, pad);
        DataCopyPad(tbDx.Get<float>(), dxGm[base], cp, pad);
        DataCopyPad(tbDy.Get<float>(), dyGm[base], cp, pad);
        DataCopyPad(tbDw.Get<float>(), dwGm[base], cp, pad);
        DataCopyPad(tbDh.Get<float>(), dhGm[base], cp, pad);
        DataCopyPad(tbPx.Get<float>(), pxGm[off], cp, pad);
        DataCopyPad(tbPy.Get<float>(), pyGm[off], cp, pad);
        DataCopyPad(tbSw.Get<float>(), swGm[off], cp, pad);
        DataCopyPad(tbSh.Get<float>(), shGm[off], cp, pad);
        SyncMte2ToV();

        LocalTensor<float> clsV = tbCls.Get<float>();
        LocalTensor<float> objV = tbObj.Get<float>();
        LocalTensor<float> dxV = tbDx.Get<float>();
        LocalTensor<float> dyV = tbDy.Get<float>();
        LocalTensor<float> dwV = tbDw.Get<float>();
        LocalTensor<float> dhV = tbDh.Get<float>();
        LocalTensor<float> pxV = tbPx.Get<float>();
        LocalTensor<float> pyV = tbPy.Get<float>();
        LocalTensor<float> swV = tbSw.Get<float>();
        LocalTensor<float> shV = tbSh.Get<float>();
        LocalTensor<float> cx = tbCx.Get<float>();
        LocalTensor<float> ccx = tbCcx.Get<float>();
        LocalTensor<float> ccy = tbCcy.Get<float>();
        LocalTensor<float> cy = tbCy.Get<float>();
        LocalTensor<float> hw = tbHw.Get<float>();
        LocalTensor<float> hh = tbHh.Get<float>();
        LocalTensor<float> x1 = tbX1.Get<float>();
        LocalTensor<float> y1 = tbY1.Get<float>();
        LocalTensor<float> x2 = tbX2.Get<float>();
        LocalTensor<float> y2 = tbY2.Get<float>();
        LocalTensor<float> area = tbArea.Get<float>();
        LocalTensor<float> rsW = tbRsW.Get<float>();
        LocalTensor<float> rsH = tbRsH.Get<float>();
        LocalTensor<float> clsCost = tbClsCost.Get<float>();
        LocalTensor<float> t1 = tbT1.Get<float>();
        LocalTensor<float> t2 = tbT2.Get<float>();
        LocalTensor<float> t3 = tbT3.Get<float>();
        LocalTensor<float> t4 = tbT4.Get<float>();

        // ---- decode geometry (per prior, once per chunk)
        Mul(cx, dxV, swV, cur);
        Add(cx, cx, pxV, cur);
        Mul(cy, dyV, shV, cur);
        Add(cy, cy, pyV, cur);
        Exp(t1, dwV, cur);
        Mul(hw, t1, swV, cur);            // bw
        Exp(t1, dhV, cur);
        Mul(hh, t1, shV, cur);            // bh
        Mul(area, hw, hh, cur);           // prior area
        Muls(t2, hw, 0.5f, cur);
        Sub(x1, cx, t2, cur);
        Add(x2, cx, t2, cur);
        Muls(t3, hh, 0.5f, cur);
        Sub(y1, cy, t3, cur);
        Add(y2, cy, t3, cur);
        Muls(rsW, swV, centerRadius, cur);
        Muls(rsH, shV, centerRadius, cur);
        // prior GRID centre (offset=0 -> px + 0.5*sw). This - not the decoded
        // box centre - is what in_gt / in_centre are tested against.
        Muls(t1, swV, 0.5f, cur); Add(ccx, pxV, t1, cur);
        Muls(t1, shV, 0.5f, cur); Add(ccy, pyV, t1, cur);

        // ---- cls cost: c = -max(ln(sqrt(sigmoid(cls)*sigmoid(obj))), -100)
        Muls(t3, clsV, 0.0f, cur);
        Adds(t4, t3, 1.0f, cur);          // ones
        Muls(t1, clsV, -1.0f, cur);
        Exp(t1, t1, cur);
        Adds(t1, t1, 1.0f, cur);
        Div(t1, t4, t1, cur);             // sigmoid(cls)
        Muls(t2, objV, -1.0f, cur);
        Exp(t2, t2, cur);
        Adds(t2, t2, 1.0f, cur);
        Div(t2, t4, t2, cur);             // sigmoid(obj)
        Mul(t1, t1, t2, cur);
        Sqrt(t1, t1, cur);
        Ln(t1, t1, cur);
        Maxs(t1, t1, logClamp, cur);
        Muls(clsCost, t1, -1.0f, cur);

        // ---- ignore mask = OR_i (in_gt | in_centre) * valid
        LocalTensor<float> ignAcc = tbIgnAcc.Get<float>();
        LocalTensor<float> validAcc = tbValidAcc.Get<float>();
        Muls(ignAcc, clsV, 0.0f, cur);
        Muls(validAcc, clsV, 0.0f, cur);
        for (uint32_t i = 0; i < maxIgn; ++i) {
            SyncVToMte2();   // previous Brcb reads of tbConst must be done
            LoadConsts(ignConstGm, static_cast<int64_t>(img) * maxIgn + i);
            SyncMte2ToV();
            BcastConsts(cur);
            LocalTensor<float> bx1 = tbBc[0].Get<float>();
            LocalTensor<float> by1 = tbBc[1].Get<float>();
            LocalTensor<float> bx2 = tbBc[2].Get<float>();
            LocalTensor<float> by2 = tbBc[3].Get<float>();
            LocalTensor<float> bcx = tbBc[4].Get<float>();
            LocalTensor<float> bcy = tbBc[5].Get<float>();
            LocalTensor<float> bvalid = tbBc[6].Get<float>();
            Sub(t1, ccx, bx1, cur);
            Sub(t2, bx2, ccx, cur);
            Min(t1, t1, t2, cur);
            Sub(t2, ccy, by1, cur);
            Sub(t3, by2, ccy, cur);
            Min(t2, t2, t3, cur);
            Min(t1, t1, t2, cur);
            Step01(t1, t1, t3, cur);                       // in_gt (grid centre)
            Sub(t2, bcx, rsW, cur);
            Sub(t2, ccx, t2, cur);
            Add(t3, bcx, rsW, cur);
            Sub(t3, t3, ccx, cur);
            Min(t2, t2, t3, cur);
            Sub(t3, bcy, rsH, cur);
            Sub(t3, ccy, t3, cur);
            Min(t2, t2, t3, cur);
            Add(t3, bcy, rsH, cur);
            Sub(t3, t3, ccy, cur);
            Min(t2, t2, t3, cur);
            Step01(t2, t2, t4, cur);                       // in_centre
            Max(t1, t1, t2, cur);
            Mul(t1, t1, bvalid, cur);
            Max(ignAcc, ignAcc, t1, cur);
        }
        SyncVToMte3();
        DataCopyPad(ignMaskGm[base], ignAcc, cp);
        SyncMte3ToV();

        // ---- dense all-GT argmin accumulators
        LocalTensor<float> selCost = tbSelCost.Get<float>();
        LocalTensor<float> selG = tbSelG.Get<float>();
        LocalTensor<float> selIou = tbSelIou.Get<float>();
        Muls(selCost, clsV, 0.0f, cur);
        Adds(selCost, selCost, kBigInit, cur);
        Muls(selG, clsV, 0.0f, cur);
        Adds(selG, selG, -1.0f, cur);
        Muls(selIou, clsV, 0.0f, cur);

        LocalTensor<float> iouT = tbIou.Get<float>();
        LocalTensor<float> costT = tbCost.Get<float>();
        const int64_t imgRowBase = static_cast<int64_t>(img) * maxGt * numPriors + off;
        for (uint32_t g = 0; g < maxGt; ++g) {
            SyncVToMte2();   // previous Brcb reads of tbConst must be done
            LoadConsts(gtConstGm, static_cast<int64_t>(img) * maxGt + g);
            SyncMte2ToV();
            BcastConsts(cur);
            LocalTensor<float> gx1 = tbBc[0].Get<float>();
            LocalTensor<float> gy1 = tbBc[1].Get<float>();
            LocalTensor<float> gx2 = tbBc[2].Get<float>();
            LocalTensor<float> gy2 = tbBc[3].Get<float>();
            LocalTensor<float> gcx = tbBc[4].Get<float>();
            LocalTensor<float> gcy = tbBc[5].Get<float>();
            LocalTensor<float> gvalid = tbBc[6].Get<float>();
            LocalTensor<float> gidx = tbBc[7].Get<float>();

            // inter
            Max(t1, x1, gx1, cur);
            Min(t2, x2, gx2, cur);
            Sub(t1, t2, t1, cur);
            Maxs(t1, t1, 0.0f, cur);
            Max(t2, y1, gy1, cur);
            Min(t3, y2, gy2, cur);
            Sub(t2, t3, t2, cur);
            Maxs(t2, t2, 0.0f, cur);
            Mul(t1, t1, t2, cur);                          // inter
            // areaB
            Sub(t2, gx2, gx1, cur);
            Sub(t3, gy2, gy1, cur);
            Mul(t2, t2, t3, cur);
            Add(t3, area, t2, cur);
            Sub(t3, t3, t1, cur);
            Maxs(t3, t3, 1e-16f, cur);
            Div(iouT, t1, t3, cur);

            // both = step(min(in_gt_min, in_centre_min))
            Sub(t1, ccx, gx1, cur);
            Sub(t2, gx2, ccx, cur);
            Min(t1, t1, t2, cur);
            Sub(t2, ccy, gy1, cur);
            Sub(t3, gy2, ccy, cur);
            Min(t2, t2, t3, cur);
            Min(t1, t1, t2, cur);                           // inGtMin (grid centre)
            Sub(t2, gcx, rsW, cur);
            Sub(t2, ccx, t2, cur);
            Add(t3, gcx, rsW, cur);
            Sub(t3, t3, ccx, cur);
            Min(t2, t2, t3, cur);
            Sub(t3, gcy, rsH, cur);
            Sub(t3, ccy, t3, cur);
            Min(t2, t2, t3, cur);
            Add(t3, gcy, rsH, cur);
            Sub(t3, t3, ccy, cur);
            Min(t2, t2, t3, cur);                           // inCtMin
            Max(t4, t1, t2, cur);                          // orMin = max(inGtMin, inCtMin)
            Min(t2, t1, t2, cur);                           // bothMin
            Step01(t2, t2, t3, cur);                       // both01
            Step01(t4, t4, t3, cur);                       // valid01 (in union)
            Mul(t4, t4, gvalid, cur);
            Max(validAcc, validAcc, t4, cur);

            // cost
            Adds(t1, iouT, iouEps, cur);
            Ln(t1, t1, cur);
            Muls(costT, clsCost, clsWeight, cur);
            Muls(t3, t1, -iouWeight, cur);
            Add(costT, costT, t3, cur);
            Muls(t3, t2, -infCost, cur);
            Adds(t3, t3, infCost, cur);
            Add(costT, costT, t3, cur);
            Muls(t3, gvalid, -infPad, cur);
            Adds(t3, t3, infPad, cur);
            Add(costT, costT, t3, cur);

            SyncVToMte3();
            DataCopyPad(costGm[imgRowBase + static_cast<int64_t>(g) * numPriors], costT, cp);
            DataCopyPad(iouGm[imgRowBase + static_cast<int64_t>(g) * numPriors], iouT, cp);
            SyncMte3ToV();

            // argmin over all gts (strict <, first wins)
            // NB: selCost must be folded with Min, not `selCost + (cost - selCost)`:
            // the latter is exactly `cost` in real arithmetic but loses every bit
            // in fp32 once selCost carries the 1e30 init (1e30 - 1e30 == 0), which
            // left selCost == 0 and made every later `cost < selCost` test fail.
            Sub(t1, selCost, costT, cur);
            Step01(t2, t1, t3, cur);                       // better01 = (cost < selCost)
            Min(selCost, selCost, costT, cur);
            Sub(t1, gidx, selG, cur);
            Mul(t1, t1, t2, cur);
            Add(selG, selG, t1, cur);
            Sub(t1, iouT, selIou, cur);
            Mul(t1, t1, t2, cur);
            Add(selIou, selIou, t1, cur);
        }

        SyncVToMte3();
        DataCopyPad(argGtGm[base], selG, cp);
        DataCopyPad(argIouGm[base], selIou, cp);
        DataCopyPad(validMaskGm[base], validAcc, cp);
    }

  private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tbCls, tbObj, tbDx, tbDy, tbDw, tbDh, tbPx, tbPy, tbSw, tbSh;
    TBuf<TPosition::VECCALC> tbCx, tbCy, tbCcx, tbCcy, tbHw, tbHh, tbX1, tbY1, tbX2, tbY2;
    TBuf<TPosition::VECCALC> tbArea, tbRsW, tbRsH, tbClsCost, tbIgnAcc, tbValidAcc;
    TBuf<TPosition::VECCALC> tbIou, tbCost, tbT1, tbT2, tbT3, tbT4;
    TBuf<TPosition::VECCALC> tbSelCost, tbSelG, tbSelIou, tbConst;
    TBuf<TPosition::VECCALC> tbBc[kConsts];

    GlobalTensor<float> clsGm, objGm, dxGm, dyGm, dwGm, dhGm, pxGm, pyGm, swGm, shGm;
    GlobalTensor<float> gtConstGm, ignConstGm;
    GlobalTensor<float> costGm, iouGm, ignMaskGm, validMaskGm, argGtGm, argIouGm;

    uint32_t batch = 0, numPriors = 0, maxGt = 0, maxIgn = 0, pcChunk = 0, nChunks = 0;
    float infCost = 0.0f, iouEps = 0.0f, centerRadius = 0.0f;
    float clsWeight = 0.0f, iouWeight = 0.0f, logClamp = 0.0f, infPad = 0.0f;
};

extern "C" __global__ __aicore__ void ad_driving_loss_by_feat(
    GM_ADDR cls, GM_ADDR obj, GM_ADDR dx, GM_ADDR dy, GM_ADDR dw, GM_ADDR dh,
    GM_ADDR px, GM_ADDR py, GM_ADDR sw, GM_ADDR sh, GM_ADDR gtConst, GM_ADDR ignConst,
    GM_ADDR cost, GM_ADDR iou, GM_ADDR ignMask, GM_ADDR validMask,
    GM_ADDR argGt, GM_ADDR argIou, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    LossByFeatV1Kernel kernel;
    kernel.Init(cls, obj, dx, dy, dw, dh, px, py, sw, sh, gtConst, ignConst,
                cost, iou, ignMask, validMask, argGt, argIou, tiling);
    kernel.Process();
}
