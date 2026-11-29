/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
constexpr int64_t CHUNK = 64;           // SoA 构建 / SCALAR 搬运粒度（行）
constexpr int64_t IDX_DOMAIN = 1 << 24; // idx 值域上界（开区间），fp32 精确无损表示
constexpr int64_t MIN_BUF_BYTES = 32;
constexpr int64_t MASK_BATCH = 8;       // 掩码批处理行数（双批 ping-pong）
constexpr int64_t MAX_GROUP_CAP = 12000; // [V2] mode=4 per-group budget (mirror of host)
} // namespace

class KernelBatchedNms {
public:
    __aicore__ inline KernelBatchedNms(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs, GM_ADDR keep,
                                GM_ADDR numOut, GM_ADDR workspace, const BatchedNmsTilingData *tiling)
    {
        N_ = tiling->N;
        N_pad_ = tiling->N_pad;
        N_sa_ = tiling->N_sa;
        nColBlocks_ = tiling->nColBlocks;
        W_ = tiling->W;
        blockDim_ = tiling->blockDim;
        rowsPerCore_ = tiling->rowsPerCore;
        nChunks_ = tiling->nChunks;
        tailRows_ = tiling->tailRows;
        thr_ = tiling->iouThreshold;
        offsetF_ = tiling->offsetF;
        mode_ = tiling->mode;
        scalarCache_ = tiling->scalarCache;
        probeMode_ = tiling->probeMode;
        wsProbe_ = (__gm__ uint8_t *)workspace;

        boxesGm_.SetGlobalBuffer((__gm__ float *)boxes, static_cast<size_t>(N_) * 4);
        // [precheck-opt] kernel 不再读 scores（原 [precheck] 控制位走私入口已删）：输入契约
        // 只依赖「布局序 = (idx asc, score desc)」，分数值本身不参与核内计算。全局无抑制的
        // 直通由 kernel 零掩码检查（ZeroMaskFastCheck/GroupZeroCheck）兜底。
        idxsGm_.SetGlobalBuffer((__gm__ int64_t *)idxs, static_cast<size_t>(N_));
        keepGm_.SetGlobalBuffer((__gm__ int64_t *)keep, static_cast<size_t>(N_));
        numOutGm_.SetGlobalBuffer((__gm__ int64_t *)numOut, 1);
        // [V2] raw bases for per-group re-pointing
        boxesBaseRaw_ = (__gm__ float *)boxes;
        idxsBaseRaw_ = (__gm__ int64_t *)idxs;
        keepBaseRaw_ = (__gm__ int64_t *)keep;

        // workspace（入参即用户区基址）布局：
        //  [0, 6*N_sa*4)                            SoA: x1,y1,x2,y2,area,codeF（每列 N_sa 个 fp32）
        //  [6*N_sa*4, +N*N_padBm)                   packed-bitmask 掩码矩阵（N 行 × N_padBm 字节/行；
        //                                            N_padBm = ceil(ceil(N/8)/32)*32，块存储 32B 对齐）
        //  [.., ..+blockDim*32)                     per-core 域门 flags（每核 32B 槽位）
        __gm__ uint8_t *ws = (__gm__ uint8_t *)workspace;
        if (mode_ == 4) {
            // [V2] per-core slot: [SoA 6*grpSA*4 | mask grpN*grpPadBm]; then flags 64B/core + cnt 8B/core
            launchedBD_ = static_cast<int64_t>(blockDim_);
            N_padBm_ = ((MAX_GROUP_CAP + 7) / 8 + 31) / 32 * 32;
            N_sa_ = (MAX_GROUP_CAP + 7) / 8 * 8;
            const int64_t slotSoa = static_cast<int64_t>(6) * N_sa_ * 4;
            const int64_t slotMask = MAX_GROUP_CAP * N_padBm_;
            const int64_t core = static_cast<int64_t>(GetBlockIdx());
            __gm__ uint8_t *base4 = ws + core * (slotSoa + slotMask);
            soaGm_.SetGlobalBuffer((__gm__ float *)base4, static_cast<size_t>(6) * N_sa_);
            maskGm_.SetGlobalBuffer(base4 + slotSoa, static_cast<size_t>(slotMask));
            flags4_ = ws + launchedBD_ * (slotSoa + slotMask);
            flagGm_.SetGlobalBuffer(flags4_ + core * 64, 64);
            cntBase_ = reinterpret_cast<__gm__ int64_t *>(flags4_ + launchedBD_ * 64);
            cntGm_.SetGlobalBuffer(cntBase_, static_cast<size_t>(launchedBD_));
            myCntGm_.SetGlobalBuffer(cntBase_ + core, 1);
            idxScanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(idxs),
                                       static_cast<size_t>(N_));
        } else {
            N_padBm_ = ((N_ + 7) / 8 + 31) / 32 * 32;
            soaGm_.SetGlobalBuffer((__gm__ float *)(ws + 0), static_cast<size_t>(6) * N_sa_);
            maskGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4),
                                    static_cast<size_t>(N_) * N_padBm_);
            flagGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 +
                                                       static_cast<size_t>(N_) * N_padBm_),
                                    static_cast<size_t>(blockDim_) * 32 + 1);
        }

        evMte2S_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        evMte2V_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        evVMte2_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        evVMTE3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        evMte3V_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        evSMte3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_MTE3>());
        evVS_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_S>());
        evM3a_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        evM3b_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        evMte2V2_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>()); // [A5-opt r8] 预取奇缓冲

        // [u8-probe] 探测模式：仅分配探测缓冲，Process 中 core0 执行 RunProbe
        if (probeMode_) {
            pipe_->InitBuffer(pfaBuf_, 4096 * 4);
            pipe_->InitBuffer(pfbBuf_, 4096 * 4);
            pipe_->InitBuffer(pfcBuf_, 4096 * 4);
            pipe_->InitBuffer(puaBuf_, 4096);
            pipe_->InitBuffer(pubBuf_, 4096);
            pipe_->InitBuffer(pucBuf_, 4096);
            pipe_->InitBuffer(presBuf_, 4096);
            pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
            return;
        }

        if (N_ == 0) {
            pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
            return;
        }

        // [opt-ub] suppBuf 仅 SCALAR 路径使用：mode=1 直入 + mode=2 域门回退
        //（VectorProcess → ScalarProcess）都会用到，mode=2 必须保留；mode=4 无任何
        // ScalarProcess 调用路径 → 不分配（省 ≈MAX_GROUP_CAP 字节 UB）。
        if (mode_ != 4) {
            const int64_t suppBytes = (N_ + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES;
            pipe_->InitBuffer(suppBuf_, static_cast<uint32_t>(suppBytes));
        }
        pipe_->InitBuffer(rowBuf_, 64);
        pipe_->InitBuffer(tempBuf_, 256);
        pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
        pipe_->InitBuffer(keep64Buf_, 64);

        if (mode_ == 2 || mode_ == 4) {
            const uint32_t wb = static_cast<uint32_t>(W_ * sizeof(float));
            if (mode_ == 4) {
                pipe_->InitBuffer(scanIdxBuf_, 1024 * static_cast<uint32_t>(sizeof(int64_t)));
            }
            // [A5-opt r7] 掩码矩阵改 packed-bitmask 存储（u8-probe 实锤：Compare 的 u8 输出
            // = 每 8 元素压 1 字节 LSB-first 位掩码，And/Or<u8> 按字节 bitwise 与打包语义等价，
            // Compare→And 链自洽）。掩码行宽 N_padBm = ceil(ceil(N/8)/32)*32 字节——存储量为
            // v1 byte-mask 的 1/8、r6 float 的 1/32。W 回 1024，And/Or 计数改为 wb/8 字节。
            // 贪心：u8 Or 累加（bitmask 域）+ 位提取判定。全部原语经 P2/P4/P5 探测实证。
            pipe_->InitBuffer(soaBuildAos_, CHUNK * 16);
            pipe_->InitBuffer(soaBuildIdx_, CHUNK * 8);
            pipe_->InitBuffer(colWr_, 6 * CHUNK * 4);
            pipe_->InitBuffer(iBufs_, 6 * CHUNK * 4); // [opt-ub] i 侧每 chunk 仅载 rsb≤CHUNK 行，按 CHUNK 分配
                                                      //（原 6*wb 按 W 超配，W=1024 时浪费 22.5KB）
            pipe_->InitBuffer(jBufs_, 6 * wb);
            // [opt-scalar-fuse] bcast_/offBuf_ 随 IoU 主链标量化（Maxs/Mins/Adds/Muls/
            // CompareScalar）移除，UB 释放 2*W_*4 字节（host vecNeed 已同步）。
            pipe_->InitBuffer(zeroBuf_, wb);
            pipe_->InitBuffer(workBuf_, 7 * wb);
            pipe_->InitBuffer(maskOutBuf_, 2 * MASK_BATCH * (W_ / 8));
            pipe_->InitBuffer(maskTmp_, (W_ / 8) < 256 ? 256 : (W_ / 8));
            pipe_->InitBuffer(removedBuf_, static_cast<uint32_t>(N_padBm_));
            // 行载缓冲下限 256B：V 路径尾部 -1 填充复用本缓冲（NEG_CHUNK=32×8B）
            pipe_->InitBuffer(maskRowBuf_, static_cast<uint32_t>(N_padBm_) < 256 ? 256 : static_cast<uint32_t>(N_padBm_));
            pipe_->InitBuffer(keepStageBuf_, 4096); // [A5-fix r5] keep 批量暂存（512×8B 整块落盘）
            pipe_->InitBuffer(accBuf_, MASK_BATCH * (W_ / 8));   // [A5-opt r8] 零掩码累加器
            pipe_->InitBuffer(prefetchBuf_, static_cast<uint32_t>(N_padBm_)); // [A5-opt r8] 预取缓冲
            pipe_->InitBuffer(flagBuf_, 4096); // 域门 flags（blockDim*32B 槽位，支持最多 128 核）
            zeroAll_ = zeroBuf_.Get<float>();
            Duplicate(zeroAll_, 0.0f, W_);
            return;
        }

        // mode==1：SCALAR 兜底 UB 常驻缓存（host 预算门控，档位语义同旧版）
        if (scalarCache_ == 1 || scalarCache_ == 3) {
            pipe_->InitBuffer(scanBuf_, 512);
        }
        if (scalarCache_ == 1 || scalarCache_ == 2) {
            pipe_->InitBuffer(boxesUBuf_, static_cast<uint32_t>(((N_ * 16) + 31) & ~31u));
        }
        if (scalarCache_ == 1 || scalarCache_ == 3) {
            pipe_->InitBuffer(idxI32Buf_, static_cast<uint32_t>(((N_ * 4) + 31) & ~31u));
        }
    }

    __aicore__ inline void Process()
    {
        // [u8-probe] 探测模式：单核执行，结果写 keep/num_out
        if (probeMode_) {
            if (GetBlockIdx() == 0) {
                RunProbe();
            }
            return;
        }
        if (N_ == 0) {
            WriteNumOut(0);
            return;
        }
        // [precheck-opt] 原 [precheck] 块已删：csrc 预检命中时在本层短路返回，kernel 不再读
        // scores[0] 控制位（消除 aclnn 直调/图直连时「首分数>=0.5 即错输出全保留」的语义
        // 风险）。kernel 内的全局无抑制兜底 = 零掩码检查（见 VectorProcess/GroupZeroCheck）。
        if (mode_ == 4) {
            GroupParallelProcess();
            return;
        }
        if (mode_ == 2) {
            VectorProcess();
            return;
        }
        ScalarProcess();
    }

    // [u8-probe] 原语定位探测：offset=77 触发，core0 执行，结果写 keep GM。
    // 每个探测 4 槽：verdict(1=pass)/首个不一致下标/实得值/期望值。
    // 位型经 GM 往返构建（S_MTE3/MTE3_V/MTE2_V/MTE2_S 均为本 kernel 已实证方向）。
    __aicore__ inline void RunProbe()
    {
        LocalTensor<float> fa = pfaBuf_.Get<float>();
        LocalTensor<float> fb = pfbBuf_.Get<float>();
        LocalTensor<float> fc = pfcBuf_.Get<float>();
        LocalTensor<uint8_t> ua = puaBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> ub = pubBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> uc = pucBuf_.Get<uint8_t>();
        LocalTensor<int64_t> res = presBuf_.Get<int64_t>();
        GlobalTensor<uint8_t> wsGm;
        wsGm.SetGlobalBuffer(wsProbe_, 1 << 22);
        GlobalTensor<float> wsGf;
        wsGf.SetGlobalBuffer((__gm__ float *)wsProbe_, 1 << 20);

        int64_t slot = 0;
        res.SetValue(slot++, (int64_t)0xA5A5A5A5LL);

        // 位型：fa[i]=(i%8)*0.25（GT 期望 i%8∈{4..7}）；ua[i]=(i%3==0)；ub[i]=(i%5==0)
        for (int64_t i = 0; i < 4096; i++) {
            fa.SetValue(i, (i % 8) * 0.25f);
            ua.SetValue(i, (i % 3 == 0) ? 1 : 0);
            ub.SetValue(i, (i % 5 == 0) ? 1 : 0);
        }
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        DataCopyPad(wsGm[0], ua, DataCopyExtParams{1, 4096, 0, 0, 0});
        DataCopyPad(wsGm[8192], ub, DataCopyExtParams{1, 4096, 0, 0, 0});
        DataCopyPad(wsGf[4096], fa, DataCopyExtParams{1, 16384, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        DataCopyPad(ua, wsGm[0], DataCopyExtParams{1, 4096, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopyPad(ub, wsGm[8192], DataCopyExtParams{1, 4096, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopyPad(fa, wsGf[4096], DataCopyExtParams{1, 16384, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        Duplicate(fb, 0.75f, 4096);   // GT 常量
        Duplicate(fc, 1.0f, 4096);    // EQ 常量（暂存，后面 Select 会覆盖 fc，用到时重建）

        // P0 ctrl: float Duplicate -> 标量读回
        {
            Duplicate(fa, 1.5f, 512);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            int64_t bad = -1;
            for (int64_t i = 0; i < 512 && bad < 0; i++) {
                if (fa.GetValue(i) != 1.5f) bad = i;
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, 0); res.SetValue(slot++, 0);
        }
        // 位型复现（P0 覆盖了 fa）——重新 GM 往返一次
        for (int64_t i = 0; i < 4096; i++) {
            fa.SetValue(i, (i % 8) * 0.25f);
        }
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        DataCopyPad(wsGf[4096], fa, DataCopyExtParams{1, 16384, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        DataCopyPad(fa, wsGf[4096], DataCopyExtParams{1, 16384, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        Duplicate(fb, 0.75f, 4096);
        Duplicate(fc, 1.0f, 4096);

        // P1 ctrl: float Compare + Select（r6 链核心）@512
        {
            const int64_t cnt = 512;
            Compare(uc, fa, fb, CMPMODE::GT, cnt);
            Select<float, uint8_t>(fc, uc, fa, fb, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            int64_t bad = -1, got = 0, exp = 0;
            for (int64_t i = 0; i < cnt && bad < 0; i++) {
                const float g = fc.GetValue(i);
                const float e = (fa.GetValue(i) > 0.75f) ? fa.GetValue(i) : 0.75f;
                if (g != e) { bad = i; got = *(int64_t *)&g; exp = *(int64_t *)&e; }
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
        }
        // P2: u8 Compare GT @ {64,256,512,1024,2048,4096}
        {
            const int64_t cnts[6] = {64, 256, 512, 1024, 2048, 4096};
            for (int64_t pi = 0; pi < 6; pi++) {
                const int64_t cnt = cnts[pi];
                Compare(uc, fa, fb, CMPMODE::GT, cnt);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = uc.GetValue(i);
                    const uint8_t e = (fa.GetValue(i) > 0.75f) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P3: u8 Compare EQ @ {512, 4096}（fa 值域 (i%8)*0.25，==1.0 当 i%8==4）
        {
            const int64_t cnts[2] = {512, 4096};
            for (int64_t pi = 0; pi < 2; pi++) {
                const int64_t cnt = cnts[pi];
                Compare(uc, fa, fc, CMPMODE::EQ, cnt);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = uc.GetValue(i);
                    const uint8_t e = (fa.GetValue(i) == 1.0f) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P4: And<u8> 原地 @ {512,1024,2048,4096}（ua &= ub，期望 i%15==0；每次后重载 ua）
        {
            const int64_t cnts[4] = {512, 1024, 2048, 4096};
            for (int64_t pi = 0; pi < 4; pi++) {
                const int64_t cnt = cnts[pi];
                And<uint8_t>(ua, ua, ub, static_cast<int32_t>(cnt));
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = ua.GetValue(i);
                    const uint8_t e = ((i % 3 == 0) && (i % 5 == 0)) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
                DataCopyPad(ua, wsGm[0], DataCopyExtParams{1, 4096, 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            }
        }
        // P5: Or<u8> 原地 @ {512,1024,2048,4096}（ub |= ua，期望 i%3==0||i%5==0；每次后重载 ub）
        {
            const int64_t cnts[4] = {512, 1024, 2048, 4096};
            for (int64_t pi = 0; pi < 4; pi++) {
                const int64_t cnt = cnts[pi];
                Or<uint8_t>(ub, ub, ua, static_cast<int32_t>(cnt));
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = ub.GetValue(i);
                    const uint8_t e = ((i % 3 == 0) || (i % 5 == 0)) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
                DataCopyPad(ub, wsGm[8192], DataCopyExtParams{1, 4096, 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            }
        }
        // P6: u8 UB->GM->UB 往返 @ {256,1024,4096}（v1 storeBytes 取整式）
        {
            const int64_t cnts[3] = {256, 1024, 4096};
            for (int64_t pi = 0; pi < 3; pi++) {
                const int64_t cnt = cnts[pi];
                const uint32_t sb = static_cast<uint32_t>((cnt + 255) / 256 * 256);
                DataCopyPad(wsGm[32768], ua, DataCopyExtParams{1, sb, 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                DataCopyPad(uc, wsGm[32768], DataCopyExtParams{1, sb, 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = uc.GetValue(i);
                    const uint8_t e = (i % 3 == 0) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P7: Select<float,u8> 掩码=MTE2 载入+偏移视图 @ cnt=64, off={0,64,256}
        {
            const int64_t offs[3] = {0, 64, 256};
            const int64_t cnt = 64;
            for (int64_t pi = 0; pi < 3; pi++) {
                const int64_t off = offs[pi];
                Select<float, uint8_t>(fc, ub[off], fa, fb, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const float g = fc.GetValue(i);
                    const float e = (ub.GetValue(off + i) != 0) ? fa.GetValue(i) : 0.75f;
                    if (g != e) { bad = i; got = *(int64_t *)&g; exp = *(int64_t *)&e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P8 ctrl: float Max 偏移视图（r6 贪心原语）
        {
            const int64_t cnt = 4096;
            Duplicate(fc, 2.0f, 4096);
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            Max(fc[64], fc[64], fa, static_cast<int32_t>(cnt - 64));
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            int64_t bad = -1, got = 0, exp = 0;
            for (int64_t i = 0; i < cnt && bad < 0; i++) {
                const float g = fc.GetValue(i);
                const float e = (i >= 64) ? ((fa.GetValue(i) > 2.0f) ? fa.GetValue(i) : 2.0f) : 2.0f;
                if (g != e) { bad = i; got = *(int64_t *)&g; exp = *(int64_t *)&e; }
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
        }
        // P9: v1 式掩码链 Compare->And->And（原地）@ {512, 1024}
        {
            const int64_t cnts[2] = {512, 1024};
            for (int64_t pi = 0; pi < 2; pi++) {
                const int64_t cnt = cnts[pi];
                Compare(uc, fa, fb, CMPMODE::GT, cnt);            // uc: i%8>=4
                Compare(ub, fa, fb, CMPMODE::GT, cnt);            // ub: 第二条件位型（Compare dst 必须 u8，A5-fix r1）
                And<uint8_t>(uc, uc, ub, static_cast<int32_t>(cnt));
                SetFlag<HardEvent::V_S>(evVS_);
                WaitFlag<HardEvent::V_S>(evVS_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = uc.GetValue(i);
                    const uint8_t e = (fa.GetValue(i) > 0.75f) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P10: v1 式存储路径 Compare->staging->DataCopyPad(GM)->载回 @1024
        {
            const int64_t cnt = 1024;
            Compare(uc, fa, fb, CMPMODE::GT, cnt);
            SetFlag<HardEvent::V_MTE3>(evVMTE3_);
            WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
            DataCopyPad(wsGm[65536], uc, DataCopyExtParams{1, 1024, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            DataCopyPad(uc, wsGm[65536], DataCopyExtParams{1, 1024, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            int64_t bad = -1, got = 0, exp = 0;
            for (int64_t i = 0; i < cnt && bad < 0; i++) {
                const uint8_t g = uc.GetValue(i);
                const uint8_t e = (fa.GetValue(i) > 0.75f) ? 1 : 0;
                if (g != e) { bad = i; got = g; exp = e; }
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
        }

        // P11: u8 UB->GM->UB 往返 @ {32,128,1152}（r7 实际尺寸；1152 = r7 贪心行载）
        {
            const int64_t cnts[3] = {32, 128, 1152};
            for (int64_t pi = 0; pi < 3; pi++) {
                const int64_t cnt = cnts[pi];
                DataCopyPad(wsGm[32768], ua, DataCopyExtParams{1, static_cast<uint32_t>(cnt), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                DataCopyPad(uc, wsGm[32768], DataCopyExtParams{1, static_cast<uint32_t>(cnt), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                int64_t bad = -1, got = 0, exp = 0;
                for (int64_t i = 0; i < cnt && bad < 0; i++) {
                    const uint8_t g = uc.GetValue(i);
                    const uint8_t e = (i % 3 == 0) ? 1 : 0;
                    if (g != e) { bad = i; got = g; exp = e; }
                }
                res.SetValue(slot++, bad < 0 ? 1 : 0);
                res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            }
        }
        // P12: Compare@8 -> And@1（n8 精确链）+ 原始字节 dump（8 字节）
        {
            const int64_t cnt = 8;
            Compare(uc, fa, fb, CMPMODE::GT, cnt);            // 期望 packed: 0xF0
            Duplicate(fc, 2.0f, 4096);
            Compare(ub, fc, fa, CMPMODE::GT, cnt);            // 2.0 > fa 全真 → 期望 packed: 0xFF
            And<uint8_t>(uc, uc, ub, static_cast<int32_t>(cnt / 8));
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            int64_t bad = -1, got = 0, exp = 0;
            for (int64_t i = 0; i < 1 && bad < 0; i++) {
                const uint8_t g = uc.GetValue(i);
                const uint8_t e = 0xF0;
                if (g != e) { bad = i; got = g; exp = e; }
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            for (int64_t i = 0; i < 8; i++) {
                res.SetValue(slot++, uc.GetValue(i));
            }
        }
        // P13: Compare@100 -> And@13（wb%8≠0 末部分字节）+ 原始字节 dump（16 字节）
        {
            const int64_t cnt = 100;
            Compare(uc, fa, fb, CMPMODE::GT, cnt);            // 期望 packed: 元素 i%8>=4
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            int64_t bad = -1, got = 0, exp = 0;
            for (int64_t i = 0; i < 13 && bad < 0; i++) {
                uint8_t g = uc.GetValue(i);
                uint8_t e = 0;
                for (int64_t b = 0; b < 8; b++) {
                    const int64_t elem = i * 8 + b;
                    if (elem < cnt && (fa.GetValue(elem) > 0.75f)) e |= (1 << b);
                }
                if (i == 12) e = 0x0F; // 元素 96..99 → bits 0..3
                if (g != e) { bad = i; got = g; exp = e; }
            }
            res.SetValue(slot++, bad < 0 ? 1 : 0);
            res.SetValue(slot++, bad); res.SetValue(slot++, got); res.SetValue(slot++, exp);
            for (int64_t i = 0; i < 16; i++) {
                res.SetValue(slot++, uc.GetValue(i));
            }
        }

        // 结果落盘：res -> keep GM
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        DataCopyPad(keepGm_[0], res, DataCopyExtParams{1, static_cast<uint32_t>(slot * sizeof(int64_t)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        WriteNumOut(slot);
    }

private:
    // 阶段入口：SoA 构建（多核分片）→ SyncAll → 域门判定 → 掩码计算（多核）→ SyncAll
    // → [A5-opt r8] 零掩码直通判定（任一核掩码非零即回退贪心）→ 贪心（core0）
    __aicore__ inline void VectorProcess()
    {
        const uint32_t core = GetBlockIdx();
        BuildSoA(core);
        SyncAll();
        if (!CheckDomainFlags()) {
            if (core == 0) {
                scalarCache_ = 0; // 回退 SCALAR 时关闭缓存档位（不分配大缓冲）
                ScalarProcess();
            }
            return;
        }
        MaskCompute(core);
        SyncAll();
        if (core == 0) {
            // [A5-opt r8] 零掩码直通：三份真实现场（v1/v2/性能优化，共 237 次调用）keep ratio
            // 全部 = 1.0（无抑制）→ 掩码矩阵全零 ⟺ keep 恒等于 [0..N)、num_out=N（输入已按
            // score 降序的 kernel 契约）。跳过整个 O(N) 串行贪心。有抑制时自动回退贪心，
            // 全场景精度不变。
            if (ZeroMaskFastCheck()) {
                FastPathOut();
            } else {
                GreedyPhaseB();
            }
        }
    }

    // 阶段0：SoA 构建（写 x1/y1/x2/y2/area/codeF 六列）+ per-core 域门 flag
    //（idx 是否落在 [0, 2^24) fp32 精确域内）。
    // [A5-opt r6] 蛇形交错分核：round rd 覆盖 chunk [rd*B, min((rd+1)*B, nChunks))，偶数轮
    // 正序 / 奇数轮逆序。chunk 权重 w(k)≈N-64k 随 k 递减，正逆配对使每核权重和恒定——
    // 修正三角跳过下连续分核的严重负载倾斜（连续分核 core0/core62 ≈ 19:1 → 蛇形 ≈1.1:1）。
    __aicore__ inline void BuildSoA(uint32_t core)
    {
        const int64_t B = blockDim_;
        LocalTensor<float> aos = soaBuildAos_.Get<float>();
        LocalTensor<int64_t> idxC = soaBuildIdx_.Get<int64_t>();
        LocalTensor<float> x1c = colWr_.Get<float>();
        LocalTensor<float> y1c = colWr_.Get<float>()[CHUNK];
        LocalTensor<float> x2c = colWr_.Get<float>()[2 * CHUNK];
        LocalTensor<float> y2c = colWr_.Get<float>()[3 * CHUNK];
        LocalTensor<float> ac = colWr_.Get<float>()[4 * CHUNK];
        LocalTensor<float> cc = colWr_.Get<float>()[5 * CHUNK];
        bool localOk = true;
        for (int64_t rd = 0; rd * B < nChunks_; rd++) {
            const int64_t base = rd * B;
            const int64_t ck = (rd % 2 == 0) ? (base + core) : (base + (B - 1 - core));
            if (ck >= nChunks_) {
                continue;
            }
            const int64_t c = ck * CHUNK;
            const int64_t rows = (ck == nChunks_ - 1) ? tailRows_ : CHUNK;
            const uint32_t bytesAos = static_cast<uint32_t>(((rows * 16) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
            const uint32_t bytesIdx = static_cast<uint32_t>(((rows * 8) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
            DataCopyPad(aos, boxesGm_[c * 4], DataCopyExtParams{1, bytesAos, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            DataCopyPad(idxC, idxsGm_[c], DataCopyExtParams{1, bytesIdx, 0, 0, 0},
                        DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            for (int64_t r = 0; r < rows; r++) {
                const float x1v = aos.GetValue(r * 4 + 0);
                const float y1v = aos.GetValue(r * 4 + 1);
                const float x2v = aos.GetValue(r * 4 + 2);
                const float y2v = aos.GetValue(r * 4 + 3);
                float wv = x2v - x1v + offsetF_;
                wv = wv > 0.0f ? wv : 0.0f;
                float hv = y2v - y1v + offsetF_;
                hv = hv > 0.0f ? hv : 0.0f;
                const float av = wv * hv;
                const int64_t idv = idxC.GetValue(r);
                if (idv < 0 || idv >= IDX_DOMAIN) {
                    localOk = false;
                }
                x1c.SetValue(r, x1v);
                y1c.SetValue(r, y1v);
                x2c.SetValue(r, x2v);
                y2c.SetValue(r, y2v);
                ac.SetValue(r, av);
                cc.SetValue(r, static_cast<float>(idv));
            }
            const uint32_t bytesCol = static_cast<uint32_t>(((rows * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            // UB -> GM 方向 DataCopyPad 为 3 参形式（无 pad 参数）
            DataCopyPad(soaGm_[0 * N_sa_ + c], x1c, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            DataCopyPad(soaGm_[1 * N_sa_ + c], y1c, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            DataCopyPad(soaGm_[2 * N_sa_ + c], x2c, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            DataCopyPad(soaGm_[3 * N_sa_ + c], y2c, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            DataCopyPad(soaGm_[4 * N_sa_ + c], ac, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            DataCopyPad(soaGm_[5 * N_sa_ + c], cc, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        flag.SetValue(0, localOk ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        // per-core 独立 32B 槽位：保证 MTE3 目标 32B 对齐（UB -> GM 3 参形式）
        DataCopyPad(flagGm_[core * 32], flag, DataCopyExtParams{1, MIN_BUF_BYTES, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // 域门判定：SyncAll 后所有核读全部 per-core flag，任一失败 → 回退 SCALAR
    __aicore__ inline bool CheckDomainFlags()
    {
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        const uint32_t bytes = static_cast<uint32_t>(((blockDim_ * 32) + 255) / 256 * 256);
        DataCopyPad(flag, flagGm_[0], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        for (uint32_t i = 0; i < blockDim_; i++) {
            if (flag.GetValue(i * 32) == 0) {
                return false;
            }
        }
        return true;
    }

    // 阶段A：掩码矩阵计算（每核处理蛇形交错的若干 64 行 chunk × 全部列块），float 0/1 掩码写 GM。
    // 列块宽 W（host 512），i 行批处理 MASK_BATCH=8，双批 ping-pong 隐藏 MTE3 存储。
    // [A5-opt r6] 分核方式同 BuildSoA（蛇形交错，见其注释）。
    __aicore__ inline void MaskCompute(uint32_t core)
    {
        const int64_t B = blockDim_;
        LocalTensor<float> iX1 = iBufs_.Get<float>();
        LocalTensor<float> iY1 = iBufs_.Get<float>()[CHUNK];
        LocalTensor<float> iX2 = iBufs_.Get<float>()[2 * CHUNK];
        LocalTensor<float> iY2 = iBufs_.Get<float>()[3 * CHUNK];
        LocalTensor<float> iA = iBufs_.Get<float>()[4 * CHUNK];
        LocalTensor<float> iCode = iBufs_.Get<float>()[5 * CHUNK];
        LocalTensor<float> jX1 = jBufs_.Get<float>();
        LocalTensor<float> jY1 = jBufs_.Get<float>()[W_];
        LocalTensor<float> jX2 = jBufs_.Get<float>()[2 * W_];
        LocalTensor<float> jY2 = jBufs_.Get<float>()[3 * W_];
        LocalTensor<float> jA = jBufs_.Get<float>()[4 * W_];
        LocalTensor<float> jCode = jBufs_.Get<float>()[5 * W_];
        LocalTensor<float> t0 = workBuf_.Get<float>();
        LocalTensor<float> t1 = workBuf_.Get<float>()[W_];
        LocalTensor<float> iw = workBuf_.Get<float>()[2 * W_];
        LocalTensor<float> ih = workBuf_.Get<float>()[3 * W_];
        LocalTensor<float> inter = workBuf_.Get<float>()[4 * W_];
        LocalTensor<float> unionT = workBuf_.Get<float>()[5 * W_];
        LocalTensor<float> thrUnion = workBuf_.Get<float>()[6 * W_];
        LocalTensor<float> zeroAll = zeroAll_;
        LocalTensor<uint8_t> maskOut = maskOutBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> maskTmp = maskTmp_.Get<uint8_t>();
        LocalTensor<uint8_t> acc = accBuf_.Get<uint8_t>(); // [A5-opt r8] 零掩码累加器
        // [opt-acczero] acc 确定性清零：acc 仅在 [byteOff, byteOff+maskBytesE) 被 Or 写入，
        // accBuf_ 历史上从未清零，零掩码直通依赖 UB 残值（残值非零→误判为有抑制→回退贪心，
        // 安全但快路径失效）。清零用 Compare-LT 自零（0<0 恒假 → 全 0x00，P2/P3 已实证的
        // u8 输出原语；Duplicate<u8> 大 count 未实证，勿用）；count = accBytes*8 ≤ W_，不越
        // zeroAll 界。[opt-rowstart] 任意 byteOff 的片段都落在 ceil(wb/8) ≤ accBytes 内
        //（ceil(wb/8)=byteOff+maskBytesE），故 accBytes 口径不变、无需整行全清。
        // mode=4 每组重进本函数，随组清零、组间不复用残值。
        const int64_t accBytes = (((N_ + 7) / 8) < (W_ / 8)) ? ((N_ + 7) / 8) : (W_ / 8);
        Compare(acc, zeroAll, zeroAll, CMPMODE::LT, static_cast<int32_t>(accBytes * 8));
        // [opt-offzero] attr offset 只有 {0,1} 两档；offset==0 时 IoU 宽度/高度链里的两次 Adds
        // 是恒等加，可整段省掉（每行每列块 −2 条向量指令）。offset!=0 保持原字面顺序
        // ((x2-x1)+offset)，不做 (x2+offset)-x1 的等价改写（FP32 舍入不同，会改变位型）。
        const bool offZero = (offsetF_ == 0.0f);
        // [opt-coderange] 每列块的 code 区间（group-sorted ⇒ codeF 单调，首末即区间）。
        // 复用 maskRowBuf_（本相位未使用）存 2 float/块，rowBuf_ 作 32B 取数暂存。
        LocalTensor<float> bc = maskRowBuf_.Get<float>();
        {
            LocalTensor<float> stg = rowBuf_.Get<float>();
            for (int64_t cbz = 0; cbz < nColBlocks_; cbz++) {
                const int64_t c0z = cbz * W_;
                const int64_t wbz = (c0z + W_ < N_) ? W_ : (N_ - c0z);
                float lo = 0.0f;
                float hi = 3.0e38f; // 默认不剪枝
                if (wbz >= 8) {
                    DataCopyPad(stg, soaGm_[5 * N_sa_ + c0z],
                                DataCopyExtParams{1, 32, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    lo = stg.GetValue(0);
                    DataCopyPad(stg, soaGm_[5 * N_sa_ + c0z + wbz - 8],
                                DataCopyExtParams{1, 32, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    hi = stg.GetValue(7);
                }
                bc.SetValue(static_cast<int32_t>(cbz * 2), lo);
                bc.SetValue(static_cast<int32_t>(cbz * 2 + 1), hi);
            }
        }

        // [opt-prezero] 掩码矩阵预清零（本核负责的 chunk 行，行间在 GM 连续 ⇒ 整块 DMA）：
        // 剪枝行此后无需再 Compare 自零、也无需落盘，显著降低 MTE3 发起次数。
        {
            constexpr int64_t ZB = 4096; // 复用 keepStageBuf_（4KB，本相位空闲）
            LocalTensor<uint8_t> zb = keepStageBuf_.Get<uint8_t>();
            Duplicate(zb, static_cast<uint8_t>(0), static_cast<int32_t>(ZB));
            SetFlag<HardEvent::V_MTE3>(evVMTE3_);
            WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
            for (int64_t rd = 0; rd * B < nChunks_; rd++) {
                const int64_t base = rd * B;
                const int64_t ck = (rd % 2 == 0) ? (base + core) : (base + (B - 1 - core));
                if (ck >= nChunks_) {
                    continue;
                }
                const int64_t r0z = ck * CHUNK;
                const int64_t rz = (ck == nChunks_ - 1) ? tailRows_ : CHUNK;
                const int64_t total = rz * static_cast<int64_t>(N_padBm_);
                int64_t done = 0;
                while (done < total) {
                    const int64_t nb = (total - done < ZB) ? (total - done) : ZB;
                    DataCopyPad(maskGm_[r0z * static_cast<int64_t>(N_padBm_) + done], zb,
                                DataCopyExtParams{1, static_cast<uint32_t>(nb), 0, 0, 0});
                    done += nb;
                }
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        int64_t batchIdx = 0;
        // [A5-opt r6] 蛇形交错 chunk 循环：每 chunk ≤ CHUNK=64 行 ≤ W，单轮 i 侧载入即可
        //（原 rowsPerCore 连续分片 + rs 子块循环废除）
        for (int64_t rd = 0; rd * B < nChunks_; rd++) {
            const int64_t base = rd * B;
            const int64_t ck = (rd % 2 == 0) ? (base + core) : (base + (B - 1 - core));
            if (ck >= nChunks_) {
                continue;
            }
            const int64_t r0 = ck * CHUNK;
            const int64_t rsb = (ck == nChunks_ - 1) ? tailRows_ : CHUNK;
            for (int col = 0; col < 6; col++) {
                const uint32_t bytes = static_cast<uint32_t>(((rsb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                DataCopyPad(iBufs_.Get<float>()[col * CHUNK], soaGm_[col * N_sa_ + r0],
                            DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);

            for (int64_t cb = 0; cb < nColBlocks_; cb++) {
                const int64_t c0 = cb * W_;
                const int64_t wb = (c0 + W_ < N_) ? W_ : (N_ - c0);
                // 上一列块/上一子块 V 对 jBufs 读毕 -> 本轮 MTE2 可重写 jBufs（恒做，首次为空同步）
                SetFlag<HardEvent::V_MTE2>(evVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                for (int col = 0; col < 6; col++) {
                    const uint32_t bytes = static_cast<uint32_t>(((wb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                    DataCopyPad(jBufs_.Get<float>()[col * W_], soaGm_[col * N_sa_ + c0],
                                DataCopyExtParams{1, bytes, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V_);
                WaitFlag<HardEvent::MTE2_V>(evMte2V_);

                const float bLo = bc.GetValue(static_cast<int32_t>((c0 / W_) * 2));
                const float bHi = bc.GetValue(static_cast<int32_t>((c0 / W_) * 2) + 1);
                // [opt-codeblk] codeF 单调 ⇒ 列块 code 区间为 [bLo,bHi]；bLo==bHi 表示整块同组，
                // 进入本块的行必有 gi==bLo==bHi ⇒ jCode==gi 恒真 ⇒ 每行可整段省 CompareScalar+And。
                const bool blockSameCode = (bLo == bHi);
                for (int64_t k = 0; k < rsb; k += MASK_BATCH) {
                    const int64_t bk = (k + MASK_BATCH < rsb) ? MASK_BATCH : (rsb - k);
                    // [ping-pong] 复用本批 buffer 前，等其 2 批前的 MTE3 存储完成
                    if (batchIdx >= 2) {
                        if ((batchIdx & 1) == 0) {
                            WaitFlag<HardEvent::MTE3_V>(evM3a_);
                        } else {
                            WaitFlag<HardEvent::MTE3_V>(evM3b_);
                        }
                    }
                    const int64_t par = batchIdx & 1;
                    // [opt-r9c] 本批已计算行位图（对角 + coderange 双守卫通过），落盘侧复用
                    // 判定，省去每(行×列块) 1 次 iCode.GetValue 标量重读
                    uint8_t done = 0;
                    for (int64_t b = 0; b < bk; b++) {
                        const int64_t i = r0 + k + b;
                        if (c0 + wb <= i + 1) {
                            continue; // [A5-fix r5] 对角线左侧整块：贪心只消费 j > i，跳算跳存
                        }
                        const float x1i = iX1.GetValue(k + b);
                        const float y1i = iY1.GetValue(k + b);
                        const float x2i = iX2.GetValue(k + b);
                        const float y2i = iY2.GetValue(k + b);
                        const float ai = iA.GetValue(k + b);
                        const float gi = iCode.GetValue(k + b);
                        // [opt-coderange] 行 code 不在本列块 code 区间 → 全跨组；预清零后直接跳过
                        if (gi < bLo || gi > bHi) {
                            continue;
                        }
                        // [opt-rowstart] 贪心只消费 j > i：把本行列起点下取整到 256 列（=32B 位图边界，
                        // 保证 MTE3 落盘地址 32B 对齐），整段跳过对角线左下的冗余 lane。跳过的列
                        // 均 ≤ i，掩码已被 [opt-prezero] 预清零且贪心永不消费，语义等价。
                        // lane 收益（三角+分组裁剪后复算）：单类 −8.3%、5 类大 −23.8%、5 类小 −34.3%。
                        int64_t dlt = i + 1 - c0;
                        if (dlt < 0) {
                            dlt = 0;
                        }
                        dlt = (dlt >> 8) << 8;
                        const int64_t wbE = wb - dlt;
                        if (wbE <= 0) {
                            continue; // 理论上不可达（上面的整块守卫已保证 dlt < wb）
                        }
                        const int64_t byteOff = dlt >> 3;
                        const int64_t maskBytesE = (wbE + 7) / 8;
                        const uint32_t storeBytesE = static_cast<uint32_t>((maskBytesE + 31) / 32 * 32);
                        const int32_t wbE32 = static_cast<int32_t>(wbE);
                        const int32_t dlt32 = static_cast<int32_t>(dlt);
                        LocalTensor<uint8_t> mA = maskOut[static_cast<int32_t>(
                            par * MASK_BATCH * (W_ / 8) + b * (W_ / 8) + byteOff)];
                        done |= static_cast<uint8_t>(1u << b); // [opt-r9c] 双守卫通过 → 需落盘
                        if (storeBytesE > static_cast<uint32_t>(maskBytesE)) {
                            // [A5-opt r7] 末段 32B 取整尾段清零：Compare/CompareScalar 写 ceil(wbE/8) 字节
                            //（P13 实测末字节高位补 0），但 storeBytesE 32B 取整的尾段仍是 staging
                            // 陈旧数据；落盘后会被贪心 Or 进 removed → 伪抑制。清零用 Compare-LT 自零
                            //（0<0 恒假 → 全 0x00，P2/P3 已实证的 u8 输出原语；Duplicate<u8>
                            // count=128 未实证，勿用）。
                            Compare(mA, zeroAll_, zeroAll_, CMPMODE::LT,
                                    static_cast<int32_t>(storeBytesE * 8));
                        }
                        // [opt-scalar-fuse] 7 处 Duplicate(bcast,标量)+向量op 融合为标量版
                        // 向量指令（Maxs/Mins/Adds/Muls/CompareScalar）：fp32 max/min/add/mul
                        // 与比较均为交换律安全（同操作数、同舍入，逐位等价；非 FMA 类变换），
                        // 主链 27→20 条、删 2 个 4KB UB buffer。API 先例：delta2bbox:380-392
                        //（Maxs/Mins）、本仓 Muls×202/Adds×64；CompareScalar 的 packed-u8
                        // 位掩码输出与 Compare 同构（farthest_point_sampling Compares→Select）。
                        Maxs(t0, jX1[dlt32], x1i, wbE32);
                        Mins(t1, jX2[dlt32], x2i, wbE32);
                        Sub(iw, t1, t0, wbE32);
                        if (!offZero) {
                            Adds(iw, iw, offsetF_, wbE32); // [opt-offzero] offset=0 时恒等，整段省
                        }
                        Max(iw, iw, zeroAll, wbE32);
                        Maxs(t0, jY1[dlt32], y1i, wbE32);
                        Mins(t1, jY2[dlt32], y2i, wbE32);
                        Sub(ih, t1, t0, wbE32);
                        if (!offZero) {
                            Adds(ih, ih, offsetF_, wbE32); // [opt-offzero]
                        }
                        Max(ih, ih, zeroAll, wbE32);
                        Mul(inter, iw, ih, wbE32);
                        Adds(unionT, jA[dlt32], ai, wbE32);
                        Sub(unionT, unionT, inter, wbE32);
                        Muls(thrUnion, unionT, thr_, wbE32);
                        // [A5-opt r7] 多条件在 packed-bitmask 域合并（u8-probe 实锤语义自洽）：
                        // Compare 输出字节位掩码，And<u8> 按字节 bitwise = 元素级 AND。
                        // [opt-unguard] 原 union>0 守卫冗余：inter ≤ min(ai,aj) ⇒ union = ai+aj−inter
                        // ≥ 0，且 union==0 ⇒ ai=aj=inter=0 ⇒ (inter > thr*union) 恒假；故删 1 条
                        // Compare + 1 条 And（含 FP32 舍入路径，见专刊证明）。主判据直接落 mA。
                        Compare(mA, inter, thrUnion, CMPMODE::GT, wbE32);
                        if (!blockSameCode) {
                            // [opt-codeblk] 仅跨组边界的混合列块需要逐元素 jCode==gi 门控；
                            // CompareScalar 末字节高位同样补 0，与主判据位掩码对齐。
                            CompareScalar(maskTmp, jCode[dlt32], gi, CMPMODE::EQ, wbE32);
                            And<uint8_t>(mA, mA, maskTmp, static_cast<int32_t>(maskBytesE));
                        }
                        // [A5-opt r8] 零掩码累加：仅已计算行精确 Or 进 acc[byteOff..]
                        //（按 batch Or 整个 parity 区会被跳过行/未满批次的陈旧槽位污染 → 直通永不触发）
                        LocalTensor<uint8_t> accO = acc[static_cast<int32_t>(byteOff)];
                        Or<uint8_t>(accO, accO, mA, static_cast<int32_t>(maskBytesE));
                    }
                    // 本批 V 写毕 -> MTE3 可读
                    SetFlag<HardEvent::V_MTE3>(evVMTE3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
                    for (int64_t b = 0; b < bk; b++) {
                        if (!((done >> b) & 1)) {
                            continue; // [opt-r9c] 复用计算侧判定位图（对角+coderange），省 1 次 iCode.GetValue
                        }
                        const int64_t i = r0 + k + b;
                        int64_t dlt = i + 1 - c0;
                        if (dlt < 0) {
                            dlt = 0;
                        }
                        dlt = (dlt >> 8) << 8;
                        const int64_t wbE = wb - dlt;
                        const int64_t maskBytesE = (wbE + 7) / 8;
                        const uint32_t storeBytesE = static_cast<uint32_t>((maskBytesE + 31) / 32 * 32);
                        LocalTensor<uint8_t> mA = maskOut[static_cast<int32_t>(
                            par * MASK_BATCH * (W_ / 8) + b * (W_ / 8) + (dlt >> 3))];
                        // UB -> GM 3 参形式（packed-bitmask 掩码行，行宽 N_padBm 字节；起点 32B 对齐）
                        DataCopyPad(maskGm_[i * N_padBm_ + ((c0 + dlt) >> 3)], mA,
                                    DataCopyExtParams{1, storeBytesE, 0, 0, 0});
                    }
                    if (par == 0) {
                        SetFlag<HardEvent::MTE3_V>(evM3a_);
                    } else {
                        SetFlag<HardEvent::MTE3_V>(evM3b_);
                    }
                    batchIdx++;
                }
            }
        }
        // 收尾：两个 parity 各自最后一批若存在未消费的 Set，需 drain（保证全部掩码 MTE3 落盘，
        // SyncAll 前可见）。pending_p = (batchIdx > p)，见分批 ping-pong 结构。
        if (batchIdx > 0) {
            WaitFlag<HardEvent::MTE3_V>(evM3a_);
        }
        if (batchIdx > 1) {
            WaitFlag<HardEvent::MTE3_V>(evM3b_);
        }
        // [A5-opt r8] 本核掩码全零判定（标量扫 acc，首非零即止）→ 写 flag 槽 byte16：
        // 1=本核掩码全零。SyncAll#2 后由 core0 汇总判定零掩码直通。
        // [opt-acczero] 扫描上界由 MASK_BATCH*(W/8)=1024 收紧到 accBytes（acc 实际被 Or
        // 的范围）：原上界 7/8 是从未写入的未初始化字节——全零档必须扫满 1024 次 GetValue
        // 且结果受 UB 残值影响。
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        uint8_t anyNZ = 0;
        for (int64_t i = 0; i < accBytes && anyNZ == 0; i++) {
            if (acc.GetValue(i) != 0) anyNZ = 1;
        }
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        for (int64_t j = 0; j < 32; j++) {
            flag.SetValue(j, 0);
        }
        flag.SetValue(16, anyNZ == 0 ? 1 : 0);
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        DataCopyPad(flagGm_[core * 32], flag, DataCopyExtParams{1, MIN_BUF_BYTES, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // [A5-opt r8] 零掩码汇总判定（core0）：读全部 per-core flag 槽 byte16，全 1 → 掩码全零
    __aicore__ inline bool ZeroMaskFastCheck()
    {
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        const uint32_t bytes = static_cast<uint32_t>(((blockDim_ * 32) + 255) / 256 * 256);
        DataCopyPad(flag, flagGm_[0], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        for (uint32_t c = 0; c < blockDim_; c++) {
            if (flag.GetValue(c * 32 + 16) == 0) {
                return false;
            }
        }
        return true;
    }

    // [A5-opt r8] 零掩码直通输出：keep[i]=i（输入已按 score 降序的 kernel 契约下与完整贪心
    // 逐位一致），num_out=N。512×8B 分块 SetValue + 单次 DMA。
    __aicore__ inline void FastPathOut()
    {
        LocalTensor<int64_t> seq = keepStageBuf_.Get<int64_t>();
        constexpr int64_t FP_BATCH = 512;
        for (int64_t base = 0; base < N_; base += FP_BATCH) {
            const int64_t cnt = (base + FP_BATCH <= N_) ? FP_BATCH : (N_ - base);
            for (int64_t j = 0; j < cnt; j++) {
                seq.SetValue(j, base + j);
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[base], seq,
                        DataCopyExtParams{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(N_);
    }

    // 阶段B：贪心 keep（core0）。[A5-opt r7] removed 为 packed-bitmask（u8，N_padBm 字节）：
    // 每保留行载其掩码行位掩码（N_padBm 字节，v1 byte 语义的 1/8 流量），Or<u8> 累加
    //（bitwise 与元素级 OR 等价，P5 探测实证）；判定改位提取 removed[i>>3]>>（i&7）&1。
    // [A5-fix r5] keep 批量暂存（512×8B 整块 MTE3）：keep 写同步对数由每行 2 对降为每 512 行 1 对。
    __aicore__ inline void GreedyPhaseB()
    {
        LocalTensor<uint8_t> removed = removedBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> rowMask = maskRowBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> prefBuf = prefetchBuf_.Get<uint8_t>();
        LocalTensor<int64_t> keepStg = keepStageBuf_.Get<int64_t>();
        LocalTensor<int64_t> keepL = keep64Buf_.Get<int64_t>(); // 尾部 -1 残差暂存
        constexpr int64_t KEEP_BATCH = 512;
        // [A5-opt r7] removed 清零：Duplicate<u8>（v1 同式，build-1 本机已实证；勿用大 count
        // Compare 清零——zeroAll_ 仅 W_ 元素，count 超限即 UB 越界读 → vector core exception）
        Duplicate<uint8_t>(removed, static_cast<uint8_t>(0), static_cast<int32_t>(N_padBm_));
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        int64_t keepCnt = 0;
        int64_t stgCnt = 0;
        // [A5-opt r8] 1 深预取：双缓冲交替（rowMask=偶行 / prefBuf=奇行），行 i 的载入在
        // 行 i-1 处理期间完成，MTE2 载入延迟退出关键路径。
        // [opt-r9a] removed 行跳过预取：决策点上 removed 位已置 1 的行必被抑制、其掩码行
        // 永不被消费（仅保留行才 Or 进 removed）→ 跳过该行 MTE2 预取。贪心 GM 读由
        // N×N_padBm 降至 ≈M×N_padBm（单类 keep≈0.1 时 -90%，5 类 keep≈0.6 时 -39%）。
        // 语义边界：removed 位只会 0→1，决策时为 0 的行仍可能被行 i 抑制 → 照常载入
        //（保守不漏，与旧行为一致）；Set/Wait 经 `issued` 严格 1:1 成对跳过，事件计数不破坏。
        DataCopyPad(rowMask, maskGm_[0], DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        bool issued = true; // 行 0 已预载（removed[0] 恒 0，必被消费）
        for (int64_t i = 0; i < N_; i++) {
            // [opt-r9a-fix] 判定与预取决策共用同一次字节读：bit i 与 bit i+1 通常同字节
            //（i%8==7 时 i+1 落入下一字节补一次读），恢复每行 1 次标量读的旧成本——
            // 11-29 同 shape 回放实测每行 2 次读使 5 类档 scalar +22~30ns/行（core0 串行
            // 路径净负）。对齐 cannbot-knowledge nms_950 卡 K-005 经验：参考实现的 alive
            // 判定即 1 字节直读（alive[pos]），标量热路径避免重复 UB 读
            //（doc-id: ops/ascendc/operators/direct/cv/image/nms_950.md）。
            const int32_t byteIdx = static_cast<int32_t>(i >> 3);
            const uint8_t byteI = removed.GetValue(byteIdx);
            const bool curRemoved = ((byteI >> (i & 7)) & 1) != 0;
            bool nextRemoved = false;
            if (i + 1 < N_) {
                if (((i + 1) >> 3) == byteIdx) {
                    nextRemoved = ((byteI >> ((i + 1) & 7)) & 1) != 0;
                } else {
                    nextRemoved =
                        ((removed.GetValue(static_cast<int32_t>((i + 1) >> 3)) >> ((i + 1) & 7)) & 1) != 0;
                }
            }
            if (issued) {
                WaitFlag<HardEvent::MTE2_V>((i & 1) ? evMte2V2_ : evMte2V_);
            }
            // 预取行 i+1：仅当其 removed 位已确定置位时跳过（位只会 0→1，当前为 0 仍可能
            // 被行 i 抑制 → 照常载入，保守不漏；与旧版一致）
            bool nextIssued = false;
            if (i + 1 < N_ && !nextRemoved) {
                DataCopyPad((i + 1) & 1 ? prefBuf : rowMask, maskGm_[(i + 1) * N_padBm_],
                            DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>((i + 1) & 1 ? evMte2V2_ : evMte2V_);
                nextIssued = true;
            }
            if (curRemoved) {
                issued = nextIssued;
                continue;
            }
            keepStg.SetValue(stgCnt, static_cast<int64_t>(i));
            stgCnt++;
            keepCnt++;
            if (stgCnt == KEEP_BATCH) {
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt - KEEP_BATCH], keepStg,
                            DataCopyExtParams{1, static_cast<uint32_t>(KEEP_BATCH * sizeof(int64_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                stgCnt = 0;
            }
            Or<uint8_t>(removed, removed, (i & 1) ? prefBuf : rowMask, static_cast<int32_t>(N_padBm_));
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            issued = nextIssued;
        }
        // 尾批 flush（残段 8~4088B，均在实证可用 MTE3 段）
        if (stgCnt > 0) {
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[keepCnt - stgCnt], keepStg,
                        DataCopyExtParams{1, static_cast<uint32_t>(stgCnt * sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            stgCnt = 0;
        }
        // [P1] keep[M..N) 填 -1：device 端掩码切分契约（Python 侧 `keep >= 0` 零同步取有效段）。
        // 32*8B=256B 块填充（negBuf 复用 maskRowBuf_，Init 已保证 ≥256B）+ 尾部逐 8B 补齐。
        const int64_t tail = N_ - keepCnt;
        if (tail > 0) {
            LocalTensor<int64_t> negBuf = maskRowBuf_.Get<int64_t>();
            constexpr int64_t NEG_CHUNK = 32;
            for (int64_t q = 0; q < NEG_CHUNK; q++) {
                negBuf.SetValue(q, static_cast<int64_t>(-1));
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_); // 标量写 negBuf 毕 -> MTE3 可读
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            int64_t off = 0;
            for (; off + NEG_CHUNK <= tail; off += NEG_CHUNK) {
                DataCopyPad(keepGm_[keepCnt + off], negBuf,
                            DataCopyExtParams{1, static_cast<uint32_t>(NEG_CHUNK * sizeof(int64_t)), 0, 0, 0});
            }
            for (; off < tail; off++) {
                keepL.SetValue(0, static_cast<int64_t>(-1));
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt + off], keepL,
                            DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_); // keepL 复用前确认 MTE3 读毕
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 大块 -1 存储落盘（残差已逐项等毕则幂等）
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(keepCnt);
    }

    __aicore__ inline void WriteNumOut(int64_t keepCnt)
    {
        LocalTensor<int64_t> numOutLocal = numOutBuf_.Get<int64_t>();
        numOutLocal.SetValue(0, keepCnt);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams ext{1, sizeof(int64_t), 0, 0, 0};
        DataCopyPad(numOutGm_, numOutLocal, ext);
    }


    // ============ [V2 mode=4] group-parallel NMS ============
    // Input contract (binding gOrder): idxs ascending, score-desc within each run.
    // Each core owns groups (gi % launchedBD_ == GetBlockIdx()); per group the mode=2 vector
    // pipeline runs scoped to the slice with blockDim_=1, core param 0:
    //   soaGm_/maskGm_/flagGm_ = per-core workspace slot (Init); boxes/idxs/keep re-pointed.
    // keep values are GLOBAL gOrder positions (s + local); slot tail [keepCnt, n) = -1.
    // num_out = sum of per-core totals via cntGm_ + SyncAll (core0 reads/sums).
    // Anomaly (idx outside [0,2^24) or any group > MAX_GROUP_CAP): keep-all, never triggered
    // under the <=nms_pre-sized-group contract.
    __aicore__ inline void GroupWriteAll(int64_t s, int64_t n)
    {
        LocalTensor<int64_t> seq = keepStageBuf_.Get<int64_t>();
        constexpr int64_t FP_BATCH = 512;
        for (int64_t base = 0; base < n; base += FP_BATCH) {
            const int64_t cnt = (base + FP_BATCH <= n) ? FP_BATCH : (n - base);
            for (int64_t j = 0; j < cnt; j++) {
                seq.SetValue(j, s + base + j);
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[base], seq,
                        DataCopyExtParams{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
    }

    // GreedyPhaseB variant (group scope): keep values = i + s; -1 tail within slot;
    // returns keepCnt (WriteNumOut deferred to core0 aggregate).
    __aicore__ inline int64_t GroupGreedy(int64_t s)
    {
        LocalTensor<uint8_t> removed = removedBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> rowMask = maskRowBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> prefBuf = prefetchBuf_.Get<uint8_t>();
        LocalTensor<int64_t> keepStg = keepStageBuf_.Get<int64_t>();
        LocalTensor<int64_t> keepL = keep64Buf_.Get<int64_t>();
        constexpr int64_t KEEP_BATCH = 512;
        Duplicate<uint8_t>(removed, static_cast<uint8_t>(0), static_cast<int32_t>(N_padBm_));
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        int64_t keepCnt = 0;
        int64_t stgCnt = 0;
        DataCopyPad(rowMask, maskGm_[0],
                    DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        // [opt-r9a] 与 GreedyPhaseB 同构：removed 位已置 1 的行跳过掩码行预取，
        // Set/Wait 经 `issued` 1:1 成对跳过（事件计数不破坏）；
        // [opt-r9a-fix] 判定与决策共用同一次字节读（每行 1 次标量读，见 GreedyPhaseB 注释）
        bool issued = true; // 行 0 已预载
        for (int64_t i = 0; i < N_; i++) {
            const int32_t byteIdx = static_cast<int32_t>(i >> 3);
            const uint8_t byteI = removed.GetValue(byteIdx);
            const bool curRemoved = ((byteI >> (i & 7)) & 1) != 0;
            bool nextRemoved = false;
            if (i + 1 < N_) {
                if (((i + 1) >> 3) == byteIdx) {
                    nextRemoved = ((byteI >> ((i + 1) & 7)) & 1) != 0;
                } else {
                    nextRemoved =
                        ((removed.GetValue(static_cast<int32_t>((i + 1) >> 3)) >> ((i + 1) & 7)) & 1) != 0;
                }
            }
            if (issued) {
                WaitFlag<HardEvent::MTE2_V>((i & 1) ? evMte2V2_ : evMte2V_);
            }
            bool nextIssued = false;
            if (i + 1 < N_ && !nextRemoved) {
                DataCopyPad((i + 1) & 1 ? prefBuf : rowMask, maskGm_[(i + 1) * N_padBm_],
                            DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>((i + 1) & 1 ? evMte2V2_ : evMte2V_);
                nextIssued = true;
            }
            if (curRemoved) {
                issued = nextIssued;
                continue;
            }
            keepStg.SetValue(stgCnt, static_cast<int64_t>(i) + s);
            stgCnt++;
            keepCnt++;
            if (stgCnt == KEEP_BATCH) {
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt - KEEP_BATCH], keepStg,
                            DataCopyExtParams{1, static_cast<uint32_t>(KEEP_BATCH * sizeof(int64_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                stgCnt = 0;
            }
            Or<uint8_t>(removed, removed, (i & 1) ? prefBuf : rowMask, static_cast<int32_t>(N_padBm_));
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            issued = nextIssued;
        }
        if (stgCnt > 0) {
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[keepCnt - stgCnt], keepStg,
                        DataCopyExtParams{1, static_cast<uint32_t>(stgCnt * sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            stgCnt = 0;
        }
        const int64_t tail = N_ - keepCnt;
        if (tail > 0) {
            LocalTensor<int64_t> negBuf = maskRowBuf_.Get<int64_t>();
            constexpr int64_t NEG_CHUNK = 32;
            for (int64_t q = 0; q < NEG_CHUNK; q++) {
                negBuf.SetValue(q, static_cast<int64_t>(-1));
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            int64_t off = 0;
            for (; off + NEG_CHUNK <= tail; off += NEG_CHUNK) {
                DataCopyPad(keepGm_[keepCnt + off], negBuf,
                    DataCopyExtParams{1, static_cast<uint32_t>(NEG_CHUNK * sizeof(int64_t)), 0, 0, 0});
            }
            for (; off < tail; off++) {
                keepL.SetValue(0, static_cast<int64_t>(-1));
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt + off], keepL,
                    DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_);
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        return keepCnt;
    }

    // Own-slot zero-mask check (MaskCompute(0) wrote flagGm_[0] within this core's slot):
    // byte +16 == 1  <=>  all mask rows zero  <=>  no suppression  <=>  keep all.
    __aicore__ inline bool GroupZeroCheck()
    {
        LocalTensor<uint8_t> fg = flagBuf_.Get<uint8_t>();
        DataCopyPad(fg, flagGm_[0], DataCopyExtParams{1, MIN_BUF_BYTES, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        return fg.GetValue(16) != 0;
    }

    __aicore__ inline void ProcessGroup(int64_t s, int64_t n)
    {
        if (n <= 0) return;
        if (keepAll4_ || n > MAX_GROUP_CAP) {
            GroupWriteAll(s, n);
            myKeepTotal_ += n;
            return;
        }
        // scope vector pipeline to group slice
        N_ = n;
        N_sa_ = (n + 7) / 8 * 8;
        N_padBm_ = ((n + 7) / 8 + 31) / 32 * 32;
        nColBlocks_ = static_cast<uint32_t>((n + W_ - 1) / W_);
        rowsPerCore_ = n;
        nChunks_ = static_cast<uint32_t>((n + CHUNK - 1) / CHUNK);
        tailRows_ = n - static_cast<int64_t>(nChunks_ - 1) * CHUNK;
        blockDim_ = 1;
        boxesGm_.SetGlobalBuffer(boxesBaseRaw_ + s * 4, static_cast<size_t>(n) * 4);
        idxsGm_.SetGlobalBuffer(idxsBaseRaw_ + s, static_cast<size_t>(n));
        keepGm_.SetGlobalBuffer(keepBaseRaw_ + s, static_cast<size_t>(n));
        BuildSoA(0);
        PipeBarrier<PIPE_ALL>(); // [V2-fix] MTE3 SoA writes must land before MaskCompute MTE2 reads (mode=2 uses SyncAll here)
        MaskCompute(0);
        PipeBarrier<PIPE_ALL>(); // [V2-fix] mask-row+flag MTE3 writes must land before ZeroCheck/Greedy reads
        if (GroupZeroCheck()) {
            GroupWriteAll(s, n);
            myKeepTotal_ += n;
        } else {
            myKeepTotal_ += GroupGreedy(s);
        }
    }

    __aicore__ inline void GroupParallelProcess()
    {
        const int64_t total = N_;
        const int64_t bd = launchedBD_;
        const int64_t core = static_cast<int64_t>(GetBlockIdx());
        myKeepTotal_ = 0;
        keepAll4_ = false;
        // ---- pass 1: domain + over-cap scan (chunked UB reads, no per-element GM) ----
        {
            LocalTensor<int64_t> sc = scanIdxBuf_.Get<int64_t>();
            constexpr int64_t SCHUNK = 1024;
            int64_t prev = -1;
            bool first = true;
            int64_t runLen = 0;
            for (int64_t off = 0; off < total; off += SCHUNK) {
                const int64_t m = (off + SCHUNK <= total) ? SCHUNK : (total - off);
                DataCopyPad(sc, idxScanGm_[off],
                            DataCopyExtParams{1, static_cast<uint32_t>(m * sizeof(int64_t)), 0, 0, 0},
                            DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                for (int64_t j = 0; j < m; j++) {
                    const int64_t v = sc.GetValue(j);
                    if (v < 0 || v >= IDX_DOMAIN) keepAll4_ = true;
                    if (first) { first = false; prev = v; runLen = 1; continue; }
                    if (v != prev) {
                        if (runLen > MAX_GROUP_CAP) keepAll4_ = true;
                        prev = v; runLen = 1;
                    } else {
                        runLen++;
                    }
                }
            }
            if (runLen > MAX_GROUP_CAP) keepAll4_ = true;
        }
        // ---- pass 2: re-scan boundaries; own groups by (gi % bd) ----
        {
            LocalTensor<int64_t> sc = scanIdxBuf_.Get<int64_t>();
            constexpr int64_t SCHUNK = 1024;
            int64_t prev = -1;
            bool first = true;
            int64_t gi = 0;
            int64_t gStart = 0;
            for (int64_t off = 0; off < total; off += SCHUNK) {
                const int64_t m = (off + SCHUNK <= total) ? SCHUNK : (total - off);
                DataCopyPad(sc, idxScanGm_[off],
                            DataCopyExtParams{1, static_cast<uint32_t>(m * sizeof(int64_t)), 0, 0, 0},
                            DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                for (int64_t j = 0; j < m; j++) {
                    const int64_t pos = off + j;
                    const int64_t v = sc.GetValue(j);
                    if (first) { first = false; prev = v; continue; }
                    if (v != prev) {
                        if ((gi % bd) == core) ProcessGroup(gStart, pos - gStart);
                        gi++;
                        gStart = pos;
                        prev = v;
                    }
                }
            }
            if (!first && (gi % bd) == core) ProcessGroup(gStart, total - gStart);
        }
        // ---- per-core total -> cntGm_; barrier; core0 sums -> num_out ----
        {
            LocalTensor<int64_t> cbuf = numOutBuf_.Get<int64_t>();
            cbuf.SetValue(0, myKeepTotal_);
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(myCntGm_, cbuf,
                        DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        SyncAll();
        if (GetBlockIdx() == 0) {
            LocalTensor<int64_t> sc = scanIdxBuf_.Get<int64_t>();
            DataCopyPad(sc, cntGm_[0],
                        DataCopyExtParams{1, static_cast<uint32_t>(bd * sizeof(int64_t)), 0, 0, 0},
                        DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            int64_t totalKept = 0;
            for (int64_t c = 0; c < bd; c++) totalKept += sc.GetValue(c);
            WriteNumOut(totalKept);
        }
    }

    // SCALAR 兜底：O(N^2) 全标量贪心，保持旧版语义（含 UB 常驻缓存档位，域门失败时关闭缓存）
    __aicore__ inline void ScalarProcess()
    {
        LocalTensor<uint8_t> suppBUbf = suppBuf_.Get<uint8_t>();
        LocalTensor<float> rowLocal = rowBuf_.Get<float>();
        LocalTensor<int64_t> idx64Local = tempBuf_.Get<int64_t>();
        LocalTensor<int64_t> keep64Local = keep64Buf_.Get<int64_t>();
        const int64_t n = N_;
        for (int64_t i = 0; i < n; i++) {
            suppBUbf.SetValue(i, static_cast<uint8_t>(0));
        }
        LocalTensor<float> boxesUbf;
        LocalTensor<int32_t> idxI32Ubf;
        bool boxesCached = false;
        bool idxCached = false;
        if (scalarCache_ == 1 || scalarCache_ == 2) {
            boxesUbf = boxesUBuf_.Get<float>();
            for (int64_t c = 0; c < nChunks_; c++) {
                const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
                uint32_t bytes = static_cast<uint32_t>(rows * 4 * sizeof(float));
                if (bytes < MIN_BUF_BYTES) {
                    bytes = MIN_BUF_BYTES;
                }
                DataCopyPad(boxesUbf[c * CHUNK * 4], boxesGm_[c * CHUNK * 4], DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            boxesCached = true;
        }
        if (scalarCache_ == 1 || scalarCache_ == 3) {
            idxI32Ubf = idxI32Buf_.Get<int32_t>();
            LocalTensor<int64_t> scan64Local = scanBuf_.Get<int64_t>();
            idxCached = true;
            int64_t prevIdx = -1;
            for (int64_t c = 0; c < nChunks_ && idxCached; c++) {
                const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
                uint32_t bytes = static_cast<uint32_t>(rows * sizeof(int64_t));
                if (bytes < MIN_BUF_BYTES) {
                    bytes = MIN_BUF_BYTES;
                }
                DataCopyPad(scan64Local, idxsGm_[c * CHUNK], DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t v = scan64Local.GetValue(r);
                    if (v < 0 || v >= (1LL << 31)) {
                        idxCached = false;
                        break;
                    }
                    if (v < prevIdx) {
                        idxNonDec_ = false;
                    } else {
                        prevIdx = v;
                    }
                    idxI32Ubf.SetValue(c * CHUNK + r, static_cast<int32_t>(v));
                }
            }
        }
        if (scalarCache_ >= 1) {
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        }
        DataCopyExtParams extRow{1, 2 * 4 * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyExtParams extIdx{1, 4 * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyExtParams extKeep1{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        int64_t keepCnt = 0;
        for (int64_t i = 0; i < n; i++) {
            if (suppBUbf.GetValue(i) != 0) {
                continue;
            }
            keep64Local.SetValue(0, static_cast<int64_t>(i));
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[keepCnt], keep64Local, extKeep1);
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            keepCnt++;
            float x1i, y1i, x2i, y2i;
            if (boxesCached) {
                x1i = boxesUbf.GetValue(i * 4 + 0);
                y1i = boxesUbf.GetValue(i * 4 + 1);
                x2i = boxesUbf.GetValue(i * 4 + 2);
                y2i = boxesUbf.GetValue(i * 4 + 3);
            } else {
                DataCopyPad(rowLocal, boxesGm_[i * 4], extRow, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                x1i = rowLocal.GetValue(0);
                y1i = rowLocal.GetValue(1);
                x2i = rowLocal.GetValue(2);
                y2i = rowLocal.GetValue(3);
            }
            int64_t idxI;
            if (idxCached) {
                idxI = static_cast<int64_t>(idxI32Ubf.GetValue(i));
            } else {
                DataCopyPad(idx64Local, idxsGm_[i], extIdx, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                idxI = idx64Local.GetValue(0);
            }
            float iwI = x2i - x1i + offsetF_;
            iwI = iwI > 0.0f ? iwI : 0.0f;
            float ihI = y2i - y1i + offsetF_;
            ihI = ihI > 0.0f ? ihI : 0.0f;
            const float ai = iwI * ihI;
            for (int64_t j = i + 1; j < n; j++) {
                if (suppBUbf.GetValue(j) != 0) {
                    continue;
                }
                int64_t idxJ;
                if (idxCached) {
                    idxJ = static_cast<int64_t>(idxI32Ubf.GetValue(j));
                } else {
                    DataCopyPad(idx64Local, idxsGm_[j], extIdx, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    idxJ = idx64Local.GetValue(0);
                }
                if (idxJ != idxI) {
                    if (idxCached && idxNonDec_) {
                        break;
                    }
                    continue;
                }
                float x1j, y1j, x2j, y2j;
                if (boxesCached) {
                    x1j = boxesUbf.GetValue(j * 4 + 0);
                    y1j = boxesUbf.GetValue(j * 4 + 1);
                    x2j = boxesUbf.GetValue(j * 4 + 2);
                    y2j = boxesUbf.GetValue(j * 4 + 3);
                } else {
                    DataCopyPad(rowLocal, boxesGm_[j * 4], extRow, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    x1j = rowLocal.GetValue(0);
                    y1j = rowLocal.GetValue(1);
                    x2j = rowLocal.GetValue(2);
                    y2j = rowLocal.GetValue(3);
                }
                float ixMin = x1i > x1j ? x1i : x1j;
                float ixMax = x2i < x2j ? x2i : x2j;
                float iyMin = y1i > y1j ? y1i : y1j;
                float iyMax = y2i < y2j ? y2i : y2j;
                float iw = ixMax - ixMin + offsetF_;
                iw = iw > 0.0f ? iw : 0.0f;
                float ih = iyMax - iyMin + offsetF_;
                ih = ih > 0.0f ? ih : 0.0f;
                const float inter = iw * ih;
                float iwJ = x2j - x1j + offsetF_;
                iwJ = iwJ > 0.0f ? iwJ : 0.0f;
                float ihJ = y2j - y1j + offsetF_;
                ihJ = ihJ > 0.0f ? ihJ : 0.0f;
                const float unionT = ai + iwJ * ihJ - inter;
                if (unionT > 0.0f && inter > thr_ * unionT) {
                    suppBUbf.SetValue(j, static_cast<uint8_t>(1));
                }
            }
        }
        // [P1 契约恢复（自 v2 精度优化版移植）] keep[M..N) 填 -1：csrc keep 张量全长 N
        // 为 at::zeros 预置 0，尾部残留 0 会被 `keep >= 0` 掩码误判为有效索引 0。
        // keep64Buf_ 64B = 8 × int64 作 -1 常量段整块 DMA 写出（块间内容不变无需逐块
        // 同步，尾块按剩余字节数收窄；残差 8~56B 与 8B/256B 段均在实证可用面）。
        const int64_t tail = n - keepCnt;
        if (tail > 0) {
            constexpr int64_t NEG_CHUNK = 8;
            for (int64_t q = 0; q < NEG_CHUNK; q++) {
                keep64Local.SetValue(q, static_cast<int64_t>(-1));
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_); // 标量写 -1 常量段毕 -> MTE3 可读
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            int64_t off = 0;
            for (; off + NEG_CHUNK <= tail; off += NEG_CHUNK) {
                DataCopyPad(keepGm_[keepCnt + off], keep64Local,
                    DataCopyExtParams{1, static_cast<uint32_t>(NEG_CHUNK * sizeof(int64_t)), 0, 0, 0});
            }
            if (off < tail) {
                DataCopyPad(keepGm_[keepCnt + off], keep64Local,
                    DataCopyExtParams{1, static_cast<uint32_t>((tail - off) * sizeof(int64_t)), 0, 0, 0});
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 尾部填充落盘闭环对
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(keepCnt);
    }

private:
    TPipe *pipe_ = nullptr;
    int64_t N_ = 0;
    int64_t N_pad_ = 0;
    int64_t N_sa_ = 0;
    int64_t N_padBm_ = 0; // [A5-opt r7] 掩码行宽（packed-bitmask 字节）= ceil(ceil(N/8)/32)*32
    int64_t nColBlocks_ = 0;
    int64_t W_ = 0;
    int64_t blockDim_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t nChunks_ = 0;
    int64_t tailRows_ = 0;
    float thr_ = 0.0f;
    float offsetF_ = 0.0f;
    uint32_t mode_ = 0;
    uint32_t scalarCache_ = 0;
    uint32_t probeMode_ = 0; // [u8-probe]
    bool idxNonDec_ = true;
    // [V2 mode=4] group-parallel state
    __gm__ float *boxesBaseRaw_ = nullptr;
    __gm__ int64_t *idxsBaseRaw_ = nullptr;
    __gm__ int64_t *keepBaseRaw_ = nullptr;
    GlobalTensor<int64_t> idxScanGm_;   // full-view idx (idxsGm_ re-pointed per group)
    GlobalTensor<int64_t> cntGm_;       // per-core keep totals
    GlobalTensor<int64_t> myCntGm_;
    __gm__ uint8_t *flags4_ = nullptr;
    __gm__ int64_t *cntBase_ = nullptr;
    int64_t launchedBD_ = 1;
    int64_t myKeepTotal_ = 0;
    bool keepAll4_ = false;

    GlobalTensor<float> boxesGm_;
    GlobalTensor<int64_t> idxsGm_;
    GlobalTensor<int64_t> keepGm_;
    GlobalTensor<int64_t> numOutGm_;
    GlobalTensor<float> soaGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<uint8_t> flagGm_;

    LocalTensor<float> zeroAll_;

    // VECTOR bitmask 路径缓冲
    TBuf<TPosition::VECCALC> soaBuildAos_;
    TBuf<TPosition::VECCALC> soaBuildIdx_;
    TBuf<TPosition::VECCALC> colWr_;
    TBuf<TPosition::VECCALC> iBufs_;
    TBuf<TPosition::VECCALC> jBufs_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> maskOutBuf_;
    TBuf<TPosition::VECCALC> maskTmp_;
    TBuf<TPosition::VECCALC> removedBuf_;
    TBuf<TPosition::VECCALC> maskRowBuf_;
    TBuf<TPosition::VECCALC> accBuf_;      // [A5-opt r8] 零掩码累加器
    TBuf<TPosition::VECCALC> prefetchBuf_; // [A5-opt r8] 贪心预取奇缓冲
    TBuf<TPosition::VECCALC> keepStageBuf_;
    TBuf<TPosition::VECCALC> flagBuf_;

    // SCALAR 兜底缓冲
    TBuf<TPosition::VECCALC> suppBuf_;
    TBuf<TPosition::VECCALC> rowBuf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> numOutBuf_;
    TBuf<TPosition::VECCALC> keep64Buf_;
    TBuf<TPosition::VECCALC> boxesUBuf_;
    TBuf<TPosition::VECCALC> idxI32Buf_;
    TBuf<TPosition::VECCALC> scanIdxBuf_; // [V2] chunked idx scan buffer (1024 x int64)
    TBuf<TPosition::VECCALC> scanBuf_;

    // [u8-probe] 探测缓冲
    TBuf<TPosition::VECCALC> pfaBuf_;
    TBuf<TPosition::VECCALC> pfbBuf_;
    TBuf<TPosition::VECCALC> pfcBuf_;
    TBuf<TPosition::VECCALC> puaBuf_;
    TBuf<TPosition::VECCALC> pubBuf_;
    TBuf<TPosition::VECCALC> pucBuf_;
    TBuf<TPosition::VECCALC> presBuf_;
    __gm__ uint8_t *wsProbe_ = nullptr;

    event_t evMte2S_ = static_cast<event_t>(0);
    event_t evMte2V_ = static_cast<event_t>(0);
    event_t evVMte2_ = static_cast<event_t>(0);
    event_t evVMTE3_ = static_cast<event_t>(0);
    event_t evMte3V_ = static_cast<event_t>(0);
    event_t evSMte3_ = static_cast<event_t>(0);
    event_t evVS_ = static_cast<event_t>(0);
    event_t evM3a_ = static_cast<event_t>(0);
    event_t evM3b_ = static_cast<event_t>(0);
    event_t evMte2V2_ = static_cast<event_t>(0); // [A5-opt r8] 预取奇缓冲 MTE2_V
};

extern "C" __global__ __aicore__ void batched_nms(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs,
                                                  GM_ADDR keep, GM_ADDR num_out, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
#if __CCE_AICORE__ == 310
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;
    KernelBatchedNms op(&pipe);
    op.Init(boxes, scores, idxs, keep, num_out, workspace, &tilingData);
    op.Process();
}
