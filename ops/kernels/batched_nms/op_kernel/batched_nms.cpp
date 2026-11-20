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
        scoresGm_ = (__gm__ float *)scores; // 主流程不读 scores：输入已按 (idx asc, score desc) 排序
        idxsGm_.SetGlobalBuffer((__gm__ int64_t *)idxs, static_cast<size_t>(N_));
        keepGm_.SetGlobalBuffer((__gm__ int64_t *)keep, static_cast<size_t>(N_));
        numOutGm_.SetGlobalBuffer((__gm__ int64_t *)numOut, 1);

        // workspace（入参即用户区基址）布局：
        //  [0, 6*N_sa*4)                            SoA: x1,y1,x2,y2,area,codeF（每列 N_sa 个 fp32）
        //  [6*N_sa*4, +N*N_padBm)                   packed-bitmask 掩码矩阵（N 行 × N_padBm 字节/行；
        //                                            N_padBm = ceil(ceil(N/8)/32)*32，块存储 32B 对齐）
        //  [.., ..+blockDim*32)                     per-core 域门 flags（每核 32B 槽位）
        N_padBm_ = ((N_ + 7) / 8 + 31) / 32 * 32;
        __gm__ uint8_t *ws = (__gm__ uint8_t *)workspace;
        soaGm_.SetGlobalBuffer((__gm__ float *)(ws + 0), static_cast<size_t>(6) * N_sa_);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4),
                                static_cast<size_t>(N_) * N_padBm_);
        flagGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 +
                                                   static_cast<size_t>(N_) * N_padBm_),
                                static_cast<size_t>(blockDim_) * 32 + 1);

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

        const int64_t suppBytes = (N_ + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES;
        pipe_->InitBuffer(suppBuf_, static_cast<uint32_t>(suppBytes));
        pipe_->InitBuffer(rowBuf_, 64);
        pipe_->InitBuffer(tempBuf_, 256);
        pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
        pipe_->InitBuffer(keep64Buf_, 64);

        if (mode_ == 2) {
            const uint32_t wb = static_cast<uint32_t>(W_ * sizeof(float));
            // [A5-opt r7] 掩码矩阵改 packed-bitmask 存储（u8-probe 实锤：Compare 的 u8 输出
            // = 每 8 元素压 1 字节 LSB-first 位掩码，And/Or<u8> 按字节 bitwise 与打包语义等价，
            // Compare→And 链自洽）。掩码行宽 N_padBm = ceil(ceil(N/8)/32)*32 字节——存储量为
            // v1 byte-mask 的 1/8、r6 float 的 1/32。W 回 1024，And/Or 计数改为 wb/8 字节。
            // 贪心：u8 Or 累加（bitmask 域）+ 位提取判定。全部原语经 P2/P4/P5 探测实证。
            pipe_->InitBuffer(soaBuildAos_, CHUNK * 16);
            pipe_->InitBuffer(soaBuildIdx_, CHUNK * 8);
            pipe_->InitBuffer(colWr_, 6 * CHUNK * 4);
            pipe_->InitBuffer(iBufs_, 6 * wb);
            pipe_->InitBuffer(jBufs_, 6 * wb);
            pipe_->InitBuffer(bcast_, wb);
            pipe_->InitBuffer(zeroBuf_, wb);
            pipe_->InitBuffer(offBuf_, wb);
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
            offAll_ = offBuf_.Get<float>();
            Duplicate(zeroAll_, 0.0f, W_);
            Duplicate(offAll_, offsetF_, W_);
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
        LocalTensor<float> iY1 = iBufs_.Get<float>()[W_];
        LocalTensor<float> iX2 = iBufs_.Get<float>()[2 * W_];
        LocalTensor<float> iY2 = iBufs_.Get<float>()[3 * W_];
        LocalTensor<float> iA = iBufs_.Get<float>()[4 * W_];
        LocalTensor<float> iCode = iBufs_.Get<float>()[5 * W_];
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
        LocalTensor<float> bcast = bcast_.Get<float>();
        LocalTensor<float> zeroAll = zeroAll_;
        LocalTensor<float> offAll = offAll_;
        LocalTensor<uint8_t> maskOut = maskOutBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> maskTmp = maskTmp_.Get<uint8_t>();
        LocalTensor<uint8_t> acc = accBuf_.Get<uint8_t>(); // [A5-opt r8] 零掩码累加器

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
                DataCopyPad(iBufs_.Get<float>()[col * W_], soaGm_[col * N_sa_ + r0],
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

                // [A5-opt r7] bitmask 字节数 = ceil(wb/8)（wb%8≠0 时末部分字节必须全部参与
                // And 门控与落盘——wb/8 下取整会导致末字节未门控/未存储，元素级错抑制）
                const int64_t maskBytes = (wb + 7) / 8;
                const uint32_t storeBytes = static_cast<uint32_t>((maskBytes + 31) / 32 * 32);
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
                        LocalTensor<uint8_t> mA = maskOut[par * MASK_BATCH * (W_ / 8) + b * (W_ / 8)];
                        if (storeBytes > static_cast<uint32_t>(maskBytes)) {
                            // [A5-opt r7] 末块（wb%256≠0）整槽清零：Compare 只写 floor(wb/8) 字节
                            //（P13 实锤末部分字节不写），storeBytes 32B 取整尾段的 staging 陈旧
                            // 数据落盘会被贪心 Or 进 removed → 伪抑制。清零用 Compare-LT 自零
                            //（0<0 恒假 → 全 0x00，P2/P3 已实证的 u8 输出原语；Duplicate<u8>
                            // count=128 未实证，勿用）。
                            Compare(mA, zeroAll_, zeroAll_, CMPMODE::LT,
                                    static_cast<int32_t>(storeBytes * 8));
                        }
                        Duplicate(bcast, x1i, wb);
                        Max(t0, bcast, jX1, wb);
                        Duplicate(bcast, x2i, wb);
                        Min(t1, bcast, jX2, wb);
                        Sub(iw, t1, t0, wb);
                        Add(iw, iw, offAll, wb);
                        Max(iw, iw, zeroAll, wb);
                        Duplicate(bcast, y1i, wb);
                        Max(t0, bcast, jY1, wb);
                        Duplicate(bcast, y2i, wb);
                        Min(t1, bcast, jY2, wb);
                        Sub(ih, t1, t0, wb);
                        Add(ih, ih, offAll, wb);
                        Max(ih, ih, zeroAll, wb);
                        Mul(inter, iw, ih, wb);
                        Duplicate(bcast, ai, wb);
                        Add(unionT, bcast, jA, wb);
                        Sub(unionT, unionT, inter, wb);
                        Duplicate(bcast, thr_, wb);
                        Mul(thrUnion, bcast, unionT, wb);
                        // [A5-opt r7] 三条件在 packed-bitmask 域合并（u8-probe 实锤语义自洽）：
                        // Compare 输出 wb/8 字节位掩码，And<u8> 按字节 bitwise = 元素级 AND；
                        // 主判据直接 Compare（与 golden 逐位同式），union<=0 或跨组 → 位清零。
                        Compare(maskTmp, inter, thrUnion, CMPMODE::GT, wb);
                        Compare(mA, unionT, zeroAll, CMPMODE::GT, wb);
                        And<uint8_t>(mA, mA, maskTmp, static_cast<int32_t>(maskBytes));
                        Duplicate(bcast, gi, wb);
                        Compare(maskTmp, jCode, bcast, CMPMODE::EQ, wb);
                        And<uint8_t>(mA, mA, maskTmp, static_cast<int32_t>(maskBytes));
                        // [A5-opt r8] 零掩码累加：仅已计算行精确 Or 进 acc[0..maskBytes)
                        //（按 batch Or 整个 parity 区会被跳过行/未满批次的陈旧槽位污染 → 直通永不触发）
                        Or<uint8_t>(acc, acc, mA, static_cast<int32_t>(maskBytes));
                    }
                    // 本批 V 写毕 -> MTE3 可读
                    SetFlag<HardEvent::V_MTE3>(evVMTE3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
                    for (int64_t b = 0; b < bk; b++) {
                        const int64_t i = r0 + k + b;
                        if (c0 + wb <= i + 1) {
                            continue; // [A5-fix r5] 与计算侧同一守卫：跳过块不落盘
                        }
                        LocalTensor<uint8_t> mA = maskOut[par * MASK_BATCH * (W_ / 8) + b * (W_ / 8)];
                        // UB -> GM 3 参形式（packed-bitmask 掩码行，行宽 N_padBm 字节）
                        DataCopyPad(maskGm_[i * N_padBm_ + c0 / 8], mA, DataCopyExtParams{1, storeBytes, 0, 0, 0});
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
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        uint8_t anyNZ = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(MASK_BATCH * (W_ / 8)) && anyNZ == 0; i++) {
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
        // 行 i-1 处理期间完成，MTE2 载入延迟退出关键路径。removed 行的投机载入作废（无消费）。
        // 事件按缓冲配对（evMte2V_=偶 / evMte2V2_=奇），Wait 恒执行（跳过会使事件计数失配）。
        DataCopyPad(rowMask, maskGm_[0], DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        for (int64_t i = 0; i < N_; i++) {
            if (i + 1 < N_) {
                DataCopyPad((i + 1) & 1 ? prefBuf : rowMask, maskGm_[(i + 1) * N_padBm_],
                            DataCopyExtParams{1, static_cast<uint32_t>(N_padBm_), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>((i + 1) & 1 ? evMte2V2_ : evMte2V_);
            }
            // [A5-opt r7] 位提取判定：元素 i 的抑制位 = removed[i/8] 的 bit(i%8)
            WaitFlag<HardEvent::MTE2_V>((i & 1) ? evMte2V2_ : evMte2V_);
            if ((removed.GetValue(static_cast<int32_t>(i >> 3)) >> (i & 7)) & 1) {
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

    GlobalTensor<float> boxesGm_;
    __gm__ float *scoresGm_ = nullptr;
    GlobalTensor<int64_t> idxsGm_;
    GlobalTensor<int64_t> keepGm_;
    GlobalTensor<int64_t> numOutGm_;
    GlobalTensor<float> soaGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<uint8_t> flagGm_;

    LocalTensor<float> zeroAll_;
    LocalTensor<float> offAll_;

    // VECTOR bitmask 路径缓冲
    TBuf<TPosition::VECCALC> soaBuildAos_;
    TBuf<TPosition::VECCALC> soaBuildIdx_;
    TBuf<TPosition::VECCALC> colWr_;
    TBuf<TPosition::VECCALC> iBufs_;
    TBuf<TPosition::VECCALC> jBufs_;
    TBuf<TPosition::VECCALC> bcast_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> offBuf_;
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
