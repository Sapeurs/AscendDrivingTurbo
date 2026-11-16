/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
constexpr int64_t CHUNK = 64;           // SoA 构建 / SCALAR 搬运粒度（行）
// [② 去fp32] 组号域门：int32 全域 [-2^31, 2^31) 精确向量化比较；域外（|idx| ≥ 2^31）回退 SCALAR
constexpr int64_t IDX_I32_MIN = -(1LL << 31);
constexpr int64_t IDX_I32_MAX = 1LL << 31; // 开区间上界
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
        stripeRows_ = tiling->stripeRows;
        // [① 两级] 掩码条带数/条带缓冲行数：workspace 只驻留一条带，O(N) 常数。
        // mode=1 / N=0 时 host 下发 stripeRows=0 → nStripes 置 0（防除零；SCALAR 路径不消费）
        nStripes_ = (stripeRows_ > 0) ? ((N_ + stripeRows_ - 1) / stripeRows_) : 0;
        maskRows_ = (N_ < stripeRows_) ? N_ : stripeRows_;
        nChunks_ = tiling->nChunks;
        tailRows_ = tiling->tailRows;
        thr_ = tiling->iouThreshold;
        offsetF_ = tiling->offsetF;
        mode_ = tiling->mode;
        scalarCache_ = tiling->scalarCache;

        boxesGm_.SetGlobalBuffer((__gm__ float *)boxes, static_cast<size_t>(N_) * 4);
        scoresGm_ = (__gm__ float *)scores; // 主流程不读 scores：输入已按 (idx asc, score desc) 排序
        idxsGm_.SetGlobalBuffer((__gm__ int64_t *)idxs, static_cast<size_t>(N_));
        keepGm_.SetGlobalBuffer((__gm__ int64_t *)keep, static_cast<size_t>(N_));
        numOutGm_.SetGlobalBuffer((__gm__ int64_t *)numOut, 1);

        // workspace（入参即用户区基址）布局（host 同式，漂移即越界）：
        //  [0, 6*N_sa*4)                        SoA: x1,y1,x2,y2,area（fp32×5 列）+ code（int32×1 列）
        //  [.., ..+maskRows*N_pad)              掩码条带（maskRows=min(N,stripe) 行 × N_pad 列）
        //  [.., ..+N_pad)                       removedGM（跨核 removed 镜像，256B 对齐区宽）
        //  [.., ..+blockDim*32)                 per-core 域门 flags（每核 32B 槽位）
        __gm__ uint8_t *ws = (__gm__ uint8_t *)workspace;
        soaGm_.SetGlobalBuffer((__gm__ float *)(ws + 0), static_cast<size_t>(5) * N_sa_);
        codeGm_.SetGlobalBuffer((__gm__ int32_t *)(ws + 5 * N_sa_ * 4), static_cast<size_t>(N_sa_));
        maskGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4),
                                static_cast<size_t>(maskRows_) * N_pad_);
        removedGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 + maskRows_ * N_pad_),
                                   static_cast<size_t>(N_pad_));
        flagGm_.SetGlobalBuffer(
            (__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 + maskRows_ * N_pad_ + N_pad_),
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

        if (N_ == 0) {
            pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
            return;
        }

        // 公共小缓冲（两模式共用）
        pipe_->InitBuffer(rowBuf_, 64);
        pipe_->InitBuffer(tempBuf_, 256);
        pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
        pipe_->InitBuffer(keep64Buf_, 64);

        if (mode_ == 2) {
            // [① 两级] 单 pool 分相别名（host vecNeed 同式，漂移即 UB 溢出）：
            //   阶段A（MaskCompute） iBufs/jBufs/bcast/zero/off/work/maskOut/maskTmp/remRead；
            //   阶段B（Consume）      removed[N_pad] + maskRow[N_pad]（与阶段A别名，分相使用，
            //                         跨相重写由 V_MTE2 / V_MTE3 显式门控，见各函数）；
            //   SCALAR 回退           supp[ceil32(N)]（域门失败时 scalarCache_=0 走 legacy DMA）。
            // pool 段偏移（字节计，W=1024）：[0,24W) iBufs | [24W,48W) jBufs | [48W,52W) bcast
            //   | [52W,56W) zero | [56W,60W) off | [60W,88W) work | [88W,104W) maskOut
            //   | [104W,105W) maskTmp | [105W,+stripeRows) remRead
            //   | 阶段B 别名：removed=[0,N_pad) / maskRow=[N_pad,2*N_pad)（SCALAR 回退 supp=[0,ceil32(N))）
            const uint64_t aBytes = 6 * static_cast<uint64_t>(W_) * 4 * 2 + 3 * static_cast<uint64_t>(W_) * 4 +
                                    7 * static_cast<uint64_t>(W_) * 4 +
                                    2 * static_cast<uint64_t>(MASK_BATCH) * W_ + static_cast<uint64_t>(W_) +
                                    static_cast<uint64_t>(stripeRows_);
            const uint64_t suppP = static_cast<uint64_t>((N_ + 31) / 32 * 32);
            const uint64_t bBytes = static_cast<uint64_t>(2 * N_pad_);
            const uint64_t poolBytes = (aBytes > bBytes) ? ((aBytes > suppP) ? aBytes : suppP)
                                                         : ((bBytes > suppP) ? bBytes : suppP);
            pipe_->InitBuffer(soaBuildAos_, CHUNK * 16);
            pipe_->InitBuffer(soaBuildIdx_, CHUNK * 8);
            pipe_->InitBuffer(colWr_, 6 * CHUNK * 4);
            pipe_->InitBuffer(vecPool_, static_cast<uint32_t>(poolBytes));
            pipe_->InitBuffer(flagBuf_, 4096); // 域门 flags（blockDim*32B 槽位，支持最多 128 核）
            LocalTensor<float> poolF = vecPool_.Get<float>();
            LocalTensor<uint8_t> poolU = vecPool_.Get<uint8_t>();
            LocalTensor<int32_t> poolI = vecPool_.Get<int32_t>();
            iBufsF_ = poolF;
            jBufsF_ = poolF[6 * W_];
            bcastF_ = poolF[12 * W_];
            zeroAll_ = poolF[13 * W_];
            offAll_ = poolF[14 * W_];
            workF_ = poolF[15 * W_];
            iCodeI_ = poolI[5 * W_];          // iBufs 第 5 列（int32 组号）
            jCodeI_ = poolI[6 * W_ + 5 * W_]; // jBufs 第 5 列
            bcastI_ = poolI[12 * W_];         // 与 bcastF_ 同区（时序复用）
            const int64_t bMaskOut = 22 * W_ * 4;
            maskOutU_ = poolU[bMaskOut];
            maskTmpU_ = poolU[bMaskOut + 2 * MASK_BATCH * W_];
            remReadU_ = poolU[bMaskOut + 2 * MASK_BATCH * W_ + W_];
            removedU_ = poolU[0];
            maskRowU_ = poolU[N_pad_];
            Duplicate(zeroAll_, 0.0f, W_);
            Duplicate(offAll_, offsetF_, W_);
            return;
        }

        // mode==1：SCALAR 兜底（supp 独立分配；UB 常驻缓存档位 host 预算门控）
        const int64_t suppBytes = (N_ + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES;
        pipe_->InitBuffer(suppBuf_, static_cast<uint32_t>(suppBytes));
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

private:
    // 阶段入口：SoA 构建（多核分片，core0 预清 removedGM）→ SyncAll → 域门判定 →
    // [条带循环：掩码条带计算（多核，removed-skip）→ SyncAll → 贪心消费（core0）→ SyncAll]
    // → 收尾（keep 尾部 -1 + num_out，core0）
    __aicore__ inline void VectorProcess()
    {
        const uint32_t core = GetBlockIdx();
        BuildSoA(core);
        SyncAll();
        if (!CheckDomainFlags()) {
            if (core == 0) {
                scalarCache_ = 0; // 回退 SCALAR 时关闭缓存档位（supp 视图取自 pool）
                ScalarProcess();
            }
            return;
        }
        keepCnt_ = 0;
        for (int64_t s = 0; s < nStripes_; s++) {
            MaskComputeStripe(core, s);
            SyncAll();
            if (core == 0) {
                ConsumeStripe(s);
            }
            SyncAll(); // removedGM 镜像落盘后他核才可读（下一条带 skip 依据）
        }
        if (core == 0) {
            FinishGreedy();
        }
    }

    // core0 专用：removed 状态（UB）分块镜像到 removedGM。块长 4096B 或尾块
    // alignUp256(rem)（MTE3 blockLen∈[16,256)B 规避面，见 T7-fix r13）；
    // 尾块 UB 读与 GM 写均止于 N_pad（off 为 256 倍数时 off+alignUp256(rem)=N_pad 恒成立）。
    __aicore__ inline void MirrorRemoved(int64_t off0)
    {
        int64_t off = off0;
        while (off < N_) {
            const int64_t rem = N_ - off;
            const int64_t len = (rem > 4096) ? 4096 : ((rem + 255) & ~255LL);
            DataCopyPad(removedGm_[off], removedU_[off], DataCopyExtParams{1, static_cast<uint32_t>(len), 0, 0, 0});
            off += len;
        }
    }

    // 阶段0：SoA 构建（每核处理 rowsPerCore 行，写 x1/y1/x2/y2/area（fp32）+ code（int32）六列）+
    // per-core 域门 flag（idx 是否落在 int32 域内）+ core0 预清 removedGM（条带 0 skip 依据）
    __aicore__ inline void BuildSoA(uint32_t core)
    {
        const int64_t r0 = static_cast<int64_t>(core) * rowsPerCore_;
        const int64_t r1 = (r0 + rowsPerCore_ < N_) ? (r0 + rowsPerCore_) : N_;
        LocalTensor<float> aos = soaBuildAos_.Get<float>();
        LocalTensor<int64_t> idxC = soaBuildIdx_.Get<int64_t>();
        LocalTensor<float> x1c = colWr_.Get<float>();
        LocalTensor<float> y1c = colWr_.Get<float>()[CHUNK];
        LocalTensor<float> x2c = colWr_.Get<float>()[2 * CHUNK];
        LocalTensor<float> y2c = colWr_.Get<float>()[3 * CHUNK];
        LocalTensor<float> ac = colWr_.Get<float>()[4 * CHUNK];
        LocalTensor<int32_t> ccI32 = colWr_.Get<int32_t>()[5 * CHUNK];
        bool localOk = true;
        for (int64_t c = r0; c < r1; c += CHUNK) {
            const int64_t rows = (c + CHUNK < r1) ? CHUNK : (r1 - c);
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
                // [② 去fp32] int32 全域精确（含负组号）；|idx| ≥ 2^31 域外 → 回退 SCALAR
                if (idv < IDX_I32_MIN || idv >= IDX_I32_MAX) {
                    localOk = false;
                }
                x1c.SetValue(r, x1v);
                y1c.SetValue(r, y1v);
                x2c.SetValue(r, x2v);
                y2c.SetValue(r, y2v);
                ac.SetValue(r, av);
                ccI32.SetValue(r, static_cast<int32_t>(idv));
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
            DataCopyPad(codeGm_[c], ccI32, DataCopyExtParams{1, bytesCol, 0, 0, 0});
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
        // [① 两级] core0 预清 removedGM：条带 0 的 removed-skip 读取依据（workspace 不保证
        // 零初值）。置零源用 removedU_ 视图（此时 pool 无他相使用）。分块规则同 MirrorRemoved
        // （MTE3 尾块 alignUp256，UB 读/GM 写均止于 N_pad）。
        if (core == 0) {
            // Duplicate 不支持 uint8_t（CANN 9.2.1 dav_c220），经 uint16_t 视图置零；
            // N_pad 为 256 倍数，按半长元素数覆盖等价字节范围。
            Duplicate<uint16_t>(removedU_.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0),
                                static_cast<int32_t>(N_pad_ / 2));
            SetFlag<HardEvent::V_MTE3>(evVMTE3_);
            WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
            MirrorRemoved(0);
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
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

    // 阶段A：掩码条带计算（条带 s：行按核均分 × 全部列块），字节掩码写条带缓冲。
    // [① 两级] removed-skip：removedGM（上一条带镜像/BuildSoA 零化）标记的已删行不计算不
    // 写掩码；消费相同样跳过该行 → 条带缓冲行"不写不读"，两侧一致。
    // 列块宽 W（host 1024），行批 MASK_BATCH=8，双批 ping-pong 隐藏 MTE3 存储。
    // 掩码行号 = 条带内行序（消费相同序寻址）。
    __aicore__ inline void MaskComputeStripe(uint32_t core, int64_t s)
    {
        const int64_t base = s * stripeRows_;
        const int64_t rowsTotal = (base + stripeRows_ < N_) ? stripeRows_ : (N_ - base);
        const int64_t rpcS = (rowsTotal + blockDim_ - 1) / blockDim_;
        const int64_t my0 = static_cast<int64_t>(core) * rpcS;
        const int64_t my1 = (my0 + rpcS < rowsTotal) ? (my0 + rpcS) : rowsTotal;
        const int64_t rows = my1 - my0;
        if (rows <= 0) {
            return;
        }
        // removed-skip 读：removedGM[base, base+alignUp32(rowsTotal))（off 为 256 倍数时
        // base+alignUp32(rowsTotal) ≤ N_pad 恒成立，无 GM 越界读）
        const uint32_t remBytes = static_cast<uint32_t>((rowsTotal + 31) & ~31LL);
        DataCopyPad(remReadU_, removedGm_[base], DataCopyExtParams{1, remBytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        LocalTensor<float> iX1 = iBufsF_;
        LocalTensor<float> iY1 = iBufsF_[W_];
        LocalTensor<float> iX2 = iBufsF_[2 * W_];
        LocalTensor<float> iY2 = iBufsF_[3 * W_];
        LocalTensor<float> iA = iBufsF_[4 * W_];
        LocalTensor<float> jX1 = jBufsF_;
        LocalTensor<float> jY1 = jBufsF_[W_];
        LocalTensor<float> jX2 = jBufsF_[2 * W_];
        LocalTensor<float> jY2 = jBufsF_[3 * W_];
        LocalTensor<float> jA = jBufsF_[4 * W_];
        LocalTensor<float> t0 = workF_;
        LocalTensor<float> t1 = workF_[W_];
        LocalTensor<float> iw = workF_[2 * W_];
        LocalTensor<float> ih = workF_[3 * W_];
        LocalTensor<float> inter = workF_[4 * W_];
        LocalTensor<float> unionT = workF_[5 * W_];
        LocalTensor<float> thrUnion = workF_[6 * W_];
        LocalTensor<float> bcast = bcastF_;
        LocalTensor<int32_t> bcastI = bcastI_;
        LocalTensor<float> zeroAll = zeroAll_;
        LocalTensor<float> offAll = offAll_;
        LocalTensor<uint8_t> maskOut = maskOutU_;
        LocalTensor<uint8_t> maskTmp = maskTmpU_;

        int64_t batchIdx = 0;
        // 行子块循环：本核条带内行数可 > W（防 iBufsF_ 越界），块内行数 <= W
        for (int64_t rs = 0; rs < rows; rs += W_) {
            const int64_t rsb = (rs + W_ < rows) ? W_ : (rows - rs);
            for (int col = 0; col < 5; col++) {
                const uint32_t bytes = static_cast<uint32_t>(((rsb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                DataCopyPad(iBufsF_[col * W_], soaGm_[col * N_sa_ + (base + my0 + rs)],
                            DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            {
                // [② 去fp32] 组号列 int32 载入（codeGm_）
                const uint32_t bytes = static_cast<uint32_t>(((rsb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                DataCopyPad(iCodeI_, codeGm_[base + my0 + rs], DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);

            for (int64_t cb = 0; cb < nColBlocks_; cb++) {
                const int64_t c0 = cb * W_;
                const int64_t wb = (c0 + W_ < N_) ? W_ : (N_ - c0);
                // 上一列块/上一子块 V 对 jBufs 读毕 -> 本轮 MTE2 可重写 jBufs（恒做，首次为空同步）
                SetFlag<HardEvent::V_MTE2>(evVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                for (int col = 0; col < 5; col++) {
                    const uint32_t bytes = static_cast<uint32_t>(((wb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                    DataCopyPad(jBufsF_[col * W_], soaGm_[col * N_sa_ + c0],
                                DataCopyExtParams{1, bytes, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                }
                {
                    const uint32_t bytes = static_cast<uint32_t>(((wb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                    DataCopyPad(jCodeI_, codeGm_[c0], DataCopyExtParams{1, bytes, 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V_);
                WaitFlag<HardEvent::MTE2_V>(evMte2V_);

                const uint32_t storeBytes = static_cast<uint32_t>((wb + 255) / 256 * 256);
                for (int64_t k = 0; k < rsb; k += MASK_BATCH) {
                    const int64_t bk = (k + MASK_BATCH < rsb) ? MASK_BATCH : (rsb - k);
                    // removed-skip：本批全灭则整批跳过（不占 ping-pong 序号）
                    int64_t alive = 0;
                    for (int64_t b = 0; b < bk; b++) {
                        if (remReadU_.GetValue(static_cast<int32_t>(my0 + rs + k + b)) == 0) {
                            alive++;
                        }
                    }
                    if (alive == 0) {
                        continue;
                    }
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
                        if (remReadU_.GetValue(static_cast<int32_t>(my0 + rs + k + b)) != 0) {
                            continue; // removed-skip：已删行不算不写
                        }
                        const float x1i = iX1.GetValue(k + b);
                        const float y1i = iY1.GetValue(k + b);
                        const float x2i = iX2.GetValue(k + b);
                        const float y2i = iY2.GetValue(k + b);
                        const float ai = iA.GetValue(k + b);
                        const int32_t gi = iCodeI_.GetValue(k + b);
                        LocalTensor<uint8_t> mA = maskOut[par * MASK_BATCH * W_ + b * W_];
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
                        Compare(mA, inter, thrUnion, CMPMODE::GT, wb);
                        Compare(maskTmp, unionT, zeroAll, CMPMODE::GT, wb);
                        And<uint8_t>(mA, mA, maskTmp, wb);
                        // [② 去fp32] 组比较 int32 向量化（全域精确，负组号亦支持）
                        Duplicate<int32_t>(bcastI, gi, wb);
                        Compare(maskTmp, jCodeI_, bcastI, CMPMODE::EQ, wb);
                        And<uint8_t>(mA, mA, maskTmp, wb);
                    }
                    // 本批 V 写毕 -> MTE3 可读
                    SetFlag<HardEvent::V_MTE3>(evVMTE3_);
                    WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
                    for (int64_t b = 0; b < bk; b++) {
                        if (remReadU_.GetValue(static_cast<int32_t>(my0 + rs + k + b)) != 0) {
                            continue;
                        }
                        LocalTensor<uint8_t> mA = maskOut[par * MASK_BATCH * W_ + b * W_];
                        // UB -> GM 3 参形式；掩码行号 = 条带内行序
                        DataCopyPad(maskGm_[(my0 + rs + k + b) * N_pad_ + c0], mA,
                                    DataCopyExtParams{1, storeBytes, 0, 0, 0});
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
    }

    // 阶段B：贪心消费条带 s（core0 专用）。
    // [① 两级] removedU_ 每条带从 removedGM 重载——本核阶段A的 iBufsF_ MTE2 载入覆写
    // 别名区 [0, 24W*4)；removedGM 为上一条带 MirrorRemoved（或 BuildSoA 预清）后的最新态。
    // keep 写全局行号；掩码行按条带内行序寻址（maskRows_*N_pad 条带缓冲）。
    __aicore__ inline void ConsumeStripe(int64_t s)
    {
        const int64_t base = s * stripeRows_;
        const int64_t rowsTotal = (base + stripeRows_ < N_) ? stripeRows_ : (N_ - base);
        // 阶段A V 读（别名区）落定后方可 MTE2 重写 pool（阶段A收尾 MTE3_V drain 已传递
        // 保证，此门为防御性确认）
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        // removedU_ 分块重载：4096B / 尾块 alignUp256（off 为 4096 倍数即 256 倍数时
        // off + alignUp256(rem) = N_pad 恒成立，UB 写 / GM 读均止于 N_pad）
        int64_t off = 0;
        while (off < N_) {
            const int64_t rem = N_ - off;
            const int64_t len = (rem > 4096) ? 4096 : ((rem + 255) & ~255LL);
            DataCopyPad(removedU_[off], removedGm_[off], DataCopyExtParams{1, static_cast<uint32_t>(len), 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            off += len;
        }
        // removedU_ 消费者 = S（GetValue 贪心判定）+ V（Or src）→ 双 pair 门
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        LocalTensor<int64_t> keepL = keep64Buf_.Get<int64_t>();
        for (int64_t li = 0; li < rowsTotal; li++) {
            const int64_t i = base + li;
            if (removedU_.GetValue(static_cast<int32_t>(i)) != 0) {
                continue;
            }
            keepL.SetValue(0, i);
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[keepCnt_], keepL, DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            keepCnt_++;
            // 行掩码分块载入（MTE2 顺序发射，块目的地互不重叠）+ 整行分块 Or。
            // 块长 4096B / 尾块 alignUp256，与 MirrorRemoved 同规则；[N_, N_pad) padding
            // 区 Or 进 garbage 无害——贪心判定 / remRead skip 从不消费 padding 值。
            int64_t moff = 0;
            while (moff < N_) {
                const int64_t mrem = N_ - moff;
                const int64_t mlen = (mrem > 4096) ? 4096 : ((mrem + 255) & ~255LL);
                DataCopyPad(maskRowU_[moff], maskGm_[li * N_pad_ + moff],
                            DataCopyExtParams{1, static_cast<uint32_t>(mlen), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                moff += mlen;
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
            moff = 0;
            while (moff < N_) {
                const int64_t mrem = N_ - moff;
                const int64_t mlen = (mrem > 4096) ? 4096 : ((mrem + 255) & ~255LL);
                Or<uint8_t>(removedU_[moff], removedU_[moff], maskRowU_[moff], static_cast<int32_t>(mlen));
                moff += mlen;
            }
            // Or V 写落定 → 后续 removedU_ GetValue（S 读）与下一行掩码 MTE2 重写方可进行
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
        }
        // 收尾：Or V 写落定 → MTE3 方可读 removedU_（镜像至 removedGM，供下一条带
        // removed-skip 与重载）；MTE3_V 落定后再防御性 V_MTE2（下一条带阶段A重写别名区）
        SetFlag<HardEvent::V_MTE3>(evVMTE3_);
        WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
        MirrorRemoved(0);
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    }

    // 收尾（core0）：keep 尾部 -1 填充 + num_out。keepCnt_ 为跨条带累计值。
    __aicore__ inline void FinishGreedy()
    {
        LocalTensor<int64_t> keepL = keep64Buf_.Get<int64_t>();
        // [P1] keep[M..N) 填 -1：device 端掩码切分契约（Python 侧 `keep >= 0` 零同步取有效段）。
        // 32*8B=256B 块填充（negBuf 取 pool 别名 [N_pad, N_pad+256)，最小 N_pad_=256B 恒
        // 容纳；上一相 ConsumeStripe 已 V_S/MTE3_V 全落定）+ 尾部逐 8B 补齐。
        const int64_t tail = N_ - keepCnt_;
        if (tail > 0) {
            LocalTensor<int64_t> negBuf = vecPool_.Get<int64_t>()[N_pad_ / 8];
            constexpr int64_t NEG_CHUNK = 32;
            for (int64_t q = 0; q < NEG_CHUNK; q++) {
                negBuf.SetValue(q, static_cast<int64_t>(-1));
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_); // 标量写 negBuf 毕 -> MTE3 可读
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            int64_t off = 0;
            for (; off + NEG_CHUNK <= tail; off += NEG_CHUNK) {
                DataCopyPad(keepGm_[keepCnt_ + off], negBuf,
                            DataCopyExtParams{1, static_cast<uint32_t>(NEG_CHUNK * sizeof(int64_t)), 0, 0, 0});
            }
            for (; off < tail; off++) {
                keepL.SetValue(0, static_cast<int64_t>(-1));
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt_ + off], keepL,
                            DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_V>(evMte3V_); // keepL 复用前确认 MTE3 读毕
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 大块 -1 存储落盘（残差已逐项等毕则幂等）
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(keepCnt_);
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
        // [① 两级] mode==2 域门回退：suppBuf_ 未分配，supp 视图取 pool 别名
        // （removedU_：BuildSoA 的 Duplicate 零化经 V_MTE3/MTE3_V 已落定，V_S 门防御性
        // 确认后标量覆写 [0, N) 安全）；mode==1：supp 独立 TBuf。
        LocalTensor<uint8_t> suppBUbf;
        if (mode_ == 2) {
            SetFlag<HardEvent::V_S>(evVS_);
            WaitFlag<HardEvent::V_S>(evVS_);
            suppBUbf = removedU_;
        } else {
            suppBUbf = suppBuf_.Get<uint8_t>();
        }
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
        // [P1] keep[M..N) 填 -1：device 端掩码切分契约（Python 侧 `keep >= 0` 零同步取有效段）。
        // 与 VECTOR 路径 FinishGreedy 同款。csrc 预置 keep=at::zeros，兜底路径不填 -1 时
        // 尾部残留 0 会被误判为有效索引（j7_domain_out 域外兜底 + N>65536 契约外触发面）。
        // tempBuf_ 256B = 32 × 8B（NEG_CHUNK 恒容纳）；主循环毕后独占使用，无别名冲突。
        const int64_t tail = n - keepCnt;
        if (tail > 0) {
            LocalTensor<int64_t> negBuf = tempBuf_.Get<int64_t>();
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
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 大块 -1 存储落盘后 negBuf[0] 才可复用
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            for (; off < tail; off++) {
                negBuf.SetValue(0, static_cast<int64_t>(-1));
                SetFlag<HardEvent::S_MTE3>(evSMte3_);
                WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                DataCopyPad(keepGm_[keepCnt + off], negBuf, extKeep1);
                SetFlag<HardEvent::MTE3_V>(evMte3V_); // negBuf 复用前确认 MTE3 读毕
                WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            }
        }
        WriteNumOut(keepCnt);
    }

private:
    TPipe *pipe_ = nullptr;
    int64_t N_ = 0;
    int64_t N_pad_ = 0;
    int64_t N_sa_ = 0;
    int64_t nColBlocks_ = 0;
    int64_t W_ = 0;
    int64_t blockDim_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t stripeRows_ = 0; // [① 两级] 条带行数（host 自适应下发：256 倍数，≥1024）
    int64_t nStripes_ = 0;   // [① 两级] 条带数 = ceil(N / stripeRows)
    int64_t maskRows_ = 0;   // [① 两级] 条带缓冲行数 = min(N, stripeRows)
    int64_t keepCnt_ = 0;    // [① 两级] 跨条带累计 keep 数（core0，FinishGreedy 消费）
    int64_t nChunks_ = 0;
    int64_t tailRows_ = 0;
    float thr_ = 0.0f;
    float offsetF_ = 0.0f;
    uint32_t mode_ = 0;
    uint32_t scalarCache_ = 0;
    bool idxNonDec_ = true;

    GlobalTensor<float> boxesGm_;
    __gm__ float *scoresGm_ = nullptr;
    GlobalTensor<int64_t> idxsGm_;
    GlobalTensor<int64_t> keepGm_;
    GlobalTensor<int64_t> numOutGm_;
    GlobalTensor<float> soaGm_;      // SoA fp32 列 ×5（x1/y1/x2/y2/area）
    GlobalTensor<int32_t> codeGm_;   // [② 去fp32] SoA 组号列（int32）
    GlobalTensor<uint8_t> maskGm_;  // [① 两级] 掩码条带缓冲（maskRows × N_pad）
    GlobalTensor<uint8_t> removedGm_; // [① 两级] removed 状态跨核镜像（N_pad 区宽）
    GlobalTensor<uint8_t> flagGm_;

    // [① 两级] vecPool_ 分相别名视图（Init 赋值；阶段B/SCALAR 回退与阶段A别名的跨相
    // 重写由显式事件门控保证，见 ConsumeStripe / ScalarProcess）
    LocalTensor<float> zeroAll_;
    LocalTensor<float> offAll_;
    LocalTensor<float> iBufsF_;
    LocalTensor<float> jBufsF_;
    LocalTensor<float> bcastF_;
    LocalTensor<int32_t> bcastI_; // [②] 与 bcastF_ 同区时序复用（int32 组号广播）
    LocalTensor<float> workF_;
    LocalTensor<int32_t> iCodeI_;
    LocalTensor<int32_t> jCodeI_;
    LocalTensor<uint8_t> maskOutU_;
    LocalTensor<uint8_t> maskTmpU_;
    LocalTensor<uint8_t> remReadU_;
    LocalTensor<uint8_t> removedU_;
    LocalTensor<uint8_t> maskRowU_;

    // VECTOR bitmask 路径缓冲
    TBuf<TPosition::VECCALC> soaBuildAos_;
    TBuf<TPosition::VECCALC> soaBuildIdx_;
    TBuf<TPosition::VECCALC> colWr_;
    TBuf<TPosition::VECCALC> vecPool_; // [① 两级] 分相别名单 pool（容量与 host vecNeed 同式）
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

    event_t evMte2S_ = static_cast<event_t>(0);
    event_t evMte2V_ = static_cast<event_t>(0);
    event_t evVMte2_ = static_cast<event_t>(0);
    event_t evVMTE3_ = static_cast<event_t>(0);
    event_t evMte3V_ = static_cast<event_t>(0);
    event_t evSMte3_ = static_cast<event_t>(0);
    event_t evVS_ = static_cast<event_t>(0);
    event_t evM3a_ = static_cast<event_t>(0);
    event_t evM3b_ = static_cast<event_t>(0);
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
