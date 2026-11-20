/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/index/arithprogression.h"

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

    // [A5-fix r10c] 单框 4 坐标平移：4 元素向量 Add（-O0 标量 FADD 有截断，向量链 IEEE；
    // s 为 32B 偏移独立视图——向量指令要求 32B 对齐，in-place Add（dst=src0）合法。
    __aicore__ inline void ShiftBox4(float &x1, float &y1, float &x2, float &y2, float shift) {
        LocalTensor<float> t = scVecBuf_.Get<float>();
        LocalTensor<float> s = scVecBuf_.Get<float>()[8];
        t.SetValue(0, x1);
        t.SetValue(1, y1);
        t.SetValue(2, x2);
        t.SetValue(3, y2);
        s.SetValue(0, shift);
        s.SetValue(1, shift);
        s.SetValue(2, shift);
        s.SetValue(3, shift);
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);
        Add(t, t, s, 4);
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        x1 = t.GetValue(0);
        y1 = t.GetValue(1);
        x2 = t.GetValue(2);
        y2 = t.GetValue(3);
    }

    // [A5-opt r9-fit] scoreOrder 第 4 输入占位（csrc 4 输入契约对齐），本实现不消费。
    __aicore__ inline void Init(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs, GM_ADDR scoreOrder,
                                GM_ADDR keep, GM_ADDR numOut, GM_ADDR workspace,
                                const BatchedNmsTilingData *tiling)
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

        boxesGm_.SetGlobalBuffer((__gm__ float *)boxes, static_cast<size_t>(N_) * 4);
        scoresGm_ = (__gm__ float *)scores; // 主流程不读 scores：输入已按 (idx asc, score desc) 排序
        idxsGm_.SetGlobalBuffer((__gm__ int64_t *)idxs, static_cast<size_t>(N_));
        keepGm_.SetGlobalBuffer((__gm__ int64_t *)keep, static_cast<size_t>(N_));
        numOutGm_.SetGlobalBuffer((__gm__ int64_t *)numOut, 1);

        // workspace（入参即用户区基址）布局：
        //  [0, 6*N_sa*4)                            SoA: x1,y1,x2,y2,area,codeF（每列 N_sa 个 fp32）
        //  [6*N_sa*4, +N*N_padBm)                   packed-bitmask 掩码矩阵（N 行 × N_padBm 字节/行；
        //                                            N_padBm = ceil(ceil(N/8)/32)*32，块存储 32B 对齐）
        //  [.., ..+blockDim*32)                     per-core 域门 flags（每核 32B 槽位；byte0=域门
        //                                            / byte16=零掩码判定 [A5-opt r8]）
        //  [.., +blockDim*yCoreStride)             per-core per-block y-range（[A5-opt r9]，float×2/块，
        //                                            槽宽 yCoreStride = ceil(nColBlocks*8/32)*32 32B 对齐）
        N_padBm_ = ((N_ + 7) / 8 + 31) / 32 * 32;
        // [A5-opt r9] 块级 y-range：per-core 槽位宽（nColBlocks*2 float 上取整 32B）
        yCoreStride_ = ((nColBlocks_ * 2 * 4) + 31) / 32 * 32;
        // y 剪枝暂禁用：mmcv 平移后组间 y-range 被巨大 shift 撑爆，需按"块内同组"重构。
        ySkipOn_ = false;
        __gm__ uint8_t *ws = (__gm__ uint8_t *)workspace;
        soaGm_.SetGlobalBuffer((__gm__ float *)(ws + 0), static_cast<size_t>(6) * N_sa_);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4),
                                static_cast<size_t>(N_) * N_padBm_);
        flagGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 +
                                                   static_cast<size_t>(N_) * N_padBm_),
                                static_cast<size_t>(blockDim_) * 32 + 1);
        // [A5-opt r9] y-range 区基址 = flag 区 256B 取整后（32B 对齐）
        const int64_t flagOff = ((blockDim_ * 32) + 255) / 256 * 256;
        yRangeGm_.SetGlobalBuffer((__gm__ float *)(ws + 6 * N_sa_ * 4 +
                                                   static_cast<size_t>(N_) * N_padBm_ + flagOff),
                                  static_cast<size_t>(blockDim_) * (yCoreStride_ / 4));
        // [A5-fix r10] per-core 坐标 max 槽区（mmcv 平移量的数据依赖，各核累计后合并）。
        maxGm_.SetGlobalBuffer((__gm__ float *)(ws + 6 * N_sa_ * 4 +
                                                static_cast<size_t>(N_) * N_padBm_ + flagOff +
                                                static_cast<size_t>(blockDim_) * yCoreStride_),
                               static_cast<size_t>(blockDim_) * 8);
        // [A5-opt r13] 段表区：segStart[65]int32（260B，段数≤64）+ segOf[N]int8 上取整 32B。
        // 批聚集布局 idx 升序 → 同组行连续成段；行 i 评估列块 cb 时若其段不在块覆盖的段范围
        // → 整块对行 i 跨组 → 位全零（与 EQ 门控等价）→ 块级跳过。段数>64 时禁用（segOn=0）。
        segAllB_ = static_cast<uint32_t>(((65 + N_) * 2 + 31) / 32 * 32); // [A5-opt r13b] 32B 上取整
        segGm_.SetGlobalBuffer((__gm__ uint8_t *)(ws + 6 * N_sa_ * 4 +
                                                  static_cast<size_t>(N_) * N_padBm_ + flagOff +
                                                  static_cast<size_t>(blockDim_) * yCoreStride_ +
                                                  static_cast<size_t>(blockDim_) * 32),
                               segAllB_);
        segOfGm16_.SetGlobalBuffer((__gm__ uint16_t *)(ws + 6 * N_sa_ * 4 +
                                                       static_cast<size_t>(N_) * N_padBm_ + flagOff +
                                                       static_cast<size_t>(blockDim_) * yCoreStride_ +
                                                       static_cast<size_t>(blockDim_) * 32 + 264),
                                  segAllB_ / 2);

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
        evSV_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_V>()); // [A5-fix r10c] ShiftBox4 S→V

        if (N_ == 0) {
            pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
            return;
        }

        const int64_t suppBytes = (N_ + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES;
        pipe_->InitBuffer(suppBuf_, static_cast<uint32_t>(suppBytes));
        pipe_->InitBuffer(scVecBuf_, 64); // [A5-fix r10c] ShiftBox4 向量临时
        pipe_->InitBuffer(rowBuf_, 64);
        pipe_->InitBuffer(tempBuf_, 256);
        pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
        pipe_->InitBuffer(keep64Buf_, 64);

        if (mode_ == 2) {
            const uint32_t wb = static_cast<uint32_t>(W_ * sizeof(float));
            // [A5-opt r7] 掩码矩阵 packed-bitmask 存储：Compare 的 u8 输出 = 每 8 元素压
            // 1 字节 LSB-first，And/Or<u8> 与打包语义等价（链自洽）。行宽 N_padBm =
            // ceil(ceil(N/8)/32)*32，W=1024，贪心 u8 Or 累加 + 位提取判定。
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
            pipe_->InitBuffer(accBuf_, MASK_BATCH * (W_ / 8));   // [A5-opt r8] 零掩码累加器
            pipe_->InitBuffer(prefetchBuf_, static_cast<uint32_t>(N_padBm_)); // [A5-opt r8] 预取缓冲
            // [A5-opt r9] 块级 y-range：per-core 累计/落盘缓冲 + 合并读缓冲（对齐安全：标量判定，
            // 无新 u8 原语；清零复用已实证的 Compare-LT 自零）
            pipe_->InitBuffer(yRangeBuf_, 256);
            pipe_->InitBuffer(yMergeBuf_, static_cast<uint32_t>(blockDim_ * yCoreStride_));
            pipe_->InitBuffer(segOfBuf_, segAllB_); // [A5-opt r13b] segU 全量（32B 上取整，MTE pad 兜底）
            // keepStageBuf_：keep 批量暂存（512×8B）；未分配时 Get 返回无效 UB → 271 崩。
            pipe_->InitBuffer(keepStageBuf_, 4096);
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
        if (core == 0) {
            BuildSegTable(); // [A5-opt r13] core0 建段表（批聚集布局 idx 升序 → 同组行连续成段）
        }
        SyncAll(); // [A5-opt r13] 段表可见屏障
        MaskCompute(core);
        SyncAll();
        if (core == 0) {
            // [A5-opt r8] 零掩码直通：掩码矩阵全零 ⟺ keep 恒等 [0..N)、num_out=N，
            // 跳过整个 O(N) 串行贪心；有抑制时自动回退贪心。
            if (ZeroMaskFastCheck()) {
                FastPathOut();
            } else {
                GreedyPhaseB();
            }
        }
    }

        // [A5-opt r13b] 段表构建（core0 独占）：批聚集布局（csrc idx 升序）→ 同组行连续成段。
    // 全部数据在 UB（segOfBuf_）中标量/向量构造，最后一次 DataCopyPad 整块写 GM——
    // 消除 GlobalTensor::SetValue 标量 GM 写（其在 dav_3510 上触发 MTE2/MTE3 越界异常实锚）。
    // 布局（uint16）：segU[0]=segOn / segU[1..65]=segStart[0..64] / segU[65..65+N)=segOf[r]。
    // 段数 > 63 → segOn=0（哨兵与 segOf 区隔离约束），掩码计算退化为无剪枝。
    __aicore__ inline void BuildSegTable()
    {
        if (N_ < 512) {
            // [A5-opt r13b] 小 N 禁用段剪枝（dav_3510 实锚 N=8 段表路径崩溃，小 N 剪枝无收益）：
            // 仅写 segOn=0（32B 对齐 DMA），掩码计算退化为 r12 行为。
            LocalTensor<uint16_t> segU0 = segOfBuf_.Get<uint16_t>();
            segU0.SetValue(0, static_cast<uint16_t>(0)); // segOn = 0
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(segOfGm16_[0], segU0,
                        DataCopyExtParams{1, static_cast<uint32_t>(MIN_BUF_BYTES), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            return;
        }
        LocalTensor<int64_t> cf = soaBuildIdx_.Get<int64_t>(); // 512B（mode==2 已分配，BuildSoA 已用完）
        LocalTensor<uint16_t> segU = segOfBuf_.Get<uint16_t>();
        int32_t segCnt = 0;
        int64_t prev = -1;
        int64_t r = 0;
        while (r < N_) {
            const int64_t rows = (r + CHUNK <= N_) ? CHUNK : (N_ - r);
            const uint32_t bytes = static_cast<uint32_t>(((rows * 8) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
            DataCopyPad(cf, idxsGm_[r], DataCopyExtParams{1, bytes, 0, 0, 0},
                        DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            for (int64_t k = 0; k < rows; k++) {
                const int64_t v = cf.GetValue(k);
                if (r + k == 0) {
                    segU.SetValue(1, static_cast<uint16_t>(0));
                } else if (v != prev) {
                    segCnt++;
                    if (segCnt >= 63) { // 哨兵 segU[1+segCnt]≤segU[64]，与 segOf 区（segU[65+]）隔离，避免 segCnt=64 时哨兵/segOf 重叠竞态
                        segU.SetValue(0, static_cast<uint16_t>(0)); // segOn = 0
                        SetFlag<HardEvent::S_MTE3>(evSMte3_);
                        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
                        DataCopyPad(segOfGm16_[0], segU,
                                    DataCopyExtParams{1, static_cast<uint32_t>(MIN_BUF_BYTES), 0, 0, 0});
                        SetFlag<HardEvent::MTE3_V>(evMte3V_);
                        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
                        return;
                    }
                    segU.SetValue(1 + segCnt, static_cast<uint16_t>(r + k));
                }
                prev = v;
                r++;
            }
        }
        segCnt++;
        segU.SetValue(1 + segCnt, static_cast<uint16_t>(N_)); // 末段哨兵
        segU.SetValue(0, static_cast<uint16_t>(1)); // segOn = 1
        // [A5-fix r13b] 段号填充用标量 UB 写（SetValue 无对齐约束）：Duplicate<uint16_t> 的偏移 dst
        // (segU_base + (65+s0)*2) 非 32B 对齐，dav_3510 实锚触发 340 VEC 异常（test_08 多段场景）。
        // 总写次数 ≤ N ≤ 12000，标量 UB 写 ~2.5ns/次，开销可忽略。
        for (int32_t g = 0; g < segCnt; g++) {
            const int32_t s0 = static_cast<int32_t>(segU.GetValue(1 + g));
            const int32_t s1 = static_cast<int32_t>(segU.GetValue(1 + g + 1));
            for (int32_t r = s0; r < s1; r++) {
                segU.SetValue(65 + r, static_cast<uint16_t>(g));
            }
        }
        SetFlag<HardEvent::S_MTE3>(evSMte3_); // 标量 UB 写 → MTE3 读同步
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        DataCopyPad(segOfGm16_[0], segU,
                    DataCopyExtParams{1, static_cast<uint32_t>((65 + N_) * 2), 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // SoA 构建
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
        // [A5-opt r9] y 剪枝坐标门控：|y| < 2^23-1 时 y±offset 加法精确；超限经 flag
        // byte1 汇总后全局禁用 y-skip。
        bool yLocalOk = true;
        // [A5-fix r10] 本核坐标 max 累计（4 列全元素 max，与 golden boxes.max() 同义）：
        // mmcv 平移量 shift = (float)idx * (max_coordinate + 1) 的数据依赖，BuildSoA 各核
        // 累计局部 max → SyncAll#1 后 MaskCompute 开头读全部槽合并出 maxOff。
        float maxM = -1e38f;
        // [A5-opt r9] per-block y-range 累计（本核分片行），SyncAll#1 后各核合并。
        float yMinL[16], yMaxL[16];
        if (ySkipOn_) {
            for (int cb2 = 0; cb2 < 16; cb2++) {
                yMinL[cb2] = 1e38f;
                yMaxL[cb2] = -1e38f;
            }
        }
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
            // [A5-opt r11] BuildSoA 标量版保留：strided DataCopyPad 的 4B 小块列提取在 dav_3510
            // 上数据错位（UT 全面回归实锚，语义待 probe），回退标量实现待验证后重做。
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
                const int64_t idv = idxC.GetValue(r);
                if (idv < 0 || idv >= IDX_DOMAIN) {
                    localOk = false;
                }
                // [A5-fix r10] 本核坐标 max 累计（4 列全元素，golden boxes.max() 同义）
                {
                    float m4 = x1v;
                    if (y1v > m4) m4 = y1v;
                    if (x2v > m4) m4 = x2v;
                    if (y2v > m4) m4 = y2v;
                    if (m4 > maxM) maxM = m4;
                }
                // [A5-opt r9] 块级 y-range 累计（全局行号 g = c + r → 块 cb = g / W_）
                if (ySkipOn_) {
                    const int64_t g = c + r;
                    const int cb2 = static_cast<int>(g / W_);
                    if (cb2 < 16) {
                        if (y1v < yMinL[cb2]) {
                            yMinL[cb2] = y1v;
                        }
                        if (y2v > yMaxL[cb2]) {
                            yMaxL[cb2] = y2v;
                        }
                    }
                    if (y1v > 8388607.0f || y1v < -8388607.0f ||
                        y2v > 8388607.0f || y2v < -8388607.0f) {
                        yLocalOk = false;
                    }
                }
                x1c.SetValue(r, x1v);
                y1c.SetValue(r, y1v);
                x2c.SetValue(r, x2v);
                y2c.SetValue(r, y2v);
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
            DataCopyPad(soaGm_[5 * N_sa_ + c], cc, DataCopyExtParams{1, bytesCol, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        // [A5-opt r9] y-range 写出：per-core 独立槽位（槽宽 yCoreStride_ 32B 对齐，
        // GM dst = 区基址 + core*槽宽，MTE3 目标 32B 对齐）
        if (ySkipOn_) {
            LocalTensor<float> yr = yRangeBuf_.Get<float>();
            for (int cb2 = 0; cb2 < nColBlocks_; cb2++) {
                yr.SetValue(cb2 * 2, yMinL[cb2]);
                yr.SetValue(cb2 * 2 + 1, yMaxL[cb2]);
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(yRangeGm_[core * (yCoreStride_ / 4)], yr,
                        DataCopyExtParams{1, static_cast<uint32_t>(nColBlocks_ * 2 * 4), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        // [A5-fix r10] 本核坐标 max 落盘（per-core 32B 槽位，float0=局部 max；mode==2 必需）
        {
            LocalTensor<float> mx = yRangeBuf_.Get<float>();
            mx.SetValue(0, maxM);
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(maxGm_[GetBlockIdx() * 8], mx, DataCopyExtParams{1, 32, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        flag.SetValue(0, localOk ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
        flag.SetValue(1, yLocalOk ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0)); // [A5-opt r9]
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        // per-core 独立 32B 槽位：保证 MTE3 目标 32B 对齐（UB -> GM 3 参形式）
        DataCopyPad(flagGm_[core * 32], flag, DataCopyExtParams{1, MIN_BUF_BYTES, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evMte3V_);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_);
    }

    // 域门判定：SyncAll 后所有核读全部 per-core flag，任一失败 → 回退 SCALAR。
    // [A5-opt r9] byte1 = y 坐标门控（|y| < 2^23-1），任一核超限 → yCoordsOk_=false。
    __aicore__ inline bool CheckDomainFlags()
    {
        LocalTensor<uint8_t> flag = flagBuf_.Get<uint8_t>();
        const uint32_t bytes = static_cast<uint32_t>(((blockDim_ * 32) + 255) / 256 * 256);
        DataCopyPad(flag, flagGm_[0], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        yCoordsOk_ = true;
        for (uint32_t i = 0; i < blockDim_; i++) {
            if (flag.GetValue(i * 32) == 0) {
                return false;
            }
            if (flag.GetValue(i * 32 + 1) == 0) {
                yCoordsOk_ = false;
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

        // [A5-fix r10] mmcv 平移量合并：读全部 max 槽 → maxOff = max_coordinate + 1。
        {
            LocalTensor<float> ym = yMergeBuf_.Get<float>();
            const uint32_t mBytes = static_cast<uint32_t>(blockDim_ * 32);
            DataCopyPad(ym, maxGm_[0], DataCopyExtParams{1, mBytes, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            float mc = -1e38f;
            for (uint32_t cc2 = 0; cc2 < blockDim_; cc2++) {
                const float v = ym.GetValue(cc2 * 8);
                if (v > mc) mc = v;
            }
            maxOff_ = mc + 1.0f;
        }
        // [A5-opt r13] 段表读取：segOn 标志 + segOf 全量载入（int8 段号，SyncAll#1b 后 core0 已写毕）。
        // 段剪枝：批聚集布局 idx 升序 → 同组行连续成段；行 i 评估列块 cb 时若其段不在块覆盖的
        // 段范围 [sMin, sMax] → 整块对行 i 全跨组 → 位全零（与 EQ 门控等价）→ 块级跳过（清零槽落盘）。
        // 跨组位的位级等价性：mmcv 平移语义下跨组 IoU 恒 0（golden 同），跳过与计算逐位一致。
        segOn_ = false;
        {
            // [A5-opt r13b] segOfBuf_ 全量载入（uint16：segOn/segStart/segOf），GM→UB 单次 DMA
            LocalTensor<uint16_t> segU = segOfBuf_.Get<uint16_t>();
            const uint32_t segAllBytes = static_cast<uint32_t>((65 + N_) * 2);
            DataCopyPad(segU, segOfGm16_[0], DataCopyExtParams{1, segAllBytes, 0, 0, 0},
                        DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            if (segU.GetValue(0) != 0) {
                segOn_ = true;
            }
        }
        // [A5-opt r9] 块级 y-range 合并（行级剪枝依据）；坐标门控收敛后全局禁用。
        if (ySkipOn_ && !yCoordsOk_) {
            ySkipOn_ = false;
        }
        if (ySkipOn_) {
            LocalTensor<float> ym = yMergeBuf_.Get<float>();
            const uint32_t yBytes = static_cast<uint32_t>(blockDim_ * yCoreStride_);
            DataCopyPad(ym, yRangeGm_[0], DataCopyExtParams{1, yBytes, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            for (int cb2 = 0; cb2 < nColBlocks_; cb2++) {
                float mn = 1e38f;
                float mx = -1e38f;
                for (uint32_t cc2 = 0; cc2 < blockDim_; cc2++) {
                    const int32_t off = static_cast<int32_t>(cc2 * (yCoreStride_ / 4)) + cb2 * 2;
                    const float v1 = ym.GetValue(off);
                    const float v2 = ym.GetValue(off + 1);
                    mn = v1 < mn ? v1 : mn;
                    mx = v2 > mx ? v2 : mx;
                }
                yMinArr_[cb2] = mn;
                yMaxArr_[cb2] = mx;
            }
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
            for (int col = 0; col < 6; col++) {  // [A5-opt r12] area 列（col=4）不载入（iA/jA 由向量重算覆盖）
                if (col == 4) {
                    continue;
                }
                const uint32_t bytes = static_cast<uint32_t>(((rsb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                DataCopyPad(iBufs_.Get<float>()[col * W_], soaGm_[col * N_sa_ + r0],
                            DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            // [A5-fix r10b] i 侧平移 + 面积全部向量化（-O0 标量 FADD 有截断，向量链 IEEE
            // 实证）：shift=codeF*maxOff、四列坐标 += shift、area = 平移后坐标差。
            // codeF 保持原始 idx。pad 区 codeF=0 → shift=0 无害。thrUnion 为 shift 向量。
            Duplicate(bcast, maxOff_, CHUNK);
            Mul(thrUnion, iCode, bcast, CHUNK);
            Add(iX1, iX1, thrUnion, CHUNK);
            Add(iY1, iY1, thrUnion, CHUNK);
            Add(iX2, iX2, thrUnion, CHUNK);
            Add(iY2, iY2, thrUnion, CHUNK);
            Sub(t0, iX2, iX1, CHUNK);
            Add(t0, t0, offAll, CHUNK);
            Sub(t1, iY2, iY1, CHUNK);
            Add(t1, t1, offAll, CHUNK);
            Mul(iA, t0, t1, CHUNK);

            for (int64_t cb = 0; cb < nColBlocks_; cb++) {
                const int64_t c0 = cb * W_;
                const int64_t wb = (c0 + W_ < N_) ? W_ : (N_ - c0);
                // 上一列块/上一子块 V 对 jBufs 读毕 -> 本轮 MTE2 可重写 jBufs（恒做，首次为空同步）
                SetFlag<HardEvent::V_MTE2>(evVMte2_);
                WaitFlag<HardEvent::V_MTE2>(evVMte2_);
                for (int col = 0; col < 6; col++) {  // [A5-opt r12] area 列（col=4）不载入（iA/jA 由向量重算覆盖）
                    if (col == 4) {
                        continue;
                    }
                    const uint32_t bytes = static_cast<uint32_t>(((wb * 4) + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES);
                    DataCopyPad(jBufs_.Get<float>()[col * W_], soaGm_[col * N_sa_ + c0],
                                DataCopyExtParams{1, bytes, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V_);
                WaitFlag<HardEvent::MTE2_V>(evMte2V_);

                // [A5-fix r10] mmcv 平移下沉（j 侧）：四列 += jCode*maxOff，jA 平移后重算。
                Duplicate(bcast, maxOff_, wb);
                Mul(t0, jCode, bcast, wb);
                Add(jX1, jX1, t0, wb);
                Add(jY1, jY1, t0, wb);
                Add(jX2, jX2, t0, wb);
                Add(jY2, jY2, t0, wb);
                Sub(t1, jX2, jX1, wb);
                Add(t1, t1, offAll, wb);
                Sub(iw, jY2, jY1, wb);
                Add(iw, iw, offAll, wb);
                Mul(jA, t1, iw, wb);

                // [A5-opt r7] bitmask 字节数 = ceil(wb/8)（wb%8≠0 时末部分字节必须全部参与
                // And 门控与落盘——wb/8 下取整会导致末字节未门控/未存储，元素级错抑制）
                const int64_t maskBytes = (wb + 7) / 8;
                const uint32_t storeBytes = static_cast<uint32_t>((maskBytes + 31) / 32 * 32);
                // [A5-opt r13] 列块覆盖的段范围（批聚集布局段号单调 → 块首尾行的段即范围）。
                // 行 i 的段不在此范围 → 整块对行 i 全跨组 → 位全零 → 清零槽跳算跳存。
                int32_t sMin = -1;
                int32_t sMax = -1;
                if (segOn_) {
                    LocalTensor<uint16_t> segU = segOfBuf_.Get<uint16_t>();
                    sMin = static_cast<int32_t>(segU.GetValue(65 + c0));
                    sMax = static_cast<int32_t>(segU.GetValue(65 + c0 + wb - 1));
                }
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
                    // [A5-opt r13] 单行掩码计算宏（do-while(0)：break 替代 continue 的提前退出）
#define BNMS_ROW_COMPUTE(BI) \
    do { \
                            const int64_t iBI = r0 + k + (BI); \
                            if (c0 + wb <= iBI + 1) { \
                                break; \
                            } \
                            if (segOn_) { \
                                const int32_t segI = static_cast<int32_t>(segOfBuf_.Get<uint16_t>().GetValue(65 + iBI)); \
                                if (segI < sMin || segI > sMax) { \
                                    LocalTensor<uint8_t> mZ = maskOut[par * MASK_BATCH * (W_ / 8) + (BI) * (W_ / 8)]; \
                                    Compare(mZ, zeroAll_, zeroAll_, CMPMODE::LT, \
                                            static_cast<int32_t>(storeBytes * 8)); \
                                    break; \
                                } \
                            } \
                            if (ySkipOn_) { \
                                const float y1v = iY1.GetValue(k + (BI)); \
                                const float y2v = iY2.GetValue(k + (BI)); \
                                if (y2v + offsetF_ <= yMinArr_[cb] || y1v >= yMaxArr_[cb] + offsetF_) { \
                                    LocalTensor<uint8_t> mZ = maskOut[par * MASK_BATCH * (W_ / 8) + (BI) * (W_ / 8)]; \
                                    Compare(mZ, zeroAll_, zeroAll_, CMPMODE::LT, \
                                            static_cast<int32_t>(storeBytes * 8)); \
                                    break; \
                                } \
                            } \
                            const float gi = iCode.GetValue(k + (BI)); \
                            const float x1i = iX1.GetValue(k + (BI)); \
                            const float y1i = iY1.GetValue(k + (BI)); \
                            const float x2i = iX2.GetValue(k + (BI)); \
                            const float y2i = iY2.GetValue(k + (BI)); \
                            const float ai = iA.GetValue(k + (BI)); \
                            LocalTensor<uint8_t> mA = maskOut[par * MASK_BATCH * (W_ / 8) + (BI) * (W_ / 8)]; \
                            if (storeBytes > static_cast<uint32_t>(maskBytes)) { \
                                Compare(mA, zeroAll_, zeroAll_, CMPMODE::LT, \
                                        static_cast<int32_t>(storeBytes * 8)); \
                            } \
                            Duplicate(bcast, x1i, wb); \
                            Max(t0, bcast, jX1, wb); \
                            Duplicate(bcast, x2i, wb); \
                            Min(t1, bcast, jX2, wb); \
                            Sub(iw, t1, t0, wb); \
                            Add(iw, iw, offAll, wb); \
                            Max(iw, iw, zeroAll, wb); \
                            Duplicate(bcast, y1i, wb); \
                            Max(t0, bcast, jY1, wb); \
                            Duplicate(bcast, y2i, wb); \
                            Min(t1, bcast, jY2, wb); \
                            Sub(ih, t1, t0, wb); \
                            Add(ih, ih, offAll, wb); \
                            Max(ih, ih, zeroAll, wb); \
                            Mul(inter, iw, ih, wb); \
                            Duplicate(bcast, ai, wb); \
                            Add(unionT, bcast, jA, wb); \
                            Sub(unionT, unionT, inter, wb); \
                            Duplicate(bcast, thr_, wb); \
                            Div(iw, inter, unionT, wb); \
                            Compare(maskTmp, iw, bcast, CMPMODE::GT, wb); \
                            Compare(mA, unionT, zeroAll, CMPMODE::GT, wb); \
                            And<uint8_t>(mA, mA, maskTmp, static_cast<int32_t>(maskBytes)); \
                            Duplicate(bcast, gi, wb); \
                            Compare(maskTmp, jCode, bcast, CMPMODE::EQ, wb); \
                            And<uint8_t>(mA, mA, maskTmp, static_cast<int32_t>(maskBytes)); \
                            Or<uint8_t>(acc, acc, mA, static_cast<int32_t>(maskBytes)); \
    } while (0)
                    // [A5-opt r13] 主批 8 行手动展开：消除软件循环栅栏（CMP/BR 每轮末尾设栅栏，
                    // 跨行乱序失效 → 依赖链空档无法被后续行填充 → vec 利用率低；展开后 8 行的
                    // 向量链直线化，跨行乱序恢复。membase 指令操作 UB 不占寄存器，展开无寄存器压力。
                    if (bk == MASK_BATCH) {
                        BNMS_ROW_COMPUTE(0);
                        BNMS_ROW_COMPUTE(1);
                        BNMS_ROW_COMPUTE(2);
                        BNMS_ROW_COMPUTE(3);
                        BNMS_ROW_COMPUTE(4);
                        BNMS_ROW_COMPUTE(5);
                        BNMS_ROW_COMPUTE(6);
                        BNMS_ROW_COMPUTE(7);
                    } else {
                        for (int64_t b = 0; b < bk; b++) {
                            BNMS_ROW_COMPUTE(b);
                        }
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

    // [A5-opt r8] 零掩码汇总判定（core0）：读全部 flag 槽 byte16，全 1 → 掩码全零。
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

    // [A5-opt r8] 零掩码直通输出：keep[i]=i、num_out=N（与完整贪心逐位一致）。
    // [A5-opt r11] 序列生成 Arange<int64_t> 向量化（A5 支持，1 条向量指令替代 512 次 SetValue）；
    // Arange 为 V 管道写，MTE3 读取改 V_MTE3 同步。
    __aicore__ inline void FastPathOut()
    {
        LocalTensor<int64_t> seq = keepStageBuf_.Get<int64_t>();
        constexpr int64_t FP_BATCH = 512;
        for (int64_t base = 0; base < N_; base += FP_BATCH) {
            const int64_t cnt = (base + FP_BATCH <= N_) ? FP_BATCH : (N_ - base);
            Arange<int64_t>(seq, base, static_cast<int64_t>(1), static_cast<int32_t>(cnt));
            SetFlag<HardEvent::V_MTE3>(evVMTE3_);
            WaitFlag<HardEvent::V_MTE3>(evVMTE3_);
            DataCopyPad(keepGm_[base], seq,
                        DataCopyExtParams{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(N_);
    }

    // 阶段B：贪心 keep（core0）。removed 为 packed-bitmask（u8）：Or<u8> 累加 + 位提取判定；
    // keep 批量暂存（512×8B 整块 MTE3，同步对数降为每 512 行 1 对）。
    __aicore__ inline void GreedyPhaseB()
    {
        LocalTensor<uint8_t> removed = removedBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> rowMask = maskRowBuf_.Get<uint8_t>();
        LocalTensor<uint8_t> prefBuf = prefetchBuf_.Get<uint8_t>();
        LocalTensor<int64_t> keepStg = keepStageBuf_.Get<int64_t>();
        LocalTensor<int64_t> keepL = keep64Buf_.Get<int64_t>(); // 尾部 -1 残差暂存
        constexpr int64_t KEEP_BATCH = 512;
        // removed 清零：Duplicate<u8>（勿用大 count Compare 清零——zeroAll_ 仅 W_ 元素）
        // [A5-fix SoC 兼容] dav_c220（910b/910_93）的 Duplicate<u8> static_assert 不支持 u8
        //（仅 half/bf16/i16/u16/i32/u32/f32）；改 u16 视图清零——N_padBm 恒 32 倍数 → /2 恒
        // 16 倍数，u16 视图精确覆盖整个 removed 缓冲，语义与 u8 清零逐字节等价。
        Duplicate<uint16_t>(removedBuf_.Get<uint16_t>(), static_cast<uint16_t>(0),
                            static_cast<int32_t>(N_padBm_ / 2));
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        int64_t keepCnt = 0;
        int64_t stgCnt = 0;
        // [A5-opt r8] 1 深预取双缓冲（rowMask=偶行 / prefBuf=奇行），事件按缓冲配对。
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
            // 位提取判定：元素 i 的抑制位 = removed[i/8] 的 bit(i%8)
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
        // 尾批 flush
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

    // SCALAR 兜底：O(N^2) 全标量贪心（UB 常驻缓存档位，域门失败时关闭缓存）。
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
        // [A5-fix r10] SCALAR 平移量：分块扫 boxes 求 max_coordinate，maxOff = max + 1。
        float maxOffS = 1.0f;
        {
            float maxS = -1e38f;
            LocalTensor<float> blk = tempBuf_.Get<float>();
            for (int64_t c = 0; c < nChunks_; c++) {
                const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
                uint32_t bytes = static_cast<uint32_t>(rows * 16);
                if (bytes < MIN_BUF_BYTES) {
                    bytes = MIN_BUF_BYTES;
                }
                DataCopyPad(blk, boxesGm_[c * CHUNK * 4], DataCopyExtParams{1, bytes, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                for (int64_t r = 0; r < rows; r++) {
                    float m4 = blk.GetValue(r * 4 + 0);
                    const float v1 = blk.GetValue(r * 4 + 1);
                    const float v2 = blk.GetValue(r * 4 + 2);
                    const float v3 = blk.GetValue(r * 4 + 3);
                    if (v1 > m4) m4 = v1;
                    if (v2 > m4) m4 = v2;
                    if (v3 > m4) m4 = v3;
                    if (m4 > maxS) maxS = m4;
                }
            }
            maxOffS = maxS + 1.0f;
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
            int64_t idxI;
            if (idxCached) {
                idxI = static_cast<int64_t>(idxI32Ubf.GetValue(i));
            } else {
                DataCopyPad(idx64Local, idxsGm_[i], extIdx, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                idxI = idx64Local.GetValue(0);
            }
            // [A5-fix r10/r10c] mmcv 平移下沉（i 侧）：shiftI=(float)idxI*maxOffS，平移加法
            // 走 ShiftBox4（-O0 标量 FADD 截断规避）。
            const float shiftI = static_cast<float>(idxI) * maxOffS;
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
            ShiftBox4(x1i, y1i, x2i, y2i, shiftI);
            const float ai = (x2i - x1i + offsetF_) * (y2i - y1i + offsetF_);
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
                // [A5-fix r10/r10c] j 侧平移：同组复用 shiftI，加法走 ShiftBox4。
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
                ShiftBox4(x1j, y1j, x2j, y2j, shiftI);
                float ixMin = x1i > x1j ? x1i : x1j;
                float ixMax = x2i < x2j ? x2i : x2j;
                float iyMin = y1i > y1j ? y1i : y1j;
                float iyMax = y2i < y2j ? y2i : y2j;
                float iw = ixMax - ixMin + offsetF_;
                iw = iw > 0.0f ? iw : 0.0f;
                float ih = iyMax - iyMin + offsetF_;
                ih = ih > 0.0f ? ih : 0.0f;
                const float inter = iw * ih;
                // [A5-fix r10] 候选面积无 clamp（golden 的 areas = (x2'-x1'+off)*(y2'-y1'+off)
                // 同式，负面积保留）。
                float iwJ = x2j - x1j + offsetF_;
                float ihJ = y2j - y1j + offsetF_;
                const float unionT = ai + iwJ * ihJ - inter;
                // [A5-fix r10] golden 同式判定（除法）：iou = union>0 ? inter/union : 0，
                // iou > thr 严格大于（fp32 CPU 除法与 torch CPU 位级一致）。
                const float iouS = unionT > 0.0f ? (inter / unionT) : 0.0f;
                if (iouS > thr_) {
                    suppBUbf.SetValue(j, static_cast<uint8_t>(1));
                }
            }
        }
        // [P1] keep[M..N) 填 -1（csrc keep 预置 0，残留 0 会被 \keep >= 0\ 误判）。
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
    int64_t yCoreStride_ = 0;   // [A5-opt r9] per-core y-range 槽位宽（32B 对齐）
    bool ySkipOn_ = false;      // [A5-opt r9] 块级 y 剪枝总开关（r10 平移下沉后暂禁用）
    bool yCoordsOk_ = true;     // [A5-opt r9] 全核 |y| < 2^23-1 门控（flag byte1 汇总）
    float maxOff_ = 1.0f;       // [A5-fix r10] mmcv 平移量基数 = max_coordinate + 1
    float yMinArr_[16] = {0.0f}; // [A5-opt r9] 合并后块 y-range（本核副本）
    float yMaxArr_[16] = {0.0f};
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
    TBuf<TPosition::VECCALC> scVecBuf_; // [A5-fix r10c] ShiftBox4 向量临时
    bool segOn_ = false;                // [A5-opt r13] 段剪枝开关（段数 ≤64 时启用）
    bool idxNonDec_ = true;

    GlobalTensor<float> boxesGm_;
    __gm__ float *scoresGm_ = nullptr;
    GlobalTensor<int64_t> idxsGm_;
    GlobalTensor<int64_t> keepGm_;
    GlobalTensor<int64_t> numOutGm_;
    GlobalTensor<float> soaGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<uint8_t> flagGm_;
    GlobalTensor<float> yRangeGm_; // [A5-opt r9] per-core per-block y-range 区
    GlobalTensor<float> maxGm_;    // [A5-fix r10] per-core 坐标 max 槽区（mmcv 平移数据依赖）
    GlobalTensor<uint8_t> segGm_;  // [A5-opt r13b] 段表区（uint16 布局：segU[0]=segOn / [1..65]=segStart / [65..]=segOf）
    GlobalTensor<uint16_t> segOfGm16_; // [A5-opt r13b] segU 的 uint16 DMA 视图（与 segGm_ 同区域偏移 264，元素数 segAllB_/2）
    uint32_t segAllB_ = 0; // [A5-opt r13b] 段表区字节数 = ceil((65+N)*2 / 32) * 32（MTE pad 兜底）
    TBuf<TPosition::VECCALC> segOfBuf_; // [A5-opt r13] segOf 全量载入（int16 视图）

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
    TBuf<TPosition::VECCALC> yRangeBuf_;   // [A5-opt r9] per-core per-block y-range 累计/落盘
    TBuf<TPosition::VECCALC> yMergeBuf_;   // [A5-opt r9] y-range 合并读缓冲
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
    event_t evSV_ = static_cast<event_t>(0);     // [A5-fix r10c] ShiftBox4 S→V
};

extern "C" __global__ __aicore__ void batched_nms(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs,
                                                  GM_ADDR scoreOrder, GM_ADDR keep, GM_ADDR num_out,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
#if __CCE_AICORE__ == 310
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;
    KernelBatchedNms op(&pipe);
    op.Init(boxes, scores, idxs, scoreOrder, keep, num_out, workspace, &tilingData);
    op.Process();
}
