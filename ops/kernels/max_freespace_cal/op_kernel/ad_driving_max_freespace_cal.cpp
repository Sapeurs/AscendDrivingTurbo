/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * MaxFreespaceCal kernel
 * ======================
 * M2（OP_STAGE=2）：K0 行行程编码 + K1 4-连通 run-union / argmax / bbox / reject。
 *
 * 契约（与 方案.md §4.3 方案 C 一致）：
 *   - 每个 block 处理 1 个 (sample, row-band)；bands>1 时跨核 CCL，BlockDim = B*bands
 *   - 自上而下扫描，只需与「上一行」的 run 合并即可保证 4-连通
 *   - union 恒取较小标签；argmax 平票取较小标签 => 扫描序最早的域获胜
 *   - parent/count 放 GM（典型 run 数很小；最坏 R=BHW/2 时退化为标量慢路径）
 *
 * dumpMode（里程碑调试用，正式验收必须置 0）：
 *   2 -> weights 输出 = comp    掩码（1.0 主域 / 0.0 非主域）
 *   3 -> weights 输出 = maskfs  （M3 填洞后，未实现）
 *   4 -> weights 输出 = maskdil （M4 膨胀后，未实现）
 *
 * 性能路径（A/B 开关见 MFC_ENABLE_VEC_K0）：
 *   true  = K0 用"整数域指示量 + 每 8 像素块求和（ReduceDataBlock）"，只有混合块/行尾
 *           才逐像素标量；writeMask 用"整行 Duplicate(0) + run 对齐中段 Duplicate(1)"
 *   false = 原始逐像素标量实现（保留对照）
 *   两条路径输出的 run 表与掩码必须逐位一致，可用 check_mask.py --stage 2 直接 A/B。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t MAX_RUNS_PER_ROW = 2048;      // W <= 4095 时一行 run 的上界
constexpr uint32_t RUN_FIELD = MAX_RUNS_PER_ROW; // 每套数组的跨度
constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t META_LEN = 8;
constexpr uint32_t BAND_META_LEN = 16; // 每带占 64B（cache line 隔离），前 6 个 int 有效

// ---------------------------------------------------------------------------
// K0（行程编码）路径开关（A/B 用）：
//   true  = 向量指示量 + 每 8 像素块求和，仅对"混合块/尾部"做标量扫描（P0-1）
//   false = 原始逐像素标量扫描（历史实现，保留做对照）
// 说明：两条路径产出的 run 表必须逐位一致，可用精度用例直接 A/B。
// ---------------------------------------------------------------------------
constexpr bool MFC_ENABLE_VEC_K0 = true;
// 行带并行（P0-3）：1 = 按 (sample, row-band) 分核，BlockDim = B*bands（需 SyncAll + __mix__(0,1)）
// 需与 op_host/max_freespace_cal.cpp 的 MFC_BAND_SPLIT 同时置 1；已开启以占满 AIV 核。
#define MFC_BAND_SPLIT 1
constexpr uint32_t VEC_BLOCK = 8;   // ReduceDataBlock 的 DataBlock = 8 个 4B 元素
constexpr uint32_t VEC_REPEAT_ELEMS = 64; // 单 repeat 处理 64 个元素（8 个 DataBlock）

__aicore__ inline uint32_t AlignBytes(uint32_t bytes)
{
    return (bytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
}
} // namespace

template <typename TilingT>
class MaxFreespaceCalKernel {
  public:
    __aicore__ inline MaxFreespaceCalKernel() = default;
    __aicore__ inline ~MaxFreespaceCalKernel() = default;

    __aicore__ inline void Init(GM_ADDR gt, GM_ADDR classIds, GM_ADDR classWeights,
        GM_ADDR gtOut, GM_ADDR weights, GM_ADDR workspace, const TilingT &tilingData)
    {
        (void)classWeights;
        b_ = tilingData.batch;
        h_ = tilingData.height;
        w_ = tilingData.width;
        dump_ = tilingData.dumpMode;
        runsCap_ = tilingData.runsCap;
        bands_ = tilingData.bands > 0U ? tilingData.bands : 1U;
        rowsPerBand_ = tilingData.rowsPerBand > 0U ? tilingData.rowsPerBand : h_;
        bandRunCap_ = tilingData.bandRunCap > 0U ? tilingData.bandRunCap : runsCap_;
        bandMetaStride_ = ((META_LEN + bands_ * BAND_META_LEN) + 15U) / 16U * 16U;
        // SIMT S1 预留（MFC_ENABLE_SIMT_K0=0 时不使用）
        rowRunCap_ = tilingData.rowRunCap;
        simtThreadNum_ = tilingData.threadNum;

        gtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gt), tilingData.totalElems);
        gtOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gtOut), tilingData.totalElems);
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights), tilingData.totalElems);
        idsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(classIds), 8);

        __gm__ uint8_t *base = reinterpret_cast<__gm__ uint8_t *>(workspace);
        const uint64_t runTotal = static_cast<uint64_t>(b_) * runsCap_;
        runRow_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offRunRow), runTotal);
        runStart_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offRunStart), runTotal);
        runEnd_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offRunEnd), runTotal);
        parent_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offParent), runTotal);
        count_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offCount), runTotal);
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base + tilingData.offMeta),
            static_cast<uint64_t>(b_) * bandMetaStride_);
        // 行带 meta：紧跟在每样本 8 个 int 之后，[B*(bands*6)]
        // 关键：band meta 每条记录 64B，基址必须 64B 对齐，否则相邻带的记录横跨同一
        // cache line，跨核 Clean 整行时会互相覆盖（曾导致“整样本/整带丢失”）。
        bandMeta_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(base + tilingData.offMeta + 64U),
            static_cast<uint64_t>(b_) * bandMetaStride_);

        const uint32_t rowBytesI = AlignBytes(w_ * sizeof(int32_t));
        const uint32_t rowBytesF = AlignBytes(w_ * sizeof(float));
        pipe_.InitBuffer(rowQue_, 1, rowBytesI);
        pipe_.InitBuffer(outQue_, 1, rowBytesI);
        pipe_.InitBuffer(maskQue_, 1, rowBytesF);
        pipe_.InitBuffer(runBuf_, 6U * RUN_FIELD * sizeof(int32_t));
        if (MFC_ENABLE_VEC_K0) {
            // 向量路径的片上缓冲：ind(int32) + 负数临时(int32) + [indF(float) | blkSum(float)]
            const uint32_t alignW = (w_ / VEC_BLOCK) * VEC_BLOCK;
            vecAlignW_ = (alignW + VEC_REPEAT_ELEMS - 1U) / VEC_REPEAT_ELEMS * VEC_REPEAT_ELEMS;
            const uint32_t nBlk = vecAlignW_ / VEC_BLOCK;
            if (vecAlignW_ > 0U) {
                pipe_.InitBuffer(indIntBuf_, vecAlignW_ * sizeof(int32_t));
                pipe_.InitBuffer(indTmpBuf_, vecAlignW_ * sizeof(int32_t));
                pipe_.InitBuffer(vecFloatBuf_,
                    vecAlignW_ * sizeof(float) + nBlk * sizeof(float));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (MFC_BAND_SPLIT && bands_ > 1U) {
            ProcessBands();
            return;
        }
        const uint32_t s = GetBlockIdx();
        if (s >= b_) {
            return;
        }
        const int32_t fs = idsGm_.GetValue(0);
        const uint64_t sampleBase = static_cast<uint64_t>(s) * h_ * w_;
        const uint32_t rBase = s * runsCap_;

        LocalTensor<int32_t> runs = runBuf_.Get<int32_t>();
        uint32_t r = 0;
        uint32_t dummy = 0;
        encodeRuns(sampleBase, 0U, h_, rBase, runs, fs, r, dummy, dummy, dummy);

        int32_t mainId = -1;
        int32_t y0 = 0;
        int32_t y1 = 0;
        int32_t x0 = 0;
        int32_t x1 = 0;
        bool rejected = false;
        bool hasFs = false;
        selectMain(rBase, r, mainId, hasFs, y0, y1, x0, x1, rejected);

        meta_.SetValue(s * bandMetaStride_ + 0, mainId);
        meta_.SetValue(s * bandMetaStride_ + 1, hasFs ? 1 : 0);
        meta_.SetValue(s * bandMetaStride_ + 2, rejected ? 1 : 0);
        meta_.SetValue(s * bandMetaStride_ + 3, y0);
        meta_.SetValue(s * bandMetaStride_ + 4, y1);
        meta_.SetValue(s * bandMetaStride_ + 5, x0);
        meta_.SetValue(s * bandMetaStride_ + 6, x1);
        meta_.SetValue(s * bandMetaStride_ + 7, 0);

        // M2：写 comp 掩码；M3/M4 在这里改成 maskfs / maskdil
        if (dump_ != 0U) {
            writeMask(sampleBase, rBase, r, mainId, hasFs, rejected, wGm_);
        }
        copyGt(sampleBase, 0U, h_); // M4 才做 unk -> fs 修补
    }

    // -----------------------------------------------------------------------
    // 行带并行：BlockDim = B * bands，blockIdx = sample * bands + band
    //   phase 1（全核并行）：本带编码 run + 带内 union
    //   SyncAll
    //   phase 2（每样本 band0）：跨带边界合并 + 路径压缩 + 计数 + argmax/bbox
    //   SyncAll
    //   phase 3（全核并行）：本带画 mask + 拷贝 gt
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessBands()
    {        const uint32_t bid = GetBlockIdx();
        const uint32_t s = bid / bands_;
        const uint32_t band = bid % bands_;
        const uint32_t y0 = band * rowsPerBand_;
        uint32_t y1 = y0 + rowsPerBand_;
        if (y1 > h_) {
            y1 = h_;
        }
        const int32_t fs = idsGm_.GetValue(0);
        const uint64_t sampleBase = static_cast<uint64_t>(s) * h_ * w_;
        const uint32_t rBase = s * runsCap_;
        const uint32_t bandBase = band * bandRunCap_;

        // ---- phase 1 ----
        LocalTensor<int32_t> runs = runBuf_.Get<int32_t>();
        uint32_t r = 0;
        uint32_t firstCnt = 0;
        uint32_t lastBegin = 0;
        uint32_t lastCnt = 0;
        if (s < b_) {
            encodeRuns(sampleBase, y0, y1, rBase + bandBase, runs, fs, r, firstCnt, lastBegin, lastCnt);
            const uint32_t bm = s * bandMetaStride_ + band * BAND_META_LEN;
            bandMeta_.SetValue(bm + 0, static_cast<int32_t>(bandBase));
            bandMeta_.SetValue(bm + 1, static_cast<int32_t>(r));
            bandMeta_.SetValue(bm + 2, static_cast<int32_t>(firstCnt));
            bandMeta_.SetValue(bm + 3, static_cast<int32_t>(lastBegin));
            bandMeta_.SetValue(bm + 4, static_cast<int32_t>(lastCnt));
            bandMeta_.SetValue(bm + 5, static_cast<int32_t>(y0));
        }
        FlushDcacheAll();
        SyncAll();
        FlushDcacheAll();

        // ---- phase 2（每样本一个 block 做全局合并）----
        if (s < b_ && band == 0U) {
            selectAllBands(s, rBase);
        }
        FlushDcacheAll();
        SyncAll();
        FlushDcacheAll();

        // ---- phase 3 ----
        if (s >= b_) {
            return;
        }
        const int32_t mainId = meta_.GetValue(s * bandMetaStride_ + 0);
        const bool hasFs = meta_.GetValue(s * bandMetaStride_ + 1) != 0;
        const bool rejected = meta_.GetValue(s * bandMetaStride_ + 2) != 0;
        if (dump_ != 0U) {
            writeMaskRange(sampleBase, rBase + bandBase, r, y0, y1, mainId, hasFs, rejected);
        }
        copyGt(sampleBase, y0, y1);
    }

  private:
    // K0：逐行扫描 gt==fs 的行程，并与上一行做 union
    // y0/y1：本 block 负责的行区间（行带并行时为一个 band）；单带时 (0,h)
    // firstCnt/lastBegin/lastCnt：首行 run 数、末行 run 起始序号与个数（供跨带合并）
    __aicore__ inline void encodeRuns(uint64_t sampleBase, uint32_t y0, uint32_t y1,
        uint32_t rBase, LocalTensor<int32_t> runs, int32_t fs, uint32_t &rOut,
        uint32_t &firstCnt, uint32_t &lastBegin, uint32_t &lastCnt)
    {
        if (MFC_ENABLE_VEC_K0 && vecAlignW_ > 0U) {
            encodeRunsBlock(sampleBase, y0, y1, rBase, runs, fs, rOut, firstCnt, lastBegin, lastCnt);
            return;
        }
        encodeRunsScalar(sampleBase, y0, y1, rBase, runs, fs, rOut, firstCnt, lastBegin, lastCnt);
    }

    // P0-1：向量指示量 + 每 8 像素块求和；只有"混合块"和行尾才走标量
    //   ind   = (gt == fs) ? 1 : 0        （整数域算术，不用 Compare/Select）
    //   blk[b] = 块内 ind 之和 (0..8)       （ReduceDataBlock<SUM>）
    //   blk==0  -> 该块全背景；blk==8 -> 该块全 fs；其余 -> 逐像素展开
    __aicore__ inline void encodeRunsBlock(uint64_t sampleBase, uint32_t y0, uint32_t y1,
        uint32_t rBase, LocalTensor<int32_t> runs, int32_t fs, uint32_t &rOut,
        uint32_t &firstCnt, uint32_t &lastBegin, uint32_t &lastCnt)
    {
        const uint32_t prevS = 0;
        const uint32_t prevE = RUN_FIELD;
        const uint32_t prevId = 2U * RUN_FIELD;
        const uint32_t curS = 3U * RUN_FIELD;
        const uint32_t curE = 4U * RUN_FIELD;
        const uint32_t curId = 5U * RUN_FIELD;

        LocalTensor<int32_t> indI = indIntBuf_.Get<int32_t>();
        LocalTensor<int32_t> tmpI = indTmpBuf_.Get<int32_t>();
        LocalTensor<float> fBase = vecFloatBuf_.Get<float>();
        LocalTensor<float> indF = fBase;
        LocalTensor<float> blk = fBase[vecAlignW_]; // vecAlignW_ 是 64 的倍数 -> 32B 对齐

        const uint32_t alignW = (w_ / VEC_BLOCK) * VEC_BLOCK;
        const uint32_t nFull = alignW / VEC_BLOCK;
        const int32_t blkMask = static_cast<int32_t>(VEC_REPEAT_ELEMS);
        const int32_t blkRepeat = static_cast<int32_t>(vecAlignW_ / VEC_REPEAT_ELEMS);

        uint32_t prevCnt = 0;
        uint32_t r = 0;
        for (uint32_t y = y0; y < y1; ++y) {
            const uint32_t rowRunBegin = r;
            LocalTensor<int32_t> row = loadRow(sampleBase + static_cast<uint64_t>(y) * w_);
            uint32_t curCnt = 0;

            if (alignW > 0U && blkRepeat > 0) {
                // ---- 1) 整数域构造指示量：|gt-fs| -> min(...,1) -> 1-该值 ----
                Adds(tmpI, row, -fs, alignW);            // d  = gt - fs
                Maxs(indI, tmpI, 0, alignW);             // p  = max(d, 0)
                Muls(tmpI, tmpI, -1, alignW);            // -d
                Maxs(tmpI, tmpI, 0, alignW);             // n  = max(-d, 0)
                Add(indI, indI, tmpI, alignW);           // |d| = p + n
                Mins(indI, indI, 1, alignW);             // 1 = 不等，0 = 相等
                Muls(indI, indI, -1, alignW);
                Adds(indI, indI, 1, alignW);             // 1 = 相等（gt == fs）
                // 尾部补齐到 64 元素整数倍，避免 ReduceDataBlock 读到脏数据
                if (vecAlignW_ > alignW) {
                    Duplicate(indI[alignW], 0, static_cast<int32_t>(vecAlignW_ - alignW));
                }
                Cast(indF, indI, RoundMode::CAST_NONE, vecAlignW_);
                PipeBarrier<PIPE_ALL>();

                // ---- 2) 每 8 元素一块求和（0..8）----
                ReduceDataBlock<ReduceType::SUM, float>(blk, indF, blkMask, blkRepeat,
                    1, 1, VEC_BLOCK);
                PipeBarrier<PIPE_ALL>();

                // ---- 3) 块级状态机：全 0 / 全 8 直接判定，混合块才逐像素 ----
                bool inRun = false;
                uint32_t s0 = 0;
                for (uint32_t b = 0; b < nFull && curCnt < MAX_RUNS_PER_ROW; ++b) {
                    const uint32_t base = b * VEC_BLOCK;
                    const float s = blk.GetValue(b);
                    if (s == 0.0f) {
                        if (inRun) {
                            const uint32_t id = r++;
                            runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                            runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                            runEnd_.SetValue(rBase + id, static_cast<int32_t>(base));
                            parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                            runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                            runs.SetValue(curE + curCnt, static_cast<int32_t>(base));
                            runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                            ++curCnt;
                            inRun = false;
                        }
                    } else if (s == static_cast<float>(static_cast<int32_t>(VEC_BLOCK))) {
                        if (!inRun) {
                            s0 = base;
                            inRun = true;
                        }
                    } else {
                        for (uint32_t i = 0; i < VEC_BLOCK; ++i) {
                            const uint32_t x = base + i;
                            if (row.GetValue(x) == fs) {
                                if (!inRun) {
                                    s0 = x;
                                    inRun = true;
                                }
                            } else if (inRun) {
                                const uint32_t id = r++;
                                runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                                runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                                runEnd_.SetValue(rBase + id, static_cast<int32_t>(x));
                                parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                                runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                                runs.SetValue(curE + curCnt, static_cast<int32_t>(x));
                                runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                                ++curCnt;
                                inRun = false;
                                if (curCnt >= MAX_RUNS_PER_ROW) {
                                    break;
                                }
                            }
                        }
                    }
                }

                // S(读 blk) -> 下一行 V(写 blk) 的显式保序
                PipeBarrier<PIPE_ALL>();

                // ---- 4) 行尾不足一个块的像素（≤7 个）----
                for (uint32_t x = alignW; x < w_ && curCnt < MAX_RUNS_PER_ROW; ++x) {
                    if (row.GetValue(x) == fs) {
                        if (!inRun) {
                            s0 = x;
                            inRun = true;
                        }
                    } else if (inRun) {
                        const uint32_t id = r++;
                        runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                        runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                        runEnd_.SetValue(rBase + id, static_cast<int32_t>(x));
                        parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                        runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                        runs.SetValue(curE + curCnt, static_cast<int32_t>(x));
                        runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                        ++curCnt;
                        inRun = false;
                    }
                }
                if (inRun && curCnt < MAX_RUNS_PER_ROW) {
                    const uint32_t id = r++;
                    runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                    runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                    runEnd_.SetValue(rBase + id, static_cast<int32_t>(w_));
                    parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                    runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                    runs.SetValue(curE + curCnt, static_cast<int32_t>(w_));
                    runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                    ++curCnt;
                }
            } else {
                // W < 8：块路径无意义，整行标量（与旧实现一致）
                uint32_t x = 0;
                while (x < w_ && curCnt < MAX_RUNS_PER_ROW) {
                    while (x < w_ && row.GetValue(x) != fs) {
                        ++x;
                    }
                    if (x >= w_) {
                        break;
                    }
                    const uint32_t s0 = x;
                    while (x < w_ && row.GetValue(x) == fs) {
                        ++x;
                    }
                    const uint32_t id = r++;
                    runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                    runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                    runEnd_.SetValue(rBase + id, static_cast<int32_t>(x));
                    parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                    runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                    runs.SetValue(curE + curCnt, static_cast<int32_t>(x));
                    runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                    ++curCnt;
                }
            }
            rowQue_.FreeTensor(row);

            uint32_t i = 0;
            uint32_t j = 0;
            while (i < curCnt && j < prevCnt) {
                const int32_t cs = runs.GetValue(curS + i);
                const int32_t ce = runs.GetValue(curE + i);
                const int32_t ps = runs.GetValue(prevS + j);
                const int32_t pe = runs.GetValue(prevE + j);
                if (cs >= pe) {
                    ++j;
                } else if (ps >= ce) {
                    ++i;
                } else {
                    unionIds(rBase, runs.GetValue(curId + i), runs.GetValue(prevId + j));
                    if (ce < pe) {
                        ++i;
                    } else if (pe < ce) {
                        ++j;
                    } else {
                        ++i;
                        ++j;
                    }
                }
            }
            for (uint32_t k = 0; k < curCnt; ++k) {
                runs.SetValue(prevS + k, runs.GetValue(curS + k));
                runs.SetValue(prevE + k, runs.GetValue(curE + k));
                runs.SetValue(prevId + k, runs.GetValue(curId + k));
            }
            if (y == y0) {
                firstCnt = r - rowRunBegin;
            }
            if (y + 1U == y1) {
                lastBegin = rowRunBegin;
                lastCnt = r - rowRunBegin;
            }
            prevCnt = curCnt;
        }
        rOut = r;
    }

    __aicore__ inline void encodeRunsScalar(uint64_t sampleBase, uint32_t y0, uint32_t y1,
        uint32_t rBase, LocalTensor<int32_t> runs, int32_t fs, uint32_t &rOut,
        uint32_t &firstCnt, uint32_t &lastBegin, uint32_t &lastCnt)
    {
        const uint32_t prevS = 0;
        const uint32_t prevE = RUN_FIELD;
        const uint32_t prevId = 2U * RUN_FIELD;
        const uint32_t curS = 3U * RUN_FIELD;
        const uint32_t curE = 4U * RUN_FIELD;
        const uint32_t curId = 5U * RUN_FIELD;

        uint32_t prevCnt = 0;
        uint32_t r = 0;
        for (uint32_t y = y0; y < y1; ++y) {
            const uint32_t rowRunBegin = r;
            LocalTensor<int32_t> row = loadRow(sampleBase + static_cast<uint64_t>(y) * w_);
            uint32_t curCnt = 0;
            uint32_t x = 0;
            while (x < w_ && curCnt < MAX_RUNS_PER_ROW) {
                while (x < w_ && row.GetValue(x) != fs) {
                    ++x;
                }
                if (x >= w_) {
                    break;
                }
                const uint32_t s0 = x;
                while (x < w_ && row.GetValue(x) == fs) {
                    ++x;
                }
                const uint32_t id = r++;
                runRow_.SetValue(rBase + id, static_cast<int32_t>(y));
                runStart_.SetValue(rBase + id, static_cast<int32_t>(s0));
                runEnd_.SetValue(rBase + id, static_cast<int32_t>(x));
                parent_.SetValue(rBase + id, static_cast<int32_t>(id));
                runs.SetValue(curS + curCnt, static_cast<int32_t>(s0));
                runs.SetValue(curE + curCnt, static_cast<int32_t>(x));
                runs.SetValue(curId + curCnt, static_cast<int32_t>(id));
                ++curCnt;
            }
            rowQue_.FreeTensor(row);

            uint32_t i = 0;
            uint32_t j = 0;
            while (i < curCnt && j < prevCnt) {
                const int32_t cs = runs.GetValue(curS + i);
                const int32_t ce = runs.GetValue(curE + i);
                const int32_t ps = runs.GetValue(prevS + j);
                const int32_t pe = runs.GetValue(prevE + j);
                if (cs >= pe) {
                    ++j;
                } else if (ps >= ce) {
                    ++i;
                } else {
                    unionIds(rBase, runs.GetValue(curId + i), runs.GetValue(prevId + j));
                    if (ce < pe) {
                        ++i;
                    } else if (pe < ce) {
                        ++j;
                    } else {
                        ++i;
                        ++j;
                    }
                }
            }
            for (uint32_t k = 0; k < curCnt; ++k) {
                runs.SetValue(prevS + k, runs.GetValue(curS + k));
                runs.SetValue(prevE + k, runs.GetValue(curE + k));
                runs.SetValue(prevId + k, runs.GetValue(curId + k));
            }
            prevCnt = curCnt;
            if (y == y0) {
                firstCnt = r - rowRunBegin;
            }
            if (y + 1U == y1) {
                lastBegin = rowRunBegin;
                lastCnt = r - rowRunBegin;
            }
        }
        rOut = r;
    }
    __aicore__ inline void selectMain(uint32_t rBase, uint32_t r, int32_t &mainId, bool &hasFs,
        int32_t &y0, int32_t &y1, int32_t &x0, int32_t &x1, bool &rejected)
    {
        for (uint32_t i = 0; i < r; ++i) {
            parent_.SetValue(rBase + i, findRoot(rBase, static_cast<int32_t>(i)));
        }
        for (uint32_t i = 0; i < r; ++i) {
            count_.SetValue(rBase + i, 0);
        }
        for (uint32_t i = 0; i < r; ++i) {
            const uint32_t root = static_cast<uint32_t>(parent_.GetValue(rBase + i));
            const int32_t len = runEnd_.GetValue(rBase + i) - runStart_.GetValue(rBase + i);
            count_.SetValue(rBase + root, count_.GetValue(rBase + root) + len);
        }

        mainId = -1;
        int32_t best = 0;
        for (uint32_t i = 0; i < r; ++i) {
            if (static_cast<uint32_t>(parent_.GetValue(rBase + i)) != i) {
                continue;
            }
            const int32_t c = count_.GetValue(rBase + i);
            if (c > best) { // 严格大于 => 平票保留最小标签
                best = c;
                mainId = static_cast<int32_t>(i);
            }
        }
        hasFs = (mainId >= 0) && (best > 0);
        rejected = false;
        y0 = 0;
        y1 = 0;
        x0 = 0;
        x1 = 0;
        if (!hasFs) {
            return;
        }
        y0 = static_cast<int32_t>(h_);
        y1 = -1;
        x0 = static_cast<int32_t>(w_);
        x1 = -1;
        for (uint32_t i = 0; i < r; ++i) {
            if (parent_.GetValue(rBase + i) != mainId) {
                continue;
            }
            const int32_t ry = runRow_.GetValue(rBase + i);
            const int32_t rs = runStart_.GetValue(rBase + i);
            const int32_t re = runEnd_.GetValue(rBase + i) - 1;
            if (ry < y0) { y0 = ry; }
            if (ry > y1) { y1 = ry; }
            if (rs < x0) { x0 = rs; }
            if (re > x1) { x1 = re; }
        }
        rejected = ((x1 - x0) * 3 < static_cast<int32_t>(w_)) &&
                   ((y1 - y0) * 3 < static_cast<int32_t>(h_));
    }

    // 行带模式：跨带合并 + 全局压缩/计数/argmax/bbox，结果写 meta（band0 执行）
    __aicore__ inline void selectAllBands(uint32_t s, uint32_t rBase)
    {
        // 0) 归一化 parent：phase 1 各带 encodeRuns 以「带内基址 bandBase」为 rBase、
        //    写入的是带内局部 id；而本函数以样本基址 rBase 为基准寻根。先把每个
        //    parent 值由「带内局部 id」重基成「样本内绝对 id」(base + v)，否则
        //    findRoot 会把 run 追到别的带/别的 run（曾导致 ~63 格掩码误差）。
        for (uint32_t k = 0; k < bands_; ++k) {
            const uint32_t bm = s * bandMetaStride_ + k * BAND_META_LEN;
            const uint32_t base = static_cast<uint32_t>(bandMeta_.GetValue(bm + 0));
            const uint32_t cnt = static_cast<uint32_t>(bandMeta_.GetValue(bm + 1));
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t idx = base + i;
                const int32_t v = parent_.GetValue(rBase + idx);
                parent_.SetValue(rBase + idx, static_cast<int32_t>(base + static_cast<uint32_t>(v)));
            }
        }

        // 1) 相邻带边界合并：band k 首行 run × band k-1 末行 run
        for (uint32_t k = 1; k < bands_; ++k) {
            const uint32_t bmPrev = s * bandMetaStride_ + (k - 1U) * BAND_META_LEN;
            const uint32_t bmCur = s * bandMetaStride_ + k * BAND_META_LEN;
            const uint32_t prevBase = static_cast<uint32_t>(bandMeta_.GetValue(bmPrev + 0));
            const uint32_t prevOff = prevBase + static_cast<uint32_t>(bandMeta_.GetValue(bmPrev + 3));
            const uint32_t prevCntBand = static_cast<uint32_t>(bandMeta_.GetValue(bmPrev + 4));
            const uint32_t curBase = static_cast<uint32_t>(bandMeta_.GetValue(bmCur + 0));
            const uint32_t curFirstCnt = static_cast<uint32_t>(bandMeta_.GetValue(bmCur + 2));
            uint32_t i = 0;
            uint32_t j = 0;
            while (i < curFirstCnt && j < prevCntBand) {
                const int32_t cs = runStart_.GetValue(rBase + curBase + i);
                const int32_t ce = runEnd_.GetValue(rBase + curBase + i);
                const int32_t ps = runStart_.GetValue(rBase + prevOff + j);
                const int32_t pe = runEnd_.GetValue(rBase + prevOff + j);
                if (cs >= pe) {
                    ++j;
                } else if (ps >= ce) {
                    ++i;
                } else {
                    unionIds(rBase, static_cast<int32_t>(curBase + i),
                        static_cast<int32_t>(prevOff + j));
                    if (ce < pe) {
                        ++i;
                    } else if (pe < ce) {
                        ++j;
                    } else {
                        ++i;
                        ++j;
                    }
                }
            }
        }

        // 2) 路径压缩 + 计数清零（只遍历各带真实 run）
        for (uint32_t k = 0; k < bands_; ++k) {
            const uint32_t bm = s * bandMetaStride_ + k * BAND_META_LEN;
            const uint32_t base = static_cast<uint32_t>(bandMeta_.GetValue(bm + 0));
            const uint32_t cnt = static_cast<uint32_t>(bandMeta_.GetValue(bm + 1));
            for (uint32_t i = 0; i < cnt; ++i) {
                parent_.SetValue(rBase + base + i, findRoot(rBase, static_cast<int32_t>(base + i)));
                count_.SetValue(rBase + base + i, 0);
            }
        }
        // 3) 每 run 像素数累加到根
        for (uint32_t k = 0; k < bands_; ++k) {
            const uint32_t bm = s * bandMetaStride_ + k * BAND_META_LEN;
            const uint32_t base = static_cast<uint32_t>(bandMeta_.GetValue(bm + 0));
            const uint32_t cnt = static_cast<uint32_t>(bandMeta_.GetValue(bm + 1));
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t idx = base + i;
                const uint32_t root = static_cast<uint32_t>(parent_.GetValue(rBase + idx));
                const int32_t len = runEnd_.GetValue(rBase + idx) - runStart_.GetValue(rBase + idx);
                count_.SetValue(rBase + root, count_.GetValue(rBase + root) + len);
            }
        }

        // 4) argmax（严格大于 => 平票保留最小标签）
        int32_t mainId = -1;
        int32_t best = 0;
        for (uint32_t k = 0; k < bands_; ++k) {
            const uint32_t bm = s * bandMetaStride_ + k * BAND_META_LEN;
            const uint32_t base = static_cast<uint32_t>(bandMeta_.GetValue(bm + 0));
            const uint32_t cnt = static_cast<uint32_t>(bandMeta_.GetValue(bm + 1));
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t idx = base + i;
                if (static_cast<uint32_t>(parent_.GetValue(rBase + idx)) != idx) {
                    continue;
                }
                const int32_t c = count_.GetValue(rBase + idx);
                if (c > best) {
                    best = c;
                    mainId = static_cast<int32_t>(idx);
                }
            }
        }
        bool hasFs = (mainId >= 0) && (best > 0);
        bool rejected = false;
        int32_t by0 = 0;
        int32_t by1 = 0;
        int32_t bx0 = 0;
        int32_t bx1 = 0;
        if (hasFs) {
            by0 = static_cast<int32_t>(h_);
            by1 = -1;
            bx0 = static_cast<int32_t>(w_);
            bx1 = -1;
            for (uint32_t k = 0; k < bands_; ++k) {
                const uint32_t bm = s * bandMetaStride_ + k * BAND_META_LEN;
                const uint32_t base = static_cast<uint32_t>(bandMeta_.GetValue(bm + 0));
                const uint32_t cnt = static_cast<uint32_t>(bandMeta_.GetValue(bm + 1));
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t idx = base + i;
                    if (parent_.GetValue(rBase + idx) != mainId) {
                        continue;
                    }
                    const int32_t ry = runRow_.GetValue(rBase + idx);
                    const int32_t rs = runStart_.GetValue(rBase + idx);
                    const int32_t re = runEnd_.GetValue(rBase + idx) - 1;
                    if (ry < by0) { by0 = ry; }
                    if (ry > by1) { by1 = ry; }
                    if (rs < bx0) { bx0 = rs; }
                    if (re > bx1) { bx1 = re; }
                }
            }
            rejected = ((bx1 - bx0) * 3 < static_cast<int32_t>(w_)) &&
                       ((by1 - by0) * 3 < static_cast<int32_t>(h_));
        }
        meta_.SetValue(s * bandMetaStride_ + 0, mainId);
        meta_.SetValue(s * bandMetaStride_ + 1, hasFs ? 1 : 0);
        meta_.SetValue(s * bandMetaStride_ + 2, rejected ? 1 : 0);
        meta_.SetValue(s * bandMetaStride_ + 3, by0);
        meta_.SetValue(s * bandMetaStride_ + 4, by1);
        meta_.SetValue(s * bandMetaStride_ + 5, bx0);
        meta_.SetValue(s * bandMetaStride_ + 6, bx1);
        meta_.SetValue(s * bandMetaStride_ + 7, 0);
    }

    // 行带掩码：只处理 [y0,y1)，run 区间为传入的 band 基址 + r 个
    __aicore__ inline void writeMaskRange(uint64_t sampleBase, uint32_t rBase, uint32_t r,
        uint32_t y0, uint32_t y1, int32_t mainId, bool hasFs, bool rejected)
    {
        uint32_t ri = 0;
        for (uint32_t y = y0; y < y1; ++y) {
            LocalTensor<float> mrow = maskQue_.AllocTensor<float>();
            while (ri < r && runRow_.GetValue(rBase + ri) < static_cast<int32_t>(y)) {
                ++ri;
            }
            if (MFC_ENABLE_VEC_K0) {
                paintMaskRowVec(mrow, rBase, r, ri, y, mainId, hasFs, rejected);
            } else {
                paintMaskRowScalar(mrow, rBase, r, ri, y, mainId, hasFs, rejected);
            }
            PipeBarrier<PIPE_ALL>();
            maskQue_.EnQue(mrow);
            mrow = maskQue_.DeQue<float>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(w_ * sizeof(float)), 0, 0, 0};
            DataCopyPad(wGm_[sampleBase + static_cast<uint64_t>(y) * w_], mrow, cp);
            maskQue_.FreeTensor(mrow);
        }
    }

    // 主域掩码 -> 0/1 float。GM 读取次数与 run 数成正比（不按像素读）
    // P0-1b：整行先 Duplicate(0)，主域 run 的**8 元素对齐中段**用 Duplicate(1) 向量填充，
    //        只有 run 首尾 ≤7 个未对齐像素走标量，长 run 场景消除逐像素 SetValue。
    __aicore__ inline void writeMask(uint64_t sampleBase, uint32_t rBase, uint32_t r,
        int32_t mainId, bool hasFs, bool rejected, GlobalTensor<float> dst)
    {
        uint32_t ri = 0;
        for (uint32_t y = 0; y < h_; ++y) {
            LocalTensor<float> mrow = maskQue_.AllocTensor<float>();
            while (ri < r && runRow_.GetValue(rBase + ri) < static_cast<int32_t>(y)) {
                ++ri;
            }
            if (MFC_ENABLE_VEC_K0) {
                paintMaskRowVec(mrow, rBase, r, ri, y, mainId, hasFs, rejected);
            } else {
                paintMaskRowScalar(mrow, rBase, r, ri, y, mainId, hasFs, rejected);
            }
            PipeBarrier<PIPE_ALL>(); // 标量/向量写 UB -> MTE3 搬运之间必须显式保序
            maskQue_.EnQue(mrow);
            mrow = maskQue_.DeQue<float>();
            // UB -> GM 只有 3 参数版本（GlobalTensor + LocalTensor + DataCopyExtParams）
            // DAV_3510 的 DataCopyExtParams 必须显式补齐 rsv（第 5 个参数）
            DataCopyExtParams cp{1, static_cast<uint32_t>(w_ * sizeof(float)), 0, 0, 0};
            DataCopyPad(dst[sampleBase + static_cast<uint64_t>(y) * w_], mrow, cp);
            maskQue_.FreeTensor(mrow);
        }
    }

    // 向量画行：整行清零 + 主域 run 的对齐中段 Duplicate(1) + 首尾标量
    __aicore__ inline void paintMaskRowVec(LocalTensor<float> mrow, uint32_t rBase,
        uint32_t r, uint32_t &ri, uint32_t y, int32_t mainId, bool hasFs, bool rejected)
    {
        Duplicate(mrow, 0.0f, static_cast<int32_t>(w_));
        uint32_t k = ri;
        while (k < r && runRow_.GetValue(rBase + k) == static_cast<int32_t>(y)) {
            const int32_t rs = runStart_.GetValue(rBase + k);
            const int32_t re = runEnd_.GetValue(rBase + k);
            const bool inComp = hasFs && !rejected && (parent_.GetValue(rBase + k) == mainId);
            if (inComp) {
                const uint32_t rsU = static_cast<uint32_t>(rs);
                const uint32_t reU = static_cast<uint32_t>(re);
                const uint32_t vecS = (rsU + (VEC_BLOCK - 1U)) & ~(VEC_BLOCK - 1U);
                const uint32_t vecE = reU & ~(VEC_BLOCK - 1U);
                if (vecE > vecS) {
                    Duplicate(mrow[vecS], 1.0f, static_cast<int32_t>(vecE - vecS));
                    for (uint32_t t = rsU; t < vecS; ++t) {
                        mrow.SetValue(t, 1.0f);
                    }
                    for (uint32_t t = vecE; t < reU; ++t) {
                        mrow.SetValue(t, 1.0f);
                    }
                } else {
                    for (uint32_t t = rsU; t < reU; ++t) {
                        mrow.SetValue(t, 1.0f);
                    }
                }
            }
            ++k;
        }
        ri = k;
    }

    __aicore__ inline void paintMaskRowScalar(LocalTensor<float> mrow, uint32_t rBase,
        uint32_t r, uint32_t &ri, uint32_t y, int32_t mainId, bool hasFs, bool rejected)
    {
        uint32_t x = 0;
        uint32_t k = ri;
        while (x < w_) {
            if (k >= r || runRow_.GetValue(rBase + k) > static_cast<int32_t>(y)) {
                while (x < w_) {
                    mrow.SetValue(x, 0.0f);
                    ++x;
                }
                break;
            }
            const int32_t rs = runStart_.GetValue(rBase + k);
            const int32_t re = runEnd_.GetValue(rBase + k);
            const bool inComp = hasFs && !rejected && (parent_.GetValue(rBase + k) == mainId);
            const float v = inComp ? 1.0f : 0.0f;
            while (static_cast<int32_t>(x) < rs) {
                mrow.SetValue(x, 0.0f);
                ++x;
            }
            while (static_cast<int32_t>(x) < re) {
                mrow.SetValue(x, v);
                ++x;
            }
            ++k;
        }
        ri = k;
    }

    __aicore__ inline void copyGt(uint64_t sampleBase, uint32_t y0, uint32_t y1)
    {
        // 只用 DataCopy(GM->UB) + DataCopy(UB->UB) + DataCopyPad(UB->GM)：
        // VECIN 缓冲不直接写 GM（A5 上 MTE3 可能被跳过，见 M1 说明）
        const uint32_t vec = (w_ / 8U) * 8U;
        for (uint32_t y = y0; y < y1; ++y) {
            const uint64_t off = sampleBase + static_cast<uint64_t>(y) * w_;
            LocalTensor<int32_t> src = loadRow(off);
            LocalTensor<int32_t> out = outQue_.AllocTensor<int32_t>();
            if (vec > 0U) {
                DataCopy(out, src, vec);
                PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t x = vec; x < w_; ++x) {
                out.SetValue(x, src.GetValue(x));
            }
            PipeBarrier<PIPE_ALL>();
            outQue_.EnQue(out);
            out = outQue_.DeQue<int32_t>();
            rowQue_.FreeTensor(src);
            DataCopyExtParams cp{1, static_cast<uint32_t>(w_ * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(gtOutGm_[off], out, cp);
            outQue_.FreeTensor(out);
        }
    }

    __aicore__ inline LocalTensor<int32_t> loadRow(uint64_t off)
    {
        LocalTensor<int32_t> row = rowQue_.AllocTensor<int32_t>();
        DataCopyParams cp{1, static_cast<uint16_t>(w_ * sizeof(int32_t)), 0, 0};
        DataCopyPadParams pp{false, 0, 0, 0};
        DataCopyPad(row, gtGm_[off], cp, pp);
        rowQue_.EnQue(row);
        return rowQue_.DeQue<int32_t>();
    }

    // 跨核共享 GM：GlobalTensor::SetValue 先写本核 DCache，必须显式 Clean+Invalid
    // 才能保证其它核/后续读看到最新值（ENTIRE_DATA_CACHE 忽略入参地址，刷整块）
    __aicore__ inline void FlushDcacheAll()
    {
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(runRow_);
    }

    __aicore__ inline int32_t findRoot(uint32_t rBase, int32_t x)
    {
        int32_t root = x;
        int32_t p = parent_.GetValue(rBase + root);
        uint32_t guard = 0;
        while (p != root && guard <= runsCap_) {
            root = p;
            p = parent_.GetValue(rBase + root);
            ++guard;
        }
        int32_t cur = x;
        while (cur != root) {
            const int32_t nxt = parent_.GetValue(rBase + cur);
            parent_.SetValue(rBase + cur, root);
            cur = nxt;
        }
        return root;
    }

    __aicore__ inline void unionIds(uint32_t rBase, int32_t a, int32_t b)
    {
        const int32_t ra = findRoot(rBase, a);
        const int32_t rb = findRoot(rBase, b);
        if (ra == rb) {
            return;
        }
        if (ra < rb) {
            parent_.SetValue(rBase + rb, ra);
        } else {
            parent_.SetValue(rBase + ra, rb);
        }
    }

  private:
    TPipe pipe_;
    TQue<TPosition::VECIN, 1> rowQue_;
    TQue<TPosition::VECOUT, 1> outQue_;
    TQue<TPosition::VECOUT, 1> maskQue_;
    TBuf<TPosition::VECCALC> runBuf_;
    // P0-1 向量路径缓冲（MFC_ENABLE_VEC_K0=false 时不分配、不使用）
    TBuf<TPosition::VECCALC> indIntBuf_;
    TBuf<TPosition::VECCALC> indTmpBuf_;
    TBuf<TPosition::VECCALC> vecFloatBuf_;
    uint32_t vecAlignW_ = 0;

    GlobalTensor<int32_t> gtGm_;
    GlobalTensor<int32_t> gtOutGm_;
    GlobalTensor<float> wGm_;
    GlobalTensor<int32_t> idsGm_;

    GlobalTensor<int32_t> runRow_;
    GlobalTensor<int32_t> runStart_;
    GlobalTensor<int32_t> runEnd_;
    GlobalTensor<int32_t> parent_;
    GlobalTensor<int32_t> count_;
    GlobalTensor<int32_t> meta_;
    GlobalTensor<int32_t> bandMeta_;

    uint32_t b_ = 0;
    uint32_t h_ = 0;
    uint32_t w_ = 0;
    uint32_t dump_ = 0;
    uint32_t runsCap_ = 0;
    // 行带并行
    uint32_t bands_ = 1;
    uint32_t rowsPerBand_ = 0;
    uint32_t bandRunCap_ = 0;
    uint32_t bandMetaStride_ = META_LEN + BAND_META_LEN;
    uint32_t rowRunCap_ = 0;      // SIMT S1：单行 run 容量
    uint32_t simtThreadNum_ = 0;  // SIMT S1：线程数
};

extern "C" __global__ __aicore__ void ad_driving_max_freespace_cal(GM_ADDR gt, GM_ADDR classIds, GM_ADDR classWeights,
    GM_ADDR gtOut, GM_ADDR weights, GM_ADDR workspace, GM_ADDR tiling)
{
#if MFC_BAND_SPLIT
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0); // SyncAll 硬同步要求 __mix__(0,1)
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    GET_TILING_DATA(tilingData, tiling);
    MaxFreespaceCalKernel<decltype(tilingData)> op;
    op.Init(gt, classIds, classWeights, gtOut, weights, workspace, tilingData);
    op.Process();
}
