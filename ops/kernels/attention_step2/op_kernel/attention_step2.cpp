/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2 fwd AscendC kernel（AIV，kernel 伪代码落地）。
 * 语义真值（参考实现同构）：
 *   output[index0[m],h,c] += attn[m,h] * v[index1[m],h,c]   （index0 可重复 → 原子散射累加）
 * 结构（硬约束）：TQue<VECIN/VECOUT,2> 双缓冲流水线（禁手工事件流水线）；
 * 索引/attn TBuf 块载 + PipeBarrier<PIPE_ALL>（scatter_mean_normal.h:136 先例）。
 * 宏/签名照搬同仓先例：GET_TILING_DATA / TPipe pipe 局部变量 /
 * kernel 入口含 GM_ADDR workspace / KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
 * （farthest_point_sampling.cpp:676 先例）。
 * ⛔ 全 kernel 零 GlobalTensor 标量访问——GM 访问仅 DataCopyPad（入 4 参/出 3 参），
 *   随机索引读经 UB LocalTensor.GetValue。
 * FIX R1（实证缺陷修复）：UB 行缓冲按 hdim8=AlignUp(hDim_,8) 槽宽 pad 布局（D4），
 *   装载/计算/出向索引步长统一 k*hdim8——原 k*hDim_ 未 pad 索引在 hdim%8≠0 时头 k≥1 的
 *   VEC 指令 UB 起址非 32B 对齐（507035 ADDR_MISALIGN）。api-datacopy.md「UB 端起始地址
 *   32B 对齐」：行偏移字节必须是 32 的倍数，索引步长必须与布局步长一致。
 * OPT1（profiling 驱动）：run-length 局部合并——
 *   ① 写侧：相邻边 idx0 相同时 output 行在 UB 内 acc 合并（run 首边 Muls、run 内边
 *   Muls+Add），run 结束单次原子出向——散射写次数 = run 数，冲突流（index0 重复）GM 原子
 *   事务量按 run 长度倍减（实测 mte3_ratio 0.940 饱和形态）；
 *   ② 读侧：相邻边 idx1 相同时 v 行跨边复用（持有 DeQue 后槽），同地址重复 gather
 *   读收敛为单次 MTE2（实测 mte2_ratio 0.988 饱和形态）；
 *   run 检测作用域 = mChunk 轮内（轮首状态重置，段末 flush 兜底）；普通流（无相邻重复）
 *   逐边路径与原实现同构（逐边 Alloc→Muls→EnQue→DeQue→原子写→Free），零额外同步原语；
 *   OPT1-R2（复测修正）：单边（与下一边不同 idx0 且未在 run 中）走原逐边直写路径
 *   （复测实证 acc 槽跨边持有时出向流水深度 2→1，普通流 fwd -3~-8% 回退）——
 *   run 首边判定引入 lookahead（i+1 边 idx0 UB 读），run>=2 才进入合并模式；
 *   合并仅改变浮点累加分组（UB 内顺序加），GM 原子序本非确定，
 *   跨核写同行仍原子（flush SetAtomicAdd 保留）；M 边界守卫保持路径无关外层。
 * OPT2（profiling 驱动 + 遗留普通流回退治理联动）：MTE 事务合并——
 *   ①（A1，hdim 8 倍数）逐头 DataCopyPad（v 行读/输出写各 ×h）收敛为单块 blockCount=1
 *   blockLen=C×4B——8 倍数时 pad 布局==紧凑布局（hdim8_==hDim_），单块搬运与逐头循环
 *   字节级等价，MTE 事务数 h→1（普通流每边 MTE2+MTE3 事务 2h→2；实测形态 = mte3
 *   0.870/0.840 由 12B 微事务 ×h 饱和，事务数为主因）；
 *   ②（A2，hdim%8≠0 且 hdim≤64）紧凑行布局 + masked 逐头 V 通道（pad 档复用向量通道）：
 *   行槽按 C=h*hdim 紧凑排布（槽宽 (AlignUp8(C)+64)×4B，64 元素窗口富余），读/写单块
 *   （⛔ 不用多块 stride：DataCopyPad srcStride 本机 MTE2 实测不生效，farthest_point_sampling.cpp:533
 *   双源实证），V 计算按 64 元素窗口 masked Muls/Add（窗口起址 32B 对齐
 *   align8down、mask 位图选头内元素、头跨窗拆分 len 封顶——count 形态下限不适用于
 *   mask 形态；hdim=12 masked ≥8 位与 mask 位图 WRS 同类已实证；hdim<8 masked <8 位为
 *   本轮验证点，trap 即回退）；hdim>64 整体保持旧路径（pad 布局逐头 MTE，实测用例均未
 *   覆盖，不给未测路径引入新风险）。M 边界守卫保持路径无关外层，三分支（8 倍数/
 *   紧凑/hdim>64）守卫一致。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint64_t VEC_COUNT_ALIGN = 8;   // Vector 指令 count 硬下限 8
constexpr uint64_t BLOCK_BYTES = 32;      // UB 缓冲 32B 对齐粒度
constexpr uint64_t VEC_WINDOW = 64;       // OPT2：fp32 单 repeat 窗口（256B），masked 逐头通道粒度
} // namespace

class AttentionStep2Kernel {
  public:
    __aicore__ inline AttentionStep2Kernel() = delete;

    __aicore__ inline ~AttentionStep2Kernel() = default;

    __aicore__ inline AttentionStep2Kernel(TPipe *pipe, GM_ADDR attn, GM_ADDR v, GM_ADDR index0, GM_ADDR index1,
        GM_ADDR out, const AttentionStep2TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.hHead), hDim_(tiling.hDim),
          cTotal_(tiling.cTotal), mChunk_(tiling.mChunk), cChunk_(tiling.cChunk) {
        InitTask(tiling);
        InitGM(attn, v, index0, index1, out);
        InitBuffer();
    }

  private:
    // 分核（D2 裁决 B）：核心 k 处理 [k*avg, k*avg+avg)，尾核 [., mTotal)（与 host 公式一一对应）
    __aicore__ inline void InitTask(const AttentionStep2TilingData &tiling) {
        avgTaskNum_ = tiling.avgTaskNum;
        usedCoreNum_ = tiling.usedCoreNum;
        taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * avgTaskNum_;
        taskEndIdx_ = taskStartIdx_ + avgTaskNum_;
        if (static_cast<uint64_t>(blkIdx_) == usedCoreNum_ - 1) {
            taskEndIdx_ = mTotal_; // 尾核余量（tailTaskNum = M - (usedCoreNum-1)*avgTaskNum）
        }
    }

    __aicore__ inline void InitGM(GM_ADDR attn, GM_ADDR v, GM_ADDR index0, GM_ADDR index1, GM_ADDR out) {
        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attn));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v));
        index0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    }

    __aicore__ inline void InitBuffer() {
        hdim8_ = AlignUp(hDim_, VEC_COUNT_ALIGN); // 头 k 槽位 [k*hdim8_, k*hdim8_+hDim_)（D4 pad 布局）
        // OPT2-A2：非 8 倍数 hdim（≤VEC_WINDOW）走紧凑行布局（行槽 = C=h*hdim floats 连续，
        // 尾部 +64 元素富余覆盖 masked 窗口越界读）；8 倍数与 hdim>64 保持 pad 布局（hdim>64 旧路径）
        isCompact_ = (hDim_ != hdim8_) && (hDim_ <= VEC_WINDOW);
        cPad8_ = AlignUp(cTotal_, VEC_COUNT_ALIGN);
        rowBytes_ = isCompact_ ? (cPad8_ + VEC_WINDOW) * sizeof(float) : hHead_ * hdim8_ * sizeof(float);
        idxBytes_ = AlignUp(mChunk_ * sizeof(int32_t), BLOCK_BYTES);
        attnBytes_ = AlignUp(mChunk_ * hHead_ * sizeof(float), BLOCK_BYTES);
        pipe_->InitBuffer(idx0Buf_, idxBytes_);
        pipe_->InitBuffer(idx1Buf_, idxBytes_);
        pipe_->InitBuffer(attnBuf_, attnBytes_);
        pipe_->InitBuffer(tmpBuf_, rowBytes_); // OPT1：run 内边 Muls 中转（acc+=v*a 的 tmp）
        pipe_->InitBuffer(rowInQue_, DOUBLE_BUFFER, rowBytes_);
        pipe_->InitBuffer(rowOutQue_, DOUBLE_BUFFER, rowBytes_);
        idx0Ub_ = idx0Buf_.Get<int32_t>();
        idx1Ub_ = idx1Buf_.Get<int32_t>();
        attnUb_ = attnBuf_.Get<float>();
        tmpUb_ = tmpBuf_.Get<float>();
    }

    // OPT2-A2：紧凑行布局逐头 masked 缩放（dst[头 k 区] = src[头 k 区] × a）。
    // 64 元素窗口（fp32 单 repeat），窗口起址 32B 对齐（align8down），mask 位图选头内元素，
    // 头跨窗拆分（len ≤ 64-lo 封顶）——单窗口覆盖 hdim≤57 全部元素（hdim≤63 至多 2 窗）。
    __aicore__ inline void MaskedScaleHead(LocalTensor<float> dst, LocalTensor<float> src, uint64_t k, float a) {
        uint64_t covered = 0;
        while (covered < hDim_) {
            uint64_t start = k * hDim_ + covered;
            uint64_t aligned = start & ~(VEC_COUNT_ALIGN - 1);
            uint64_t lo = start - aligned;
            uint64_t len = hDim_ - covered;
            if (len > VEC_WINDOW - lo) {
                len = VEC_WINDOW - lo;
            }
            uint64_t mask[2] = {((1ULL << len) - 1) << lo, 0};
            Muls(dst[aligned], src[aligned], a, mask, 1, UnaryRepeatParams{});
            covered += len;
        }
    }

    // OPT2-A2：紧凑行布局逐头 masked 累加（dst[头 k 区] += src[头 k 区]）
    __aicore__ inline void MaskedAddHead(LocalTensor<float> dst, LocalTensor<float> src, uint64_t k) {
        uint64_t covered = 0;
        while (covered < hDim_) {
            uint64_t start = k * hDim_ + covered;
            uint64_t aligned = start & ~(VEC_COUNT_ALIGN - 1);
            uint64_t lo = start - aligned;
            uint64_t len = hDim_ - covered;
            if (len > VEC_WINDOW - lo) {
                len = VEC_WINDOW - lo;
            }
            uint64_t mask[2] = {((1ULL << len) - 1) << lo, 0};
            Add(dst[aligned], dst[aligned], src[aligned], mask, 1, BinaryRepeatParams{});
            covered += len;
        }
    }

    // OPT2：v 行 GM→UB 装载——8 倍数（pad==紧凑）与紧凑布局单块整行（MTE 事务 h→1）；
    // hdim>64 非 8 倍数保持逐头 pad 布局装载（旧路径）
    __aicore__ inline void LoadVRow(LocalTensor<float> vUb, int64_t base1) {
        if (hDim_ == hdim8_ || isCompact_) {
            DataCopyPad(vUb, vGm_[base1], {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {});
        } else {
            for (uint64_t k = 0; k < hHead_; ++k) {
                DataCopyPad(vUb[k * hdim8_], vGm_[base1 + static_cast<int64_t>(k * hDim_)],
                    {1, static_cast<uint32_t>(hDim_ * sizeof(float)), 0, 0, 0}, {});
            }
        }
    }

    // OPT2：缩放行 GM 原子出向——8 倍数与紧凑布局单块整行（MTE 事务 h→1，D2 MTE3 事务效率）；
    // hdim>64 非 8 倍数保持逐头有效字节出向（旧路径；pad 长度绝不进入原子出向，D4）
    __aicore__ inline void StoreOutRow(int64_t idx0, LocalTensor<float> &rowLocal) {
        SetAtomicAdd<float>();
        if (hDim_ == hdim8_ || isCompact_) {
            DataCopyPad(outGm_[idx0 * static_cast<int64_t>(cTotal_)], rowLocal,
                {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0});
        } else {
            // hdim 非 8 倍数：逐头有效字节出向（D4；FIX R1：UB src 起址 k*hdim8_ 32B 对齐；
            // GM 端非 32B 对齐有效长度的原子出向行为已按 hdim=12 用例复跑实测验证）
            for (uint64_t k = 0; k < hHead_; ++k) {
                DataCopyPad(outGm_[idx0 * static_cast<int64_t>(cTotal_) + static_cast<int64_t>(k * hDim_)],
                    rowLocal[k * hdim8_], {1, static_cast<uint32_t>(hDim_ * sizeof(float)), 0, 0, 0});
            }
        }
        SetAtomicNone();
    }

    // OPT1：run 结束单次原子出向（EnQue→DeQue 内建 V→MTE3 同步；SetAtomicAdd/None 收敛单次，D3.4）
    __aicore__ inline void FlushOut(int64_t idx0, LocalTensor<float> &accHold) {
        rowOutQue_.EnQue(accHold);
        LocalTensor<float> accLocal = rowOutQue_.DeQue<float>();
        StoreOutRow(idx0, accLocal);
        rowOutQue_.FreeTensor(accLocal);
    }

    // 逐边直写路径（OPT1-R2：单边 run 走原实现同构路径，保持双缓冲出向流水零回退）
    __aicore__ inline void WriteSingleEdge(int64_t idx0, LocalTensor<float> &vLocal, uint64_t i,
        uint64_t scaleCntBase) {
        LocalTensor<float> outUb = rowOutQue_.AllocTensor<float>();
        if (isCompact_) {
            // OPT2-A2：紧凑布局 masked 逐头缩放
            for (uint64_t k = 0; k < hHead_; ++k) {
                float a = attnUb_.GetValue(i * hHead_ + k);
                MaskedScaleHead(outUb, vLocal, k, a);
            }
        } else {
            for (uint64_t k = 0; k < hHead_; ++k) {
                float a = attnUb_.GetValue(i * hHead_ + k);
                for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
                    uint64_t cnt = hDim_ - c0;
                    if (cnt > scaleCntBase) {
                        cnt = scaleCntBase;
                    }
                    if (cnt < VEC_COUNT_ALIGN) {
                        cnt = VEC_COUNT_ALIGN;
                    }
                    Muls(outUb[k * hdim8_ + c0], vLocal[k * hdim8_ + c0], a, static_cast<uint32_t>(cnt));
                }
            }
        }
        rowOutQue_.EnQue(outUb);
        LocalTensor<float> outLocal = rowOutQue_.DeQue<float>();
        StoreOutRow(idx0, outLocal);
        rowOutQue_.FreeTensor(outLocal);
    }

    // 逐边处理（OPT1：run-length 局部合并，写侧 idx0 acc 合并 + 读侧 idx1 v 行复用；单边走原路径）
    __aicore__ inline void ProcessEdges(uint64_t mCnt) {
        uint64_t scaleCntBase = (hDim_ < VEC_COUNT_ALIGN) ? VEC_COUNT_ALIGN : cChunk_;
        bool carried = false; // 写侧 run 状态：acc 槽持有中（作用域 = 本 mChunk 轮，轮边界即 flush 边界）
        int64_t curIdx0 = 0;
        bool haveV = false; // 读侧 run 状态：v 行槽持有中
        int64_t curIdx1 = 0;
        LocalTensor<float> vHold;
        LocalTensor<float> accHold;
        int64_t curIdx0Next = (mCnt > 0) ? static_cast<int64_t>(idx0Ub_.GetValue(0)) : 0; // R5 滚动缓存
        int64_t curIdx1Next = (mCnt > 0) ? static_cast<int64_t>(idx1Ub_.GetValue(0)) : 0;
        for (uint64_t i = 0; i < mCnt; ++i) {
            // OPT1-R5：idx 滚动缓存——主读复用上轮 lookahead 值（每边 S 读恒 2 次，与基线持平，
            // lookahead 零净增；基线普通流 scalar 占比 0.72-0.90，S 压力敏感）
            int64_t idx0 = static_cast<int64_t>(curIdx0Next); // UB 标量读
            int64_t idx1 = static_cast<int64_t>(curIdx1Next);
            bool hasNext = (i + 1 < mCnt);
            int64_t nextIdx0 = hasNext ? static_cast<int64_t>(idx0Ub_.GetValue(i + 1)) : 0;
            int64_t nextIdx1 = hasNext ? static_cast<int64_t>(idx1Ub_.GetValue(i + 1)) : 0;

            // 读侧：idx1 相邻重复 → 复用已装载 v 行，同地址重复 gather 收敛单次 MTE2
            if (!haveV || idx1 != curIdx1) {
                if (haveV) {
                    rowInQue_.FreeTensor(vHold); // 归还上一 run 槽（Free→Alloc 同槽 MTE2 重写为 TQue 标准时序）
                }
                curIdx1 = idx1;
                int64_t base1 = idx1 * static_cast<int64_t>(cTotal_); // int64 防溢出（D5.3）
                // v 行 gather 读入行槽（index1 决定；TQue 内建 MTE2→V 同步）——OPT2：单块整行装载
                // （8 倍数与紧凑布局；FIX R1：DataCopyPad GM→UB 的 UB dst 起址须 32B 对齐）
                LocalTensor<float> vUb = rowInQue_.AllocTensor<float>();
                LoadVRow(vUb, base1);
                rowInQue_.EnQue(vUb);
                vHold = rowInQue_.DeQue<float>();
                haveV = true;
            }

            // 写侧 run 首边判定（OPT1-R2）：仅"与下一边同 idx0"或"已在 run 中"才进合并模式；
            // 单边（普通流）走原逐边直写路径（WriteSingleEdge，与基线实现字节级同构）。
            // OPT1-R4：单边路径边尾按 lookahead 决定 v 槽归还——下一边需同一 v 行则持有复用
            // （冲突流读复用实测 5-13× 收益载体），否则归还（恢复基线
            // "出向期间下一边 MTE2 预取读"重叠窗口，普通流 -9~-11% 回退消除）
            bool runNext = hasNext && (nextIdx0 == idx0);
            if (!carried && !runNext) {
                WriteSingleEdge(idx0, vHold, i, scaleCntBase);
                bool nextSameV = hasNext && (nextIdx1 == curIdx1);
                if (!nextSameV) {
                    rowInQue_.FreeTensor(vHold);
                    haveV = false;
                }
                curIdx0Next = nextIdx0; // R5 滚动
                curIdx1Next = nextIdx1;
                continue;
            }

            // 核内逐头缩放（UB 索引步长 hdim8_，FIX R1）；hdim<8 / 尾段 count<8 时 pad 到 8 计算
            // ——pad 槽永不进入出向。run 首边 acc=v*a；run 内边 acc+=v*a（tmp 中转，
            // 同 V 管线顺序依赖无需 barrier）。OPT2-A2：紧凑布局走 masked 逐头通道
            if (!carried || idx0 != curIdx0) {
                if (carried) {
                    FlushOut(curIdx0, accHold); // L1：run 结束单次原子出向（写事务量 = run 数）
                }
                curIdx0 = idx0;
                accHold = rowOutQue_.AllocTensor<float>();
                carried = true;
                if (isCompact_) {
                    for (uint64_t k = 0; k < hHead_; ++k) {
                        float a = attnUb_.GetValue(i * hHead_ + k);
                        MaskedScaleHead(accHold, vHold, k, a);
                    }
                } else {
                    for (uint64_t k = 0; k < hHead_; ++k) {
                        float a = attnUb_.GetValue(i * hHead_ + k);
                        for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
                            uint64_t cnt = hDim_ - c0;
                            if (cnt > scaleCntBase) {
                                cnt = scaleCntBase;
                            }
                            if (cnt < VEC_COUNT_ALIGN) {
                                cnt = VEC_COUNT_ALIGN;
                            }
                            Muls(accHold[k * hdim8_ + c0], vHold[k * hdim8_ + c0], a, static_cast<uint32_t>(cnt));
                        }
                    }
                }
            } else if (isCompact_) {
                for (uint64_t k = 0; k < hHead_; ++k) {
                    float a = attnUb_.GetValue(i * hHead_ + k);
                    MaskedScaleHead(tmpUb_, vHold, k, a);
                    MaskedAddHead(accHold, tmpUb_, k);
                }
            } else {
                for (uint64_t k = 0; k < hHead_; ++k) {
                    float a = attnUb_.GetValue(i * hHead_ + k);
                    for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
                        uint64_t cnt = hDim_ - c0;
                        if (cnt > scaleCntBase) {
                            cnt = scaleCntBase;
                        }
                        if (cnt < VEC_COUNT_ALIGN) {
                            cnt = VEC_COUNT_ALIGN;
                        }
                        Muls(tmpUb_[k * hdim8_ + c0], vHold[k * hdim8_ + c0], a, static_cast<uint32_t>(cnt));
                        Add(accHold[k * hdim8_ + c0], accHold[k * hdim8_ + c0], tmpUb_[k * hdim8_ + c0],
                            static_cast<uint32_t>(cnt));
                    }
                }
            }
            curIdx0Next = nextIdx0; // R5 滚动（合并路径边尾）
            curIdx1Next = nextIdx1;
        }
        // 段末兜底 flush / 归还（含 mCnt=0 与单边段）
        if (carried) {
            FlushOut(curIdx0, accHold);
        }
        if (haveV) {
            rowInQue_.FreeTensor(vHold);
        }
    }

  public: // 笔误级修复：Process 定义误置 private 区，入口 extern "C" 需 public（原 :40 声明位于 public 区证实意图）
    __aicore__ inline void Process() {
        // M 边界守卫（尾段 mCnt）位于路径无关外层——多路径守卫逐路径一致
        for (uint64_t mBase = taskStartIdx_; mBase < taskEndIdx_; mBase += mChunk_) {
            uint64_t mCnt = taskEndIdx_ - mBase;
            if (mCnt > mChunk_) {
                mCnt = mChunk_;
            }
            // 索引/attn 规则流块载（DataCopyPad 4 参形态）
            DataCopyPad(idx0Ub_, index0Gm_[mBase], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
            DataCopyPad(idx1Ub_, index1Gm_[mBase], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
            DataCopyPad(
                attnUb_, attnGm_[mBase * hHead_], {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0}, {});
            PipeBarrier<PIPE_ALL>(); // TBuf 裸载后读前显式同步（禁裸读）
            ProcessEdges(mCnt);
        }
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> attnGm_, vGm_, outGm_;
    GlobalTensor<int32_t> index0Gm_, index1Gm_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> rowInQue_;   // v 行 gather 读双缓冲
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> rowOutQue_; // 缩放行原子出向双缓冲（OPT1：run acc 持有槽）
    TBuf<TPosition::VECCALC> idx0Buf_, idx1Buf_, attnBuf_, tmpBuf_; // OPT1：tmpBuf_ = run 内边 Muls 中转
    LocalTensor<int32_t> idx0Ub_, idx1Ub_;
    LocalTensor<float> attnUb_, tmpUb_;
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, hDim_, cTotal_, mChunk_, cChunk_;
    uint64_t avgTaskNum_, usedCoreNum_, rowBytes_, idxBytes_, attnBytes_, hdim8_;
    bool isCompact_; // OPT2-A2：非 8 倍数 hdim（≤64）紧凑行布局
    uint64_t cPad8_; // OPT2-A2：AlignUp8(C)（紧凑槽基本界）
};

extern "C" __global__ __aicore__ void attention_step2(GM_ADDR attn, GM_ADDR v, GM_ADDR index0, GM_ADDR index1,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    (void)workspace; // 本算子无用户 workspace（系统区由 host tiling 覆盖，入口签名保留）
    AttentionStep2Kernel kernel(&pipe, attn, v, index0, index1, output, tilingData);
    kernel.Process();
}
