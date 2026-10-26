/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_grad bwd AscendC kernel（AIV，kernel 伪代码落地）。
 * 语义真值（参考实现同构）：
 *   grad_attn[m,h] = Σ_c grad_out[index0[m],h,c] * v[index1[m],h,c]   （c 维归约 → 核内直写，D3.3）
 *   grad_v[index1[m],h,c] += grad_out[index0[m],h,c] * attn[m,h]       （index1 可重复 → 原子散射，D3.2）
 * 结构（硬约束）：TQue<VECIN/VECOUT,2> 双缓冲流水线（bev_pool_v3_grad.cpp:12 事件先例仅参考，
 * 本设计 TQue 基线，无 S 归约门控/无 FetchEventID）；索引/attn TBuf 块载 + PipeBarrier。
 * grad_attn 归约分档（D3.3 + D4）：
 *   hdim∈[8,64]  → Mul + WholeReduceSum 单 repeat（非 8 倍数 pad 后 mask 位图排 pad 垃圾）
 *   hdim>64      → 64-chunk 部分和 + 二级归约（全 V 无标量读；host 守卫 hdim<=4096）
 *   hdim<8       → 标量兜底（避免跨头 pad 污染，正确性优先，D4 第三档）
 * ⛔ 全 kernel 零 GlobalTensor 标量访问。
 * FIX R1（缺陷同类点修复）：UB 行缓冲按 hdim8=AlignUp(hDim_,8) 槽宽 pad 布局（D4），
 *   go/v 行装载、Mul/Muls/标量兜底索引、原子出向 src 步长统一 k*hdim8——原 k*hDim_ 未 pad
 *   索引在 hdim%8≠0 时 VEC 指令 UB 起址非 32B 对齐（507035，fwd 同型实证）。
 *   api-datacopy.md「UB 端起始地址 32B 对齐」：行偏移字节必须是 32 的倍数。
 * OPT1（profiling 驱动）：run-length 局部合并——
 *   ① 读侧：相邻边 idx0/idx1 相同时 go/v 行跨边复用（持有 DeQue 后槽），同地址重复
 *   gather 读收敛单次 MTE2（bwd 实测 mte2_ratio 0.964 / 0.965 饱和形态）；
 *   ② 写侧：相邻边 idx1 相同时 grad_v 行在 UB 内 acc 合并（run 首边 Muls、run 内边
 *   Muls+Add tmp 中转），run 结束单次原子出向——散射写次数 = run 数（bwd index1 全重复
 *   单行 1024 次原子加实测 10.38× 膨胀形态）；
 *   grad_attn 归约路径不动（每边必算，gAttn 直写攒批语义保持）；标量兜底路径（hdim<8）与
 *   向量主路径共用同一 run 状态机（路径一致性）；run 检测作用域 = mChunk 轮内，段末
 *   flush 兜底；普通流逐边路径与原实现同构；合并仅改变浮点累加分组（累加序声明非确定），
 *   跨核写同行仍原子；M 边界守卫保持路径无关外层。
 *   OPT1-R2（复测修正）：grad_v 单边（与下一边不同 idx1 且未在 run 中）走原逐边
 *   直写路径（复测实证 acc 槽跨边持有时出向流水深度 2→1，普通流 bwd 回退）——
 *   run 首边判定引入 lookahead（i+1 边 idx1 UB 读），run>=2 才进入合并模式。
 * OPT2（profiling 驱动 + 遗留普通流回退治理联动）：MTE 事务合并——
 *   ①（A1，hdim 8 倍数）go/v 行读与 grad_v 写的逐头 DataCopyPad（各 ×h）收敛为单块
 *   blockCount=1 blockLen=C×4B——8 倍数时 pad 布局==紧凑布局，字节级等价，MTE 事务数 h→1；
 *   ②（A2，hdim%8≠0 且 hdim≤64）紧凑行布局 + masked 逐头 V 通道：go/v 行读/grad_v 写单块
 *   （⛔ 不用多块 stride：DataCopyPad srcStride 本机 MTE2 实测不生效，farthest_point_sampling.cpp:533）；
 *   grad_attn 归约按 64 元素窗口 masked Mul + masked WholeReduceSum（窗口起址 32B 对齐
 *   align8down、mask 位图选头内元素）——hdim<8 标量兜底路径在紧凑布局下升级为 masked 向量
 *   通道（逐边 ~42 次 S 读改写 → h 次 V Mul+WRS；hdim=12 masked ≥8 位同类已实证，
 *   hdim<8 masked <8 位为本轮验证点，trap 即回退）；grad_v 缩放 masked Muls/Muls+Add。
 *   hdim>64 整体保持旧路径（pad 布局逐头 MTE + 旧归约结构，实测用例均未覆盖）。
 *   grad_attn 直写攒批语义不动（每 (m,h) 唯一写者，D3.3）；M 边界守卫路径无关外层，
 *   三分支（8 倍数/紧凑/hdim>64）守卫一致；标量兜底路径删除后无多路径守卫遗漏（守卫仍在外层）。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint64_t VEC_COUNT_ALIGN = 8;  // Vector 指令 count 硬下限 8
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint32_t PARTIAL_SLOTS = 64;   // 二级归约 scratch 槽数（hdim<=4096 → 部分和数 <= 64）
constexpr uint64_t VEC_WINDOW = 64;      // OPT2：fp32 单 repeat 窗口（256B），masked 逐头通道粒度
} // namespace

class AttentionStep2GradKernel {
  public:
    __aicore__ inline AttentionStep2GradKernel() = delete;

    __aicore__ inline ~AttentionStep2GradKernel() = default;

    __aicore__ inline AttentionStep2GradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR attn, GM_ADDR v, GM_ADDR index0,
        GM_ADDR index1, GM_ADDR gradAttn, GM_ADDR gradV, const AttentionStep2GradTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.hHead), hDim_(tiling.hDim),
          cTotal_(tiling.cTotal), mChunk_(tiling.mChunk), cChunk_(tiling.cChunk) {
        InitTask(tiling);
        InitGM(gradOut, attn, v, index0, index1, gradAttn, gradV);
        InitBuffer();
    }

  private:
    __aicore__ inline void InitTask(const AttentionStep2GradTilingData &tiling) {
        avgTaskNum_ = tiling.avgTaskNum;
        usedCoreNum_ = tiling.usedCoreNum;
        taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * avgTaskNum_;
        taskEndIdx_ = taskStartIdx_ + avgTaskNum_;
        if (static_cast<uint64_t>(blkIdx_) == usedCoreNum_ - 1) {
            taskEndIdx_ = mTotal_;
        }
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR attn, GM_ADDR v, GM_ADDR index0, GM_ADDR index1,
        GM_ADDR gradAttn, GM_ADDR gradV) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attn));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v));
        index0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        gradAttnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradAttn));
        gradVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradV));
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
        // gAttn 尾部 +8 float 冗余：防 h=1 时 WholeReduceSum fp32 结果 8B 写越界末槽
        gAttnBytes_ = AlignUp((mChunk_ * hHead_ + PARTIAL_SLOTS / VEC_COUNT_ALIGN) * sizeof(float), BLOCK_BYTES);
        pipe_->InitBuffer(idx0Buf_, idxBytes_);
        pipe_->InitBuffer(idx1Buf_, idxBytes_);
        pipe_->InitBuffer(attnBuf_, attnBytes_);
        pipe_->InitBuffer(gAttnBuf_, gAttnBytes_);
        pipe_->InitBuffer(prodBuf_, rowBytes_);
        pipe_->InitBuffer(partialBuf_, PARTIAL_SLOTS * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, rowBytes_); // OPT1：run 内边 Muls 中转（acc+=go*a 的 tmp）
        pipe_->InitBuffer(goInQue_, DOUBLE_BUFFER, rowBytes_);
        pipe_->InitBuffer(vInQue_, DOUBLE_BUFFER, rowBytes_);
        pipe_->InitBuffer(rowOutQue_, DOUBLE_BUFFER, rowBytes_);
        idx0Ub_ = idx0Buf_.Get<int32_t>();
        idx1Ub_ = idx1Buf_.Get<int32_t>();
        attnUb_ = attnBuf_.Get<float>();
        gAttnUb_ = gAttnBuf_.Get<float>();
        prodUb_ = prodBuf_.Get<float>();
        partialUb_ = partialBuf_.Get<float>();
        tmpUb_ = tmpBuf_.Get<float>();
    }

    // OPT2-A2：紧凑行布局窗口参数（头 k 第 covered 元素起的 64 元素窗口：32B 对齐起址 + mask 位图）。
    // 返回本窗口覆盖元素数 len；aligned/lo/mask 由调用方按窗口推进。
    __aicore__ inline uint64_t MaskedWindow(uint64_t k, uint64_t covered, uint64_t &aligned, uint64_t mask[2]) {
        uint64_t start = k * hDim_ + covered;
        aligned = start & ~(VEC_COUNT_ALIGN - 1);
        uint64_t lo = start - aligned;
        uint64_t len = hDim_ - covered;
        if (len > VEC_WINDOW - lo) {
            len = VEC_WINDOW - lo;
        }
        mask[0] = (len >= VEC_WINDOW) ? ~0ULL : (((1ULL << len) - 1) << lo);
        mask[1] = 0;
        return len;
    }

    // OPT2-A2：紧凑行布局逐头 masked 缩放（dst[头 k 区] = src[头 k 区] × a）
    __aicore__ inline void MaskedScaleHead(LocalTensor<float> dst, LocalTensor<float> src, uint64_t k, float a) {
        uint64_t covered = 0;
        while (covered < hDim_) {
            uint64_t aligned;
            uint64_t mask[2];
            uint64_t len = MaskedWindow(k, covered, aligned, mask);
            Muls(dst[aligned], src[aligned], a, mask, 1, UnaryRepeatParams{});
            covered += len;
        }
    }

    // OPT2-A2：紧凑行布局逐头 masked 累加（dst[头 k 区] += src[头 k 区]）
    __aicore__ inline void MaskedAddHead(LocalTensor<float> dst, LocalTensor<float> src, uint64_t k) {
        uint64_t covered = 0;
        while (covered < hDim_) {
            uint64_t aligned;
            uint64_t mask[2];
            uint64_t len = MaskedWindow(k, covered, aligned, mask);
            Add(dst[aligned], dst[aligned], src[aligned], mask, 1, BinaryRepeatParams{});
            covered += len;
        }
    }

    // OPT2-A2：紧凑行布局逐头 masked 乘积 + 归约（dstSlot = Σ 头 k 区 go·v）。
    // 每窗口：masked Mul（prod 窗口区）+ masked WholeReduceSum（prod 窗口区 → 部分和）；
    // 单窗口（hdim≤57）直接落 dstSlot；跨窗（hdim 58..63 非 8 倍数）经 partialUb_ 两段和
    //     S 兜底合并（罕见路径：PipeBarrier 后 SetValue，同步纪律）。
    __aicore__ inline void MaskedReduceHead(
        LocalTensor<float> goLocal, LocalTensor<float> vLocal, uint64_t k, LocalTensor<float> dstSlot) {
        uint64_t covered = 0;
        uint32_t nPart = 0;
        while (covered < hDim_) {
            uint64_t aligned;
            uint64_t mask[2];
            uint64_t len = MaskedWindow(k, covered, aligned, mask);
            Mul(prodUb_[aligned], goLocal[aligned], vLocal[aligned], mask, 1, BinaryRepeatParams{});
            WholeReduceSum(nPart == 0 ? dstSlot : partialUb_[nPart - 1], prodUb_[aligned], mask, 1, 1, 1, 8);
            ++nPart;
            covered += len;
        }
        if (nPart > 1) {
            // 跨窗合并（hdim 58..63 非 8 倍数，罕见路径）：首窗部分和在 dstSlot，其余在
            // partialUb_[0..nPart-2] → PipeBarrier 后 V→S 读求和写回（同步纪律）
            PipeBarrier<PIPE_ALL>();
            float acc = dstSlot.GetValue(0);
            for (uint32_t j = 0; j + 1 < nPart; ++j) {
                acc += partialUb_.GetValue(j);
            }
            dstSlot.SetValue(0, acc);
        }
    }

    // OPT2：go/v 行 GM→UB 装载——8 倍数（pad==紧凑）与紧凑布局单块整行（MTE 事务 h→1）；
    // hdim>64 非 8 倍数保持逐头 pad 布局装载（旧路径）
    __aicore__ inline void LoadRow(LocalTensor<float> rowUb, GlobalTensor<float> &gm, int64_t base) {
        if (hDim_ == hdim8_ || isCompact_) {
            DataCopyPad(rowUb, gm[base], {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {});
        } else {
            for (uint64_t k = 0; k < hHead_; ++k) {
                DataCopyPad(rowUb[k * hdim8_], gm[base + static_cast<int64_t>(k * hDim_)],
                    {1, static_cast<uint32_t>(hDim_ * sizeof(float)), 0, 0, 0}, {});
            }
        }
    }

    // OPT2：grad_v 缩放行 GM 原子出向——8 倍数与紧凑布局单块整行（MTE 事务 h→1）；
    // hdim>64 非 8 倍数保持逐头有效字节出向（旧路径；pad 长度绝不进入原子出向，D4）
    __aicore__ inline void StoreGradVRow(int64_t idx1, LocalTensor<float> &gvLocal) {
        SetAtomicAdd<float>();
        if (hDim_ == hdim8_ || isCompact_) {
            DataCopyPad(gradVGm_[idx1 * static_cast<int64_t>(cTotal_)], gvLocal,
                {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0});
        } else {
            for (uint64_t k = 0; k < hHead_; ++k) {
                DataCopyPad(gradVGm_[idx1 * static_cast<int64_t>(cTotal_) + static_cast<int64_t>(k * hDim_)],
                    gvLocal[k * hdim8_], {1, static_cast<uint32_t>(hDim_ * sizeof(float)), 0, 0, 0});
            }
        }
        SetAtomicNone();
    }

    // grad_attn 单头 c 维归约（D3.3：c 归约任务内完整 → 每 (m,h) 唯一写者，直写合法）
    __aicore__ inline void ComputeGradAttnHead(
        LocalTensor<float> goLocal, LocalTensor<float> vLocal, uint64_t k, LocalTensor<float> dstSlot) {
        if (isCompact_) {
            // OPT2-A2：紧凑布局 masked 向量归约（含 hdim<8——原标量兜底升级为 V 通道）
            MaskedReduceHead(goLocal, vLocal, k, dstSlot);
            return;
        }
        uint64_t off = k * hdim8_; // FIX R1：pad 布局步长（原 k*hDim_ 非 8 倍数时 UB 起址非 32B 对齐）
        if (hDim_ <= cChunk_) { // hdim ∈ [8, 64]：单 repeat 归约
            uint64_t padTo = AlignUp(hDim_, VEC_COUNT_ALIGN);
            Mul(prodUb_, goLocal[off], vLocal[off], static_cast<uint32_t>(padTo));
            if (hDim_ == padTo) { // 8 倍数（含 64）：count 形态，无 pad 垃圾
                WholeReduceSum(dstSlot, prodUb_, static_cast<int32_t>(hDim_), 1, 1, 1, 8);
            } else { // 非 8 倍数：pad 到 8 计算 + mask 位图排除 pad 槽（归约分档）
                uint64_t mask[2] = {(1ULL << hDim_) - 1, 0};
                WholeReduceSum(dstSlot, prodUb_, mask, 1, 1, 1, 8);
            }
        } else { // hdim > 64（host 守卫 <= 4096）：64-chunk 部分和 + 二级归约（全 V，无标量读）
            uint64_t nChunk = 0;
            for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
                uint64_t cnt = hDim_ - c0;
                if (cnt > cChunk_) {
                    cnt = cChunk_;
                }
                uint64_t padTo = AlignUp(cnt, VEC_COUNT_ALIGN);
                Mul(prodUb_, goLocal[off + c0], vLocal[off + c0], static_cast<uint32_t>(padTo));
                if (cnt == cChunk_) {
                    WholeReduceSum(partialUb_[nChunk], prodUb_, static_cast<int32_t>(cnt), 1, 1, 1, 8);
                } else {
                    uint64_t mask[2] = {(1ULL << cnt) - 1, 0};
                    WholeReduceSum(partialUb_[nChunk], prodUb_, mask, 1, 1, 1, 8);
                }
                ++nChunk;
            }
            // 槽 [nChunk, PARTIAL_SLOTS) 已在轮首 Duplicate 置零（nChunk 全轮恒定）
            WholeReduceSum(dstSlot, partialUb_, static_cast<int32_t>(cChunk_), 1, 1, 1, 8);
        }
    }

    // grad_v 缩放行计算（与 fwd 同构：chunked Muls，UB 索引步长 hdim8_（FIX R1），pad 槽不出向）
    __aicore__ inline void ScaleGradVRowHead(LocalTensor<float> goLocal, LocalTensor<float> gvUb, uint64_t k, float a) {
        uint64_t off = k * hdim8_; // FIX R1：pad 布局步长（原 k*hDim_ 非 8 倍数时 UB 起址非 32B 对齐）
        uint64_t scaleCntBase = (hDim_ < VEC_COUNT_ALIGN) ? VEC_COUNT_ALIGN : cChunk_;
        for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
            uint64_t cnt = hDim_ - c0;
            if (cnt > scaleCntBase) {
                cnt = scaleCntBase;
            }
            if (cnt < VEC_COUNT_ALIGN) {
                cnt = VEC_COUNT_ALIGN;
            }
            Muls(gvUb[off + c0], goLocal[off + c0], a, static_cast<uint32_t>(cnt));
        }
    }

    // grad_v 缩放行 run 内边（与首边同构：chunked Muls→tmp + Add 累加，UB 索引步长 hdim8_（FIX R1），pad 槽不出向）
    __aicore__ inline void ScaleGradVRowHeadAcc(
        LocalTensor<float> goLocal, LocalTensor<float> gvAcc, uint64_t k, float a) {
        uint64_t off = k * hdim8_; // FIX R1：pad 布局步长
        uint64_t scaleCntBase = (hDim_ < VEC_COUNT_ALIGN) ? VEC_COUNT_ALIGN : cChunk_;
        for (uint64_t c0 = 0; c0 < hDim_; c0 += cChunk_) {
            uint64_t cnt = hDim_ - c0;
            if (cnt > scaleCntBase) {
                cnt = scaleCntBase;
            }
            if (cnt < VEC_COUNT_ALIGN) {
                cnt = VEC_COUNT_ALIGN;
            }
            Muls(tmpUb_[off + c0], goLocal[off + c0], a, static_cast<uint32_t>(cnt));
            Add(gvAcc[off + c0], gvAcc[off + c0], tmpUb_[off + c0], static_cast<uint32_t>(cnt));
        }
    }

    // OPT1：grad_v run 结束单次原子出向（EnQue→DeQue 内建 V→MTE3 同步；SetAtomicAdd/None 收敛单次，D3.4）
    __aicore__ inline void FlushGradV(int64_t idx1, LocalTensor<float> &gvHold) {
        rowOutQue_.EnQue(gvHold);
        LocalTensor<float> gvLocal = rowOutQue_.DeQue<float>();
        StoreGradVRow(idx1, gvLocal);
        rowOutQue_.FreeTensor(gvLocal);
    }

    // 逐边直写路径（OPT1-R2：单边 run 走原实现同构路径，保持双缓冲出向流水零回退；OPT2-A2 紧凑 masked）
    __aicore__ inline void WriteSingleGradV(int64_t idx1, LocalTensor<float> &goLocal, uint64_t i) {
        LocalTensor<float> gvUb = rowOutQue_.AllocTensor<float>();
        for (uint64_t k = 0; k < hHead_; ++k) {
            float a = attnUb_.GetValue(i * hHead_ + k);
            if (isCompact_) {
                MaskedScaleHead(gvUb, goLocal, k, a);
            } else {
                ScaleGradVRowHead(goLocal, gvUb, k, a);
            }
        }
        rowOutQue_.EnQue(gvUb);
        LocalTensor<float> gvLocal = rowOutQue_.DeQue<float>();
        StoreGradVRow(idx1, gvLocal);
        rowOutQue_.FreeTensor(gvLocal);
    }

    // 逐边处理（OPT1：run-length 局部合并，读侧 idx0/idx1 go/v 行复用 + 写侧 idx1 grad_v acc 合并）
    __aicore__ inline void ProcessEdges(uint64_t mCnt) {
        bool carriedGv = false; // 写侧 run 状态：grad_v acc 槽持有中（作用域 = 本 mChunk 轮）
        int64_t curIdx1W = 0;
        bool haveGo = false; // 读侧 run 状态
        int64_t curIdx0R = 0;
        bool haveV = false;
        int64_t curIdx1R = 0;
        LocalTensor<float> goHold;
        LocalTensor<float> vHold;
        LocalTensor<float> gvHold;
        int64_t curIdx0Next = (mCnt > 0) ? static_cast<int64_t>(idx0Ub_.GetValue(0)) : 0; // R5 滚动缓存
        int64_t curIdx1Next = (mCnt > 0) ? static_cast<int64_t>(idx1Ub_.GetValue(0)) : 0;
        for (uint64_t i = 0; i < mCnt; ++i) {
            // OPT1-R5：idx 滚动缓存——主读复用上轮 lookahead 值（每边 S 读恒 2 次，与基线持平）
            int64_t idx0 = static_cast<int64_t>(curIdx0Next);
            int64_t idx1 = static_cast<int64_t>(curIdx1Next);
            bool hasNext = (i + 1 < mCnt);
            int64_t nextIdx0 = hasNext ? static_cast<int64_t>(idx0Ub_.GetValue(i + 1)) : 0;
            int64_t nextIdx1 = hasNext ? static_cast<int64_t>(idx1Ub_.GetValue(i + 1)) : 0;

            // 读侧 go 行（index0 决定）：相邻重复 → 复用已装载槽，重复 gather 收敛单次 MTE2
            if (!haveGo || idx0 != curIdx0R) {
                if (haveGo) {
                    goInQue_.FreeTensor(goHold);
                }
                curIdx0R = idx0;
                int64_t base0 = idx0 * static_cast<int64_t>(cTotal_);
                // OPT2：单块整行装载（8 倍数与紧凑布局；FIX R1：DataCopyPad UB dst 起址须 32B 对齐，
                // 逐头装载槽宽 hDim_ 有效字节在 8 倍数 hdim 时与整行装载字节级等价）
                LocalTensor<float> goUb = goInQue_.AllocTensor<float>();
                LoadRow(goUb, gradOutGm_, base0);
                goInQue_.EnQue(goUb);
                goHold = goInQue_.DeQue<float>();
                haveGo = true;
            }
            // 读侧 v 行（index1 决定）：同上
            if (!haveV || idx1 != curIdx1R) {
                if (haveV) {
                    vInQue_.FreeTensor(vHold);
                }
                curIdx1R = idx1;
                int64_t base1 = idx1 * static_cast<int64_t>(cTotal_);
                // OPT2：v 行单块整行装载（同 go 行）
                LocalTensor<float> vUb = vInQue_.AllocTensor<float>();
                LoadRow(vUb, vGm_, base1);
                vInQue_.EnQue(vUb);
                vHold = vInQue_.DeQue<float>();
                haveV = true;
            }

            // grad_attn 归约（每边必算，直写攒批语义不动，D3.3：每 (m,h) 唯一写者）。
            // OPT2-A2：ComputeGradAttnHead 内部分支路由（紧凑 masked / 8 倍数 count / hdim>64 部分和）
            for (uint64_t k = 0; k < hHead_; ++k) {
                ComputeGradAttnHead(goHold, vHold, k, gAttnUb_[i * hHead_ + k]);
            }

            // grad_v 写侧：idx1 相邻重复 → acc 合并（run 首边 Muls / run 内边 Muls+Add tmp 中转）；
            // OPT1-R2：单边（普通流）走原逐边直写路径（WriteSingleGradV，与基线实现同构）；
            // OPT1-R4：单边路径边尾按 lookahead 决定 go/v 槽归还——下一边需同一行则持有复用
            // （冲突流读复用 go 行载体），否则归还（恢复基线出向-预取读重叠窗口）
            bool runNextGv = hasNext && (nextIdx1 == idx1);
            if (!carriedGv && !runNextGv) {
                WriteSingleGradV(idx1, goHold, i);
                bool nextSameGo = hasNext && (nextIdx0 == curIdx0R);
                bool nextSameV = hasNext && (nextIdx1 == curIdx1R);
                if (!nextSameGo) {
                    goInQue_.FreeTensor(goHold);
                    haveGo = false;
                }
                if (!nextSameV) {
                    vInQue_.FreeTensor(vHold);
                    haveV = false;
                }
                curIdx0Next = nextIdx0; // R5 滚动
                curIdx1Next = nextIdx1;
                continue;
            }
            if (!carriedGv || idx1 != curIdx1W) {
                if (carriedGv) {
                    FlushGradV(curIdx1W, gvHold);
                }
                curIdx1W = idx1;
                gvHold = rowOutQue_.AllocTensor<float>();
                carriedGv = true;
                for (uint64_t k = 0; k < hHead_; ++k) {
                    float a = attnUb_.GetValue(i * hHead_ + k);
                    if (isCompact_) {
                        MaskedScaleHead(gvHold, goHold, k, a); // OPT2-A2：紧凑 masked 缩放（run 首边）
                    } else {
                        ScaleGradVRowHead(goHold, gvHold, k, a); // grad_v 缩放行（run 首边）
                    }
                }
            } else {
                for (uint64_t k = 0; k < hHead_; ++k) {
                    float a = attnUb_.GetValue(i * hHead_ + k);
                    if (isCompact_) {
                        MaskedScaleHead(tmpUb_, goHold, k, a); // OPT2-A2：紧凑 masked（run 内边 tmp 中转）
                        MaskedAddHead(gvHold, tmpUb_, k);
                    } else {
                        ScaleGradVRowHeadAcc(goHold, gvHold, k, a); // run 内边 acc 累加
                    }
                }
            }
            curIdx0Next = nextIdx0; // R5 滚动（合并路径边尾）
            curIdx1Next = nextIdx1;
        }
        // 段末兜底 flush / 归还（含 mCnt=0 与单边段）
        if (carriedGv) {
            FlushGradV(curIdx1W, gvHold);
        }
        if (haveGo) {
            goInQue_.FreeTensor(goHold);
        }
        if (haveV) {
            vInQue_.FreeTensor(vHold);
        }
    }

  public: // 笔误级修复：Process 定义误置 private 区，入口 extern "C" 需 public（原 :42 声明位于 public 区证实意图）
    __aicore__ inline void Process() {
        // M 边界守卫（尾段 mCnt）位于路径无关外层——多路径（向量主路径/标量兜底）守卫逐路径一致
        for (uint64_t mBase = taskStartIdx_; mBase < taskEndIdx_; mBase += mChunk_) {
            uint64_t mCnt = taskEndIdx_ - mBase;
            if (mCnt > mChunk_) {
                mCnt = mChunk_;
            }
            DataCopyPad(idx0Ub_, index0Gm_[mBase], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
            DataCopyPad(idx1Ub_, index1Gm_[mBase], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
            DataCopyPad(
                attnUb_, attnGm_[mBase * hHead_], {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0}, {});
            if (hDim_ > cChunk_) {
                Duplicate(partialUb_, 0.0f, PARTIAL_SLOTS); // 二级归约 scratch 尾槽零填充（每轮一次）
            }
            PipeBarrier<PIPE_ALL>();
            ProcessEdges(mCnt);
            PipeBarrier<PIPE_ALL>(); // gAttn V(WholeReduceSum)/S(SetValue) 写 → MTE3 直写出向同步
            // grad_attn 段末一次直写出向（非原子，D3.3：m 段不重叠 → 每槽唯一写者）
            DataCopyPad(gradAttnGm_[mBase * hHead_], gAttnUb_,
                {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0});
        }
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, attnGm_, vGm_, gradAttnGm_, gradVGm_;
    GlobalTensor<int32_t> index0Gm_, index1Gm_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> goInQue_;    // grad_out 行 gather 读双缓冲（OPT1：run 持有槽）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> vInQue_;     // v 行 gather 读双缓冲（OPT1：run 持有槽）
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> rowOutQue_; // grad_v 缩放行原子出向双缓冲（OPT1：run acc 持有槽）
    TBuf<TPosition::VECCALC> idx0Buf_, idx1Buf_, attnBuf_, gAttnBuf_, prodBuf_, partialBuf_, tmpBuf_; // OPT1：tmpBuf_
    LocalTensor<int32_t> idx0Ub_, idx1Ub_;
    LocalTensor<float> attnUb_, gAttnUb_, prodUb_, partialUb_, tmpUb_;
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, hDim_, cTotal_, mChunk_, cChunk_;
    uint64_t avgTaskNum_, usedCoreNum_, rowBytes_, idxBytes_, attnBytes_, gAttnBytes_, hdim8_;
    bool isCompact_; // OPT2-A2：非 8 倍数 hdim（≤64）紧凑行布局
    uint64_t cPad8_; // OPT2-A2：AlignUp8(C)（紧凑槽基本界）
};

extern "C" __global__ __aicore__ void attention_step2_grad(GM_ADDR gradOut, GM_ADDR attn, GM_ADDR v, GM_ADDR index0,
    GM_ADDR index1, GM_ADDR gradAttn, GM_ADDR gradV, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    (void)workspace; // 本算子无用户 workspace（入口签名保留）
    AttentionStep2GradKernel kernel(&pipe, gradOut, attn, v, index0, index1, gradAttn, gradV, tilingData);
    kernel.Process();
}
