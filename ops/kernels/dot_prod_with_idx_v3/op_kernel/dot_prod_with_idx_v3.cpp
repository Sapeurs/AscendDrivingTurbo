/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * dot_prod_with_idx_v3 fwd kernel（Vector 类：gather + 点积 + 四梯度散射累加；本文件仅 fwd，
 * bwd 入口在 dot_prod_with_idx_v3_grad.cpp——修复轮拆分约定：
 * op_kernel 文件名 = 接入契约，fwd/grad 双 op 必须分文件，op_host/桥接零改动）
 * 语义（零漂移基准 = 参考实现同构）：
 *   fwd: output[m, hh] = Σ_i q[q_idx,hh,i]·tq_scalar_i + k[index_k[m],hh,i]·tk_scalar_i
 *        tq_scalar_i = table_q[r1,hh,i,0]+table_q[r2,hh,i,1]+table_q[r3,hh,i,2]（tk 同构）
 *   bwd: grad_q[q_idx,hh,i]     += tq_scalar_i·g（UB 累加段末直写，非原子，D1）
 *        grad_k[k_idx,hh,i]     += tk_scalar_i·g（SetAtomicAdd+对齐 DataCopy d 块，bev 先例同款）
 *        grad_table_[qk][r_j,hh,i,j] += q/k[q_idx/k_idx,hh,i]·g（整行零填充原子 3d 块，D3 主路径 P0）
 * 任务空间 task = q 全 h 头（D2 裁决 A），avg/tail 连续分核；段起止 kernel 内 DataCopyPad 载入（D2 落点说明）。
 *
 * 实现路线：
 *   ① fwd 点积走 v1 实证稠密路径：tqMix[3i+j'] = Σ_j rowPat_j·tRowQ_j[3i+j']（rowPat_j = 通道 j
 *      指示向量，v1 e_j 先例），prod = [qRep⊙tqMix ‖ kRep⊙tkMix]（6d），Sum({1,6d,6d}) 单次归约——加数集合
 *      与 CUDA 逐项恒等（掩码外 0·x=+0 恒等），零 GatherMask、零标量提取；
 *   ② bwd tqh/tkh 走 v1 key2 实证 S 标量提取（d=32 时 3d=96>64 触发 v1 实证 GatherMask 多 rep
 *      dst 非 32B 对齐 507035 禁区，故全 kernel 零 GatherMask）；
 *   ③ 表梯度整行零填充原子块：rowsT = (qRep·g)⊙rowPat_j 置于 outQue 单 DeQue 多切片批量原子（merged
 *      组态三 j 同 GM 行 → 满行单次原子写，v1 merged 先例）。
 * 同步纪律：流式 idxQue/goQue/rowQue/outQue 全 TQue<,2> 双缓冲；TBuf（qRow/offs/
 * patterns/accQ/tqh/tkh）跨管线交接用 PipeBarrier<PIPE_ALL>（dynamic_scatter_sum.h/scatter_mean_normal.h
 * 生产先例）；零 FetchEventID、零硬编码事件 ID、零手工 SetFlag/WaitFlag（实质禁令）。
 * 硬约束：零 GlobalTensor 标量访问 / 宏与签名照搬 v1/bev / count≥8 且 8 对齐：
 * 全部 V/MTE 块长 ∈ {d, 3d, 6d, C, h·1}，d∈{16,32} 编译期定长 / 单一执行路径，无独立尾块分支：
 * 尾块 b<8 仅收缩 m 循环次数，per-m 计算与 b 无关 / fwd 直写紧容差、bwd 原子宽容差。
 * R3 修复轮（507035/ADDR_MISALIGN 闭环）：
 *   DataCopyPad 的 UB 端起始地址必须 32B 对齐（blockLen 可非对齐，起始地址不可）——原 idxQue 布局将
 *   index_k 切片置于 idxBlk[3*b]（b=1 时偏移 12B），UB 起址非 32B 对齐 → MTE2 指令级 ADDR_MISALIGN
 *   （subErrType:4）。修复：index_k 固定槽位 kSlot_=RoundUp(3·chunkB,8)
 *   （chunkB=16 → 48 floats=192B），缓冲区按 v1 纪律 +8 padding；outQue_ 由 h·4B 改为 RoundUp(h,8)·4B
 *   （32B 倍数，v1 outBuf_ (h+8) 同型纪律），消除双缓冲 slot 错位类缺陷。
 */
#include "kernel_operator.h"
using namespace AscendC;

// ============================ forward ============================
template <uint32_t D>
class DotProdWithIdxV3FwdKernel {
  public:
    __aicore__ inline DotProdWithIdxV3FwdKernel() = delete;
    __aicore__ inline ~DotProdWithIdxV3FwdKernel() = default;

    __aicore__ inline DotProdWithIdxV3FwdKernel(TPipe *pipe, GM_ADDR q, GM_ADDR indexQOffsets, GM_ADDR k,
        GM_ADDR indexK, GM_ADDR tableQ, GM_ADDR tableK, GM_ADDR relIdx, GM_ADDR output,
        const DotProdWithIdxV3TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        InitTask(tiling);
        InitDims(tiling);
        InitGM(q, indexQOffsets, k, indexK, tableQ, tableK, relIdx, output);
        InitBuffer(tiling);
        BuildRowPat();
    }

    __aicore__ inline void Process() {
        // 边界守卫：task < totalUnitNum_ 双保险（单一执行路径，全路径一致）
        for (uint32_t u = taskStartIdx_; u < taskEndIdx_ && u < totalUnitNum_; ++u) {
            ProcessUnit(u);
        }
    }

  private:
    __aicore__ inline void InitTask(const DotProdWithIdxV3TilingData &tiling) {
        int32_t avgUnitNum = tiling.avgUnitNum;
        int32_t tailUnitNum = tiling.tailUnitNum;
        totalUnitNum_ = tiling.totalUnitNum;
        if (blkIdx_ < tailUnitNum) {
            taskStartIdx_ = blkIdx_ * (avgUnitNum + 1);
            taskEndIdx_ = taskStartIdx_ + avgUnitNum + 1;
        } else {
            taskStartIdx_ = blkIdx_ * avgUnitNum + tailUnitNum;
            taskEndIdx_ = taskStartIdx_ + avgUnitNum;
        }
        // 边界守卫①：区间解码 + 上界钳制（v1 同款；Process 循环仍有 task < totalUnitNum_ 双守卫）
        if (taskEndIdx_ > totalUnitNum_) {
            taskEndIdx_ = totalUnitNum_;
        }
        if (taskStartIdx_ > taskEndIdx_) {
            taskStartIdx_ = taskEndIdx_;
        }
    }

    __aicore__ inline void InitDims(const DotProdWithIdxV3TilingData &tiling) {
        h_ = static_cast<uint32_t>(tiling.h);
        c_ = h_ * D;            // C = h·hdim，行宽（编译期 d + 运行期 h）
        c3_ = 3 * c_;           // 单 table 行全头切片
        d3_ = 3 * D;            // 单头切片宽（编译期定长）
        d6_ = 6 * D;            // fwd prod 行宽（q 段 ‖ k 段）
        chunkB_ = static_cast<uint32_t>(tiling.chunkB);
        // index_k 固定槽位（R3：UB 端 DataCopyPad 起址 32B 对齐——3·chunkB 不必 8 倍数，圆整到 8）
        kSlot_ = (3 * chunkB_ + 7) / 8 * 8;
    }

    __aicore__ inline void InitGM(GM_ADDR q, GM_ADDR indexQOffsets, GM_ADDR k, GM_ADDR indexK, GM_ADDR tableQ,
        GM_ADDR tableK, GM_ADDR relIdx, GM_ADDR output) {
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        offsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indexQOffsets));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        indexKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indexK));
        tableQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tableQ));
        tableKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tableK));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(relIdx));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    }

    __aicore__ inline void InitBuffer(const DotProdWithIdxV3TilingData &tiling) {
        // 常驻 TBuf（TBuf 持有者与 LocalTensor 异名取用——v1 唯一正确取用式）
        pipe_->InitBuffer(qRowBuf_, c_ * sizeof(float));
        pipe_->InitBuffer(offsBuf_, 8 * sizeof(int32_t));
        pipe_->InitBuffer(pat0Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(pat1Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(pat2Buf_, d3_ * sizeof(float));
        pipe_->InitBuffer(qRepBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(kRepBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(mixQBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(mixKBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, d3_ * sizeof(float));
        pipe_->InitBuffer(prodBuf_, d6_ * sizeof(float));
        // 流式 TQue<,2> 双缓冲（全部跨管线同步由队列事件承担）
        // R3：idxQue index_k 槽位对齐化 + v1 纪律 +8 padding；outQue_ 每槽 RoundUp(h,8) floats = 32B 倍数
        pipe_->InitBuffer(idxQue_, 2, (kSlot_ + chunkB_ + 8) * sizeof(int32_t)); // rel_idx 3b + index_k 对齐槽 + pad
        pipe_->InitBuffer(rowQue_, 2, (6 * c3_ + c_) * sizeof(float));        // 6 table 行 3C×6 + k 行 C
        pipe_->InitBuffer(outQue_, 2, ((h_ + 7) / 8 * 8) * sizeof(float));    // output 行 h 圆整 32B（v1 +8 同型）
        qRow_ = qRowBuf_.Get<float>();
        offs_ = offsBuf_.Get<int32_t>();
        pat0_ = pat0Buf_.Get<float>();
        pat1_ = pat1Buf_.Get<float>();
        pat2_ = pat2Buf_.Get<float>();
        qRep_ = qRepBuf_.Get<float>();
        kRep_ = kRepBuf_.Get<float>();
        mixQ_ = mixQBuf_.Get<float>();
        mixK_ = mixKBuf_.Get<float>();
        tmp_ = tmpBuf_.Get<float>();
        prod_ = prodBuf_.Get<float>();
    }

    // 核级一次构造：通道指示向量 rowPat_j（v1 BuildEj 先例；S SetValue 构造 → PipeBarrier 放行 V 消费）
    __aicore__ inline void BuildRowPat() {
        Duplicate(pat0_, 0.0f, d3_);
        Duplicate(pat1_, 0.0f, d3_);
        Duplicate(pat2_, 0.0f, d3_);
        for (int32_t i = 0; i < static_cast<int32_t>(D); ++i) {
            pat0_.SetValue(3 * i + 0, 1.0f);
            pat1_.SetValue(3 * i + 1, 1.0f);
            pat2_.SetValue(3 * i + 2, 1.0f);
        }
        PipeBarrier<PIPE_ALL>(); // S/V 构造收尾（一次性 init barrier，非手工事件流水）
    }

    // 段定位（D2 落点说明）：per-unit DataCopyPad 载 offsets[u..u+2) 2 个 i32 → UB 读出 start/end
    __aicore__ inline bool LoadSegment(uint32_t u, int32_t &start, int32_t &end) {
        DataCopyPad(offs_, offsetsGm_[u], {1, 2 * sizeof(int32_t), 0, 0, 0}, {true, 0, 0, 0});
        PipeBarrier<PIPE_ALL>(); // MTE2 载入 → S GetValue（TBuf 无队列事件）
        start = offs_.GetValue(0);
        end = offs_.GetValue(1);
        return start < end; // 空 m 段守卫（边界矩阵 #1：fwd 无输出行，bwd grad_q 行保持桥接 zeros）
    }

    // 行块装载（per-m）：6 table 全头切片（3C，32B 对齐 DataCopy）+ k 行（C）→ EnQue
    __aicore__ inline void PrefetchRow(int32_t m, uint32_t kIdx, uint32_t r1, uint32_t r2, uint32_t r3) {
        LocalTensor<float> rowBlk = rowQue_.AllocTensor<float>();
        DataCopy(rowBlk[0], tableQGm_[static_cast<uint64_t>(r1) * c3_], c3_);
        DataCopy(rowBlk[c3_], tableQGm_[static_cast<uint64_t>(r2) * c3_], c3_);
        DataCopy(rowBlk[2 * c3_], tableQGm_[static_cast<uint64_t>(r3) * c3_], c3_);
        DataCopy(rowBlk[3 * c3_], tableKGm_[static_cast<uint64_t>(r1) * c3_], c3_);
        DataCopy(rowBlk[4 * c3_], tableKGm_[static_cast<uint64_t>(r2) * c3_], c3_);
        DataCopy(rowBlk[5 * c3_], tableKGm_[static_cast<uint64_t>(r3) * c3_], c3_);
        DataCopy(rowBlk[6 * c3_], kGm_[static_cast<uint64_t>(kIdx) * c_], c_);
        rowQue_.EnQue(rowBlk);
    }

    // 单任务：段定位守卫 → q 行装载 → chunk 循环（idx 块 DeQue → S 读索引 → 行块前瞻双缓冲 → 逐 (m,hh) 稠密点积）
    __aicore__ inline void ProcessUnit(uint32_t u) {
        int32_t start = 0;
        int32_t end = 0;
        if (!LoadSegment(u, start, end)) {
            return; // 空段：output 行保持桥接 zeros（D1 直写契约，无行可写）
        }
        DataCopy(qRow_, qGm_[static_cast<uint64_t>(u) * c_], c_);
        PipeBarrier<PIPE_ALL>(); // MTE2 → V（qRow 经 BroadCast 于 V 消费）
        for (int32_t m0 = start; m0 < end; m0 += static_cast<int32_t>(chunkB_)) {
            int32_t b = (end - m0 < static_cast<int32_t>(chunkB_)) ? (end - m0) : static_cast<int32_t>(chunkB_);
            // idx 块：rel_idx(3b) + index_k(b) 打包载入（DataCopyPad，基址仅 4B 对齐）
            LocalTensor<int32_t> idxBlk = idxQue_.AllocTensor<int32_t>();
            DataCopyPad(idxBlk[0], relIdxGm_[3 * static_cast<int64_t>(m0)],
                {1, static_cast<uint32_t>(3 * b * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
            DataCopyPad(idxBlk[kSlot_], indexKGm_[m0], // R3：固定对齐槽位（原 idxBlk[3*b] 12B 错位 = trap 根因）
                {1, static_cast<uint32_t>(b * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
            idxQue_.EnQue(idxBlk);
            idxBlk = idxQue_.DeQue<int32_t>(); // MTE2 → S（GetValue 前必经）
            // S 读索引（b ≤ chunkB=16，栈数组定容）
            uint32_t kIdx[16];
            uint32_t r1[16];
            uint32_t r2[16];
            uint32_t r3[16];
            for (int32_t t = 0; t < b; ++t) {
                kIdx[t] = idxBlk.GetValue(kSlot_ + t); // R3：index_k 固定槽位
                r1[t] = idxBlk.GetValue(3 * t + 0);
                r2[t] = idxBlk.GetValue(3 * t + 1);
                r3[t] = idxBlk.GetValue(3 * t + 2);
            }
            // 行块前瞻双缓冲（「装 m+1 ‖ 算 m」；TQue 前瞻 alloc+EnQue，无手工事件）
            PrefetchRow(m0, kIdx[0], r1[0], r2[0], r3[0]);
            for (int32_t t = 0; t < b; ++t) {
                LocalTensor<float> rowBlk = rowQue_.DeQue<float>(); // MTE2(t) → V
                PipeBarrier<PIPE_ALL>(); // V/MTE3(t-1) 收尾 → rowQue/outQue 缓冲复用安全
                LocalTensor<float> outRow = outQue_.AllocTensor<float>();
                if (t + 1 < b) {
                    PrefetchRow(m0 + t + 1, kIdx[t + 1], r1[t + 1], r2[t + 1], r3[t + 1]); // MTE2(t+1) ‖ V(t)
                }
                ComputeM(t, m0 + t, rowBlk, outRow, r1[t], r2[t], r3[t]);
                outQue_.EnQue(outRow);
                outRow = outQue_.DeQue<float>(); // V → MTE3
                // fwd output 每 m 恰一 pad 写、地址独占（D1 直写非原子，fwd 逐位确定）
                DataCopyPad(outputGm_[static_cast<int64_t>(m0 + t) * h_], outRow,
                    {1, static_cast<uint16_t>(h_ * sizeof(float)), 0, 0});
                outQue_.FreeTensor(outRow);
                rowQue_.FreeTensor(rowBlk);
            }
            idxQue_.FreeTensor(idxBlk);
        }
    }

    // 单 m 全 h 头稠密点积（v1 实证加数集合恒等：Σ_{i,j} q[i]·table_q[r_j,hh,i,j] + k 侧同构）
    __aicore__ inline void ComputeM(int32_t t, int32_t m, LocalTensor<float> rowBlk,
        LocalTensor<float> &outRow, uint32_t r1, uint32_t r2, uint32_t r3) {
        (void)t;
        (void)m;
        bool merged = (r1 == r2) && (r2 == r3); // L=1 / rel_idx 三元组同值 → 满行免掩码（v1 merged 先例）
        // BC 形参为 uint32_t[2] 命名数组（v1：⛔ braced-init 不匹配 ccec 重载）
        uint32_t bcDstS[2] = {D, 3};
        uint32_t bcSrcS[2] = {D, 1};
        for (uint32_t hh = 0; hh < h_; ++hh) {
            int32_t hhOff = static_cast<int32_t>(hh * D);
            int32_t hh3Off = static_cast<int32_t>(hh * d3_);
            LocalTensor<float> tQ0 = rowBlk[hh3Off];
            LocalTensor<float> tQ1 = rowBlk[c3_ + hh3Off];
            LocalTensor<float> tQ2 = rowBlk[2 * c3_ + hh3Off];
            LocalTensor<float> tK0 = rowBlk[3 * c3_ + hh3Off];
            LocalTensor<float> tK1 = rowBlk[4 * c3_ + hh3Off];
            LocalTensor<float> tK2 = rowBlk[5 * c3_ + hh3Off];
            LocalTensor<float> kRow = rowBlk[6 * c3_ + hhOff];
            LocalTensor<float> qRow = qRow_[hhOff];
            if (!merged) {
                // tqMix[3i+j'] = tRowQ_{j'}[3i+j']（通道指示掩码，掩码外 0·x=+0 恒等）；tkMix 同构
                Mul(mixQ_, pat0_, tQ0, d3_);
                Mul(tmp_, pat1_, tQ1, d3_);
                Add(mixQ_, mixQ_, tmp_, d3_);
                Mul(tmp_, pat2_, tQ2, d3_);
                Add(mixQ_, mixQ_, tmp_, d3_);
                Mul(mixK_, pat0_, tK0, d3_);
                Mul(tmp_, pat1_, tK1, d3_);
                Add(mixK_, mixK_, tmp_, d3_);
                Mul(tmp_, pat2_, tK2, d3_);
                Add(mixK_, mixK_, tmp_, d3_);
            }
            BroadCast<float, 2, 1>(qRep_, qRow, bcDstS, bcSrcS); // qRep[3i+j']=q[i]，放置型零扩展
            BroadCast<float, 2, 1>(kRep_, kRow, bcDstS, bcSrcS);
            Mul(prod_[0], qRep_, merged ? tQ0 : mixQ_, d3_);      // prod[0:3d] = q 段
            Mul(prod_[d3_], kRep_, merged ? tK0 : mixK_, d3_);    // prod[3d:6d] = k 段
            // 单次归约（v1 Sum API 同款，SumParams{outter=1, inner=6d, n=6d}）：outRow[hh] = Σ prod
            Sum(outRow[hh], prod_, {1, d6_, d6_});
        }
    }

    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> qGm_, kGm_, tableQGm_, tableKGm_, outputGm_;
    GlobalTensor<int32_t> offsetsGm_, indexKGm_, relIdxGm_;

    TBuf<TPosition::VECCALC> qRowBuf_, offsBuf_, pat0Buf_, pat1Buf_, pat2Buf_;
    TBuf<TPosition::VECCALC> qRepBuf_, kRepBuf_, mixQBuf_, mixKBuf_, tmpBuf_, prodBuf_;
    LocalTensor<float> qRow_, pat0_, pat1_, pat2_, qRep_, kRep_, mixQ_, mixK_, tmp_, prod_;
    LocalTensor<int32_t> offs_;
    TQue<TPosition::VECIN, 2> idxQue_, rowQue_;
    TQue<TPosition::VECOUT, 2> outQue_;

    uint32_t taskStartIdx_ = 0, taskEndIdx_ = 0, totalUnitNum_ = 0;
    uint32_t h_ = 0, c_ = 0, c3_ = 0, d3_ = 0, d6_ = 0, chunkB_ = 16, kSlot_ = 48;
};

// fwd 入口（fwd/grad 分文件 = 修复轮拆分约定）
// TilingKey 分发（D4 模板特化 <16>/<32>）：key0=D16 / key1=D32；⛔ 无尾裸 else（grouping.cpp:262 机制注记）
extern "C" __global__ __aicore__ void dot_prod_with_idx_v3(GM_ADDR q, GM_ADDR index_q_offsets, GM_ADDR k,
    GM_ADDR index_k, GM_ADDR table_q, GM_ADDR table_k, GM_ADDR rel_idx, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling) {
    if (g_coreType == AIC) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        DotProdWithIdxV3FwdKernel<16> kernel(&pipe, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx,
            output, tilingData);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        DotProdWithIdxV3FwdKernel<32> kernel(&pipe, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx,
            output, tilingData);
        kernel.Process();
    }
}
