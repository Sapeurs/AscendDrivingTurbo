/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_with_rel_pos_value_v2 fwd AscendC kernel（AIV）。
 * 语义真值（参考实现同构，fwd）：
 *   output[q,h,i] = Σ_{m∈seg(q)} attn[m,h]·(T[r1,h,i,0]+T[r2,h,i,1]+T[r3,h,i,2]+v[index1[m],h,i])
 *   段定位：seg(q) = [index0_offsets[q], index0_offsets[q+1])（CSR）。
 * 结构（硬约束）：TQue<VECIN,2> 双缓冲承载表块/v 行（跨 m 重叠 MTE2 与 V）；
 *   索引/attn/rel_idx 规则流 TBuf 块载 + PipeBarrier<PIPE_ALL>（scatter_mean_normal.h:136 先例）。
 *   fwd 零 GM 原子（D3-1 裁决）：CUDA SMEM 原子随机序 → AIV 段内 m 升序 UB 累加 + 段末单写者直写
 *   （确定性化等价改写；容差档不变）。
 * 宏/签名照搬同仓先例：GET_TILING_DATA / TPipe pipe 局部变量 /
 *   kernel 入口含 GM_ADDR workspace / KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
 *   （v1 attention_step2.cpp:375 先例）。单路径 kernel 无 TILING_KEY_IS 分支（D1：host SetTilingKey(0)；
 *   规避尾裸 else 不生成条目陷阱——v1 attention_step2 入口同形态生产实证）。
 * ⛔ 全 kernel 零 GlobalTensor 标量访问——GM 访问仅 DataCopyPad（入 4 参/出 3 参），
 *   随机索引读经 UB LocalTensor.GetValue（idx1/rel/attn 列/表块标量提取）。
 * 三类跨管线同步纪律（缺一即间歇性垃圾）+ 实现侧补齐第 (d) 类：
 *   (a) TBuf 规则流块载后、读前 PipeBarrier<PIPE_ALL>；
 *   (b) S 写（tsum 标量提取）→ V 读：PipeBarrier<PIPE_ALL>；
 *   (b') V 写（上一 m tmpUb_ Add/Muls）→ S 写（tmpUb_ tsum 提取）：PipeBarrier<PIPE_ALL>（跨 m 复用守卫）；
 *   (c) V 写累加区 → MTE3 出向：PipeBarrier<PIPE_ALL>（v1 grad L456 先例）；
 *   (d) MTE3 出向（resultUb_ 读）→ 下一 q V 清（resultUb_ 复用）：PipeBarrier<PIPE_ALL>（跨 q 迭代 WAR 守卫，每 q 一道）。
 * 全部 V 指令 count ∈ {hdim, C} ≥ 8（host 已拦 hdim∈{16,32}，天然满足）。
 * ⛔ 类内仅定义、无同签名重复声明（v1 同型缺陷预防）。
 * OPT-R3（v 行复用）为预留优化点，本版不启用。
 * ── opt1-C2'（性能迭代 1：常驻反交错表，基线 profiling fwd aiv_scalar_ratio 0.72-0.93 +
 *   mte2 0.18-0.61 双主靶）──
 *   host 侧按 (L≥1 && L*3C*4B+3C*4B 适配 UB && M > 2L) 决策 tblResident 并写入 TilingData；
 *   resident=1 时每核 ctor 一次性把整表 L 行反交错进本核 UB（tDeint[r][j][k] = table[r,hh,i,j]，
 *   k=hh*hdim+i；每行 1 次 DataCopyPad(3C) + 6C S-op 提取，代价 L×(1 MTE2 + 6C S) 摊销），
 *   per-m tsum 改为 2 条稠密 V Add：tsum = tDeint[r1]槽j0 + tDeint[r2]槽j1 → + tDeint[r3]槽j2——
 *   ⛔ 求和序 = (t0+t1)+t2 与基线标量提取逐位一致（值位等价 → 下游 Add/Muls/Add 树不变 →
 *   fwd 结果与基线 bitwise 一致，紧容差 1e-5 天然满足；分裂累加器方案的 fp32 重排
 *   噪声（case07 8.5e-4 / case08 2.2e-3）由此根除）；同时 per-m 三次表块 MTE2 载入整段消除
 *  （表流量 3×3C×4B/m → 0，B7 类 MTE2-bound 主收益），(b)/(b') 屏障随 S 提取消除。
 *   resident=0（大 L 超 UB 预算或小 M）走基线流式路径（逐 m 三路表载 + 标量提取），两路径
 *   值域 bitwise 一致（模式为纯性能开关）；分支为 tiling 均匀条件（非 TILING_KEY 派发，
 *   无尾裸 else 形态；两路径边界守卫逐字一致复制）。
 * ── opt2（性能迭代 2，profiling/opt1 数据驱动；两手段全部值位等价设计）──
 * D2 chunk 级 attn 展开矩阵 aexp（每 chunk 1 次 BroadCast<float,2,1>，src=attnUb_ 基址 32B 对齐，
 *   dst 行宽 hdim*4B=64/128B 对齐；BuildWVec 同型 LastDim 放置先例）：aexp[j*C + hh*hdim+i] =
 *   attn[c0+j, hh]（纯放置零算术，值 bitwise = GM attn）；per-m 段内累加 = 3 条 C 宽 V-op——
 *   tmp = tsum + v_row（C 宽，lane 序不变）→ tmp ⊙= aexp[j*C]（同乘数 IEEE bitwise = 基线
 *   per-hh Muls）→ result += tmp——attn 逐 m h 次 GetValue S 读 + 3h 条 per-hh V-op 全消。
 *   per-m 消费偏移 j*C*4B ∈ {128,256,512}B 恒 32B 对齐（⛔ attnUb_[j*h] 8B 中偏移为
 *   507035 ADDR_MISALIGN 陷阱，禁走）。resident/fallback 两路径累加面共用（守卫逐字一致）。
 * D3 v 行复用缓存（dup index1 相邻 m 命中跳过 MTE2 重载；opt1 证据 B6 fwd mte2 0.86-0.87，
 *   B6 bwd 0.15 同享）：miss 时先 Alloc 新槽再 Free 旧槽（双缓冲流水不回退）；复用数据逐位
 *   相同 → 值位等价；chunk 末统一归还（ReleaseVRow）。
 * ── opt3（性能迭代 3，profiling/opt2 数据驱动）──
 * E1 workspace 共享反交错表（opt2 残余最大 S 面 = 本地 ctor 每核 6C·L S-op 逐核冗余——fwd PMU
 *   scalar 0.70-0.91 主导，源码账目 B4 ctor ≈12288 ops/核 ≈77us/98.6us；per-m 仅 4 GetValue）：
 *   host 门控 tblShare（tblResident ∧ usedCoreNum≥2 ∧ L·C≥384，B7 L·C=32 小表域保持本地路径）
 *   → 行分区构建（r 从 blkIdx_ 步进 usedCoreNum_，⛔ AIV 标量除法 507035 禁 r%usedCore）→
 *   MTE3 写 workspace 表区 → 单轮软屏障 → 全表 MTE2 回装（零 S 提取）。S 质量 6C·L 均摊
 *   /usedCore（B4 12288→262 ops/核）。屏障原语面 = farthest_point_sampling 生产实证集：
 *   arrive=S_MTE3 事件对+DataCopyPad 4B 槽写（WriteIdxScalar/SplitArrive 同款）；poll=TBuf 块载+
 *   MTE2_S 事件对+UB GetValue（LoadRefPt/SplitPollEq 同款）且 ⛔ 排自身槽（GM 自视失效）；
 *   脏页防御=host 跨调用单调 syncTag（fps 同款）；行→tag 跨地址序=行 MTE3
 *   后 PipeBarrier 全排空再发 tag。⛔ SyncAll 硬件屏障本机实测 507035 禁用。
 *   三构建路径（shared/local/fallback）tDeint 逐位一致 → 下游 tsum/累加全 bitwise 不变，
 *   纯性能开关零数值影响。workspace 用户区 = 表区 L*3C*4B（偏移 0）+ sync 槽区 32B/核
 *   （偏移 syncOffset；kernel 实参 = 用户区基址，fps host L118 wrapper 实证）。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t BLOCK_BYTES = 32; // UB 缓冲 32B 对齐粒度
} // namespace

class AttentionStep2WithRelPosValueV2Kernel {
  public:
    __aicore__ inline AttentionStep2WithRelPosValueV2Kernel() = delete;

    __aicore__ inline ~AttentionStep2WithRelPosValueV2Kernel() = default;

    __aicore__ inline AttentionStep2WithRelPosValueV2Kernel(TPipe *pipe, GM_ADDR attn, GM_ADDR v,
        GM_ADDR index0_offsets, GM_ADDR index1, GM_ADDR table, GM_ADDR rel_idx, GM_ADDR out, GM_ADDR workspace,
        const AttentionStep2WithRelPosValueV2TilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.hHead), hDim_(tiling.hDim),
          cTotal_(tiling.cTotal), tableL_(tiling.tableL), mChunk_(tiling.mChunk), resident_(tiling.tblResident),
          tblShare_(tiling.tblShare), syncTag_(static_cast<int32_t>(tiling.syncTag)),
          syncOffset_(tiling.syncOffset), vCachedIdx_(-1), vHeld_(false) {
        InitTask(tiling);
        InitGM(attn, v, index0_offsets, index1, table, rel_idx, out);
        InitWs(workspace); // opt3-E1：共享表/sync 槽区绑定（仅 tblShare 路径访问）
        mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S); // opt3-E1 屏障事件对（fps InitEvent 同款）
        smte3EvtID_ = pipe_->FetchEventID(HardEvent::S_MTE3);
        InitBuffer();
        if (resident_) {
            if (tblShare_) {
                BuildResidentTableShared(); // opt3-E1：行分区构建 + 软屏障 + MTE2 回装
            } else {
                BuildResidentTable(); // opt1-C2'：整表一次性反交错进本核 UB（每核冗余，L×(1 MTE2+6C S) 摊销）
            }
        }
    }

    // 分核（D2，与 host 公式一一对应）：核心 k 处理 [k*avg, k*avg+avg)，尾核 [·, N)
    __aicore__ inline void InitTask(const AttentionStep2WithRelPosValueV2TilingData &tiling) {
        avgTaskNum_ = tiling.avgTaskNum;
        usedCoreNum_ = tiling.usedCoreNum;
        taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * avgTaskNum_;
        taskEndIdx_ = taskStartIdx_ + avgTaskNum_;
        if (static_cast<uint64_t>(blkIdx_) == usedCoreNum_ - 1) {
            taskEndIdx_ = tiling.totalTaskNum; // 尾核余量（tailTaskNum = N - (usedCoreNum-1)*avgTaskNum）
        }
    }

    __aicore__ inline void InitGM(GM_ADDR attn, GM_ADDR v, GM_ADDR index0_offsets, GM_ADDR index1, GM_ADDR table,
        GM_ADDR rel_idx, GM_ADDR out) {
        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attn));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v));
        offsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0_offsets));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        tableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rel_idx));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    }

    // ── opt3-E1：workspace 绑定（用户区基址；表区偏移 0，sync 槽区偏移 syncOffset_）──
    __aicore__ inline void InitWs(GM_ADDR workspace) {
        if (tblShare_) {
            wsTblGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));
            wsSyncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace + syncOffset_));
        }
    }

    __aicore__ inline void InitBuffer() {
        cTable_ = cTotal_ * 3; // 表块单路宽（(h,hdim,3) 展平，C*3*4B 恒 32B 对齐：hdim∈{16,32}）
        offsBytes_ = AlignUp((avgTaskNum_ + 1) * sizeof(int32_t), BLOCK_BYTES);
        pipe_->InitBuffer(offsBuf_, offsBytes_);
        if (resident_) { // opt1-C2'：常驻模式无逐 m 表载 → tblQue 不分配（UB 让给反交错整表 + 提取暂存）
            pipe_->InitBuffer(residBuf_, tableL_ * cTable_ * sizeof(float));   // tDeint[r][j][k] 常驻整表
            pipe_->InitBuffer(residScratchBuf_, cTable_ * sizeof(float));      // 逐行交错提取暂存（3C）
        } else {
            pipe_->InitBuffer(tblQue_, DOUBLE_BUFFER, cTable_ * 3 * sizeof(float)); // 三路表块一次 Alloc 3 段
        }
        if (tblShare_) { // opt3-E1：屏障面（poll 块载 usedCoreNum*32B + tag 写槽 32B）
            pipe_->InitBuffer(syncBuf_, usedCoreNum_ * 32);
            pipe_->InitBuffer(tagBuf_, 32);
        }
        pipe_->InitBuffer(vQue_, DOUBLE_BUFFER, cTotal_ * sizeof(float));
        pipe_->InitBuffer(aexpBuf_, mChunk_ * cTotal_ * sizeof(float)); // opt2-D2：chunk 级 attn 展开矩阵（host perM 面同式）
        pipe_->InitBuffer(resultBuf_, cTotal_ * sizeof(float)); // 段累加器（每 task 清零，空段 → 输出 0）
        pipe_->InitBuffer(tmpBuf_, cTotal_ * sizeof(float));    // tmp = tsum_c 复用槽（per-m 瞬态）
        pipe_->InitBuffer(attnBuf_, AlignUp(mChunk_ * hHead_ * sizeof(float), BLOCK_BYTES));
        pipe_->InitBuffer(idx1Buf_, AlignUp(mChunk_ * sizeof(int32_t), BLOCK_BYTES));
        pipe_->InitBuffer(relBuf_, AlignUp(mChunk_ * 3 * sizeof(int32_t), BLOCK_BYTES));
        offsUb_ = offsBuf_.Get<int32_t>();
        resultUb_ = resultBuf_.Get<float>();
        tmpUb_ = tmpBuf_.Get<float>();
        attnUb_ = attnBuf_.Get<float>();
        idx1Ub_ = idx1Buf_.Get<int32_t>();
        relUb_ = relBuf_.Get<int32_t>();
        if (resident_) {
            tDeintUb_ = residBuf_.Get<float>();
            residScratchUb_ = residScratchBuf_.Get<float>();
        }
        aexpUb_ = aexpBuf_.Get<float>();
    }

    // ── opt2-D3：v 行复用缓存（dup index1 相邻 m 命中跳过 MTE2 重载；复用数据逐位相同）──
    // miss 时先 Alloc 新槽（保持 2 槽流水）再 Free 旧槽——MTE2 与上一 m V 仍重叠，非 dup 场景
    // 流水形态与基线一致；chunk 末 ReleaseVRow 统一归还。
    __aicore__ inline LocalTensor<float> LoadVRowCached(int64_t vIdx) {
        if (!(vHeld_ && vIdx == vCachedIdx_)) {
            LocalTensor<float> vUb = vQue_.AllocTensor<float>();
            DataCopyPad(vUb, vGm_[vIdx * static_cast<int64_t>(cTotal_)],
                {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {});
            vQue_.EnQue(vUb);
            vUb = vQue_.DeQue<float>();
            if (vHeld_) {
                vQue_.FreeTensor(vHeldUb_); // 后 Alloc 先 Free：队列深 2 内不阻塞
            }
            vHeldUb_ = vUb;
            vCachedIdx_ = vIdx;
            vHeld_ = true;
        }
        return vHeldUb_;
    }

    __aicore__ inline void ReleaseVRow() {
        if (vHeld_) {
            vQue_.FreeTensor(vHeldUb_);
            vHeld_ = false;
        }
    }

    // ── opt1-C2'：整表一次性反交错（每核冗余，ctor 期）──
    // tDeint[r][j][k] = table[r, hh(k), i(k), j]（k=hh*hdim+i；flatten 位 r*3C + j*C + k）。
    // 每行：1 次 DataCopyPad(3C 交错行) → PipeBarrier(MTE2→S) → 6C S-op（3C GetValue + 3C SetValue）
    // 纯数据搬运位不变换（值 bitwise = GM 表）；末尾一道 PipeBarrier 收尾 S→V（per-m V Add 消费）。
    __aicore__ inline void BuildResidentTable() {
        for (uint64_t r = 0; r < tableL_; ++r) {
            DataCopyPad(residScratchUb_, tableGm_[static_cast<int64_t>(r) * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {});
            PipeBarrier<PIPE_ALL>(); // (a)：MTE2 行载 → S 提取读前同步
            uint64_t base = r * cTable_;
            for (uint64_t k = 0; k < cTotal_; ++k) {
                tDeintUb_.SetValue(base + k, residScratchUb_.GetValue(k * 3));                   // j=0 槽
                tDeintUb_.SetValue(base + cTotal_ + k, residScratchUb_.GetValue(k * 3 + 1));     // j=1 槽
                tDeintUb_.SetValue(base + 2 * cTotal_ + k, residScratchUb_.GetValue(k * 3 + 2)); // j=2 槽
            }
        }
        PipeBarrier<PIPE_ALL>(); // S(SetValue) → V(per-m tsum Add) 收尾（构造期一次性）
    }

    // ── opt3-E1：workspace 共享反交错表（行分区构建 + 单轮软屏障 + 全表 MTE2 回装）──
    // 本地 ctor 的 6C·L S-op 逐核冗余（profiling/opt2：fwd scalar 0.70-0.91 主导面大头）→ 行分区
    // 构建（S 均摊 /usedCore）+ MTE3 写 workspace 表区 + 软屏障 + 全表 MTE2 回装（零 S 提取）。
    // 屏障原语面 = fps 生产实证集；行→tag 跨地址序 = 行 MTE3 后 PipeBarrier 全排空再发 tag。
    // 产出 tDeint 与本地路径逐位一致（同一 6C S 提取，仅执行位置不同）→ 纯性能开关。
    __aicore__ inline void BuildResidentTableShared() {
        for (uint64_t r = static_cast<uint64_t>(blkIdx_); r < tableL_; r += usedCoreNum_) { // 行分区（r+=usedCore
            DataCopyPad(residScratchUb_, tableGm_[static_cast<int64_t>(r) * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {}); // 避除法——⛔ AIV 标量除法 507035）
            PipeBarrier<PIPE_ALL>(); // (a)：MTE2 行载 → S 提取读前同步
            uint64_t base = r * cTable_;
            for (uint64_t k = 0; k < cTotal_; ++k) {
                tDeintUb_.SetValue(base + k, residScratchUb_.GetValue(k * 3));                   // j=0 槽
                tDeintUb_.SetValue(base + cTotal_ + k, residScratchUb_.GetValue(k * 3 + 1));     // j=1 槽
                tDeintUb_.SetValue(base + 2 * cTotal_ + k, residScratchUb_.GetValue(k * 3 + 2)); // j=2 槽
            }
        }
        PipeBarrier<PIPE_ALL>(); // S(SetValue) → MTE3 行写出（排空前置）
        for (uint64_t r = static_cast<uint64_t>(blkIdx_); r < tableL_; r += usedCoreNum_) {
            DataCopyPad(wsTblGm_[static_cast<int64_t>(r) * static_cast<int64_t>(cTable_)], tDeintUb_[r * cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>(); // 行写 MTE3 全排空后才发 tag（行→tag 跨地址序保障，强于 FIFO 依赖）
        // arrive：单调 tag 写自家 32B 槽（fps WriteIdxScalar/SplitArrive 同款 S_MTE3 事件对 + 4B 槽写）
        auto tagUb = tagBuf_.Get<int32_t>();
        tagUb.SetValue(0, syncTag_);
        SetFlag<HardEvent::S_MTE3>(smte3EvtID_);
        WaitFlag<HardEvent::S_MTE3>(smte3EvtID_);
        DataCopyPad(wsSyncGm_[static_cast<int64_t>(blkIdx_) * 8], tagUb[0], {1, 4, 0, 0, 0});
        PipeBarrier<PIPE_ALL>(); // 本核 MTE3 全排空后才开始轮询（fps SplitArrive 尾部同款）
        // poll 他人槽（⛔ 排自身：GM 自视失效，本核到达由寄存器即知；脏页旧 tag < 本轮
        // syncTag 无假通过；迭代上界 = fps SplitPollEq 同款）
        auto syncUb = syncBuf_.Get<int32_t>();
        uint32_t iter = 0;
        while (iter < 10000000U) {
            DataCopyPad(syncUb, wsSyncGm_[0], {1, static_cast<uint32_t>(usedCoreNum_ * 32), 0, 0, 0},
                {true, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
            bool all = true;
            for (uint64_t i = 0; i < usedCoreNum_; ++i) {
                if (i != static_cast<uint64_t>(blkIdx_) && syncUb.GetValue(i * 8) < syncTag_) {
                    all = false;
                    break;
                }
            }
            ++iter;
            if (all) {
                break;
            }
        }
        for (uint64_t r = 0; r < tableL_; ++r) { // 全表回装（纯 MTE2 零 S；本核行覆写 = 同字节幂等）
            DataCopyPad(tDeintUb_[r * cTable_], wsTblGm_[static_cast<int64_t>(r) * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {});
        }
        PipeBarrier<PIPE_ALL>(); // MTE2 回装 → V（per-m tsum Add）收尾（镜像本地 ctor 尾屏障）
    }

    // ── tsum 三路提取（S 标量基线；resident=1 时不走此路径）──
    // tsum_c[k] = tbl[k*3+0] + tbl[C*3 + k*3+1] + tbl[2*C*3 + k*3+2]（k = hh*hdim + i；
    // r1→j0 / r2→j1 / r3→j2，table 扁平步长 r→C*3 / h→hdim*3 / i→3 / j→1）
    __aicore__ inline void ExtractTsum(const LocalTensor<float> &tblUb) {
        PipeBarrier<PIPE_ALL>(); // (b')：V 写（上一 m tmpUb_ Add/Muls）→ S 写（tmpUb_ tsum 提取）——跨 m 同 buffer 复用对称守卫（与 grad prod/wUb (b') 同型）
        for (uint64_t k = 0; k < cTotal_; ++k) {
            float t0 = tblUb.GetValue(k * 3);
            float t1 = tblUb.GetValue(cTable_ + k * 3 + 1);
            float t2 = tblUb.GetValue(2 * cTable_ + k * 3 + 2);
            tmpUb_.SetValue(k, t0 + t1 + t2); // tmp = tsum_c 复用槽
        }
    }

    // ── opt1-C2'：resident 模式 tsum = 常驻反交错槽 2 条稠密 V Add ──
    // tsum[k] = tDeint[r1]j0[k] + tDeint[r2]j1[k] + tDeint[r3]j2[k]，加法序 (t0+t1)+t2 与基线
    // 标量提取逐位一致（值位等价）；全 V 无 S，且 (b)/(b') 屏障不再需要（V→V 同管线顺序）。
    __aicore__ inline void ExtractTsumResident(int64_t r1, int64_t r2, int64_t r3) {
        uint64_t b1 = static_cast<uint64_t>(r1) * cTable_;
        uint64_t b2 = static_cast<uint64_t>(r2) * cTable_;
        uint64_t b3 = static_cast<uint64_t>(r3) * cTable_;
        Add(tmpUb_, tDeintUb_[b1], tDeintUb_[b2 + cTotal_], static_cast<uint32_t>(cTotal_));
        Add(tmpUb_, tmpUb_, tDeintUb_[b3 + 2 * cTotal_], static_cast<uint32_t>(cTotal_));
    }

    // 段内 chunk 处理（UB 段内 m 升序累加，D3-1 确定性化等价改写；opt2-D2 aexp 展开 + opt2-D3 v 缓存）
    __aicore__ inline void ProcessChunk(int64_t c0, uint64_t mCnt) {
        // 规则流块载：attn 列全行 (mCnt,h) / index1 (mCnt,) / rel_idx (mCnt,3)（DataCopyPad 4 参）
        DataCopyPad(attnUb_, attnGm_[c0 * static_cast<int64_t>(hHead_)],
            {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0}, {});
        DataCopyPad(idx1Ub_, index1Gm_[c0], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
        DataCopyPad(relUb_, relIdxGm_[c0 * 3], {1, static_cast<uint32_t>(mCnt * 3 * sizeof(int32_t)), 0, 0, 0}, {});
        PipeBarrier<PIPE_ALL>(); // (a)：TBuf 块载后读前显式同步
        // opt2-D2：aexp[j*C + hh*hdim+i] = attn[c0+j, hh]（每 chunk 1 次 BroadCast 摊销；src=attnUb_
        // 基址 32B 对齐、dst 行宽 hdim*4B 对齐——BuildWVec 同型 LastDim 放置；纯放置值 bitwise = GM attn）
        uint32_t aexpDst[2] = {static_cast<uint32_t>(mCnt * hHead_), static_cast<uint32_t>(hDim_)};
        uint32_t aexpSrc[2] = {static_cast<uint32_t>(mCnt * hHead_), 1};
        BroadCast<float, 2, 1>(aexpUb_, attnUb_, aexpDst, aexpSrc);
        for (uint64_t j = 0; j < mCnt; ++j) {
            int64_t vIdx = static_cast<int64_t>(idx1Ub_.GetValue(j)); // UB 标量读
            int64_t r1 = static_cast<int64_t>(relUb_.GetValue(j * 3));
            int64_t r2 = static_cast<int64_t>(relUb_.GetValue(j * 3 + 1));
            int64_t r3 = static_cast<int64_t>(relUb_.GetValue(j * 3 + 2));

            LocalTensor<float> tblUb; // fallback 路径表块槽（resident 路径不触碰；声明提前保作用域，基线 Free 时序不变）
            if (resident_) { // opt1-C2'：tsum 走常驻槽 2 条 V Add；无逐 m 表 MTE2、无 (b)/(b') 屏障
                ExtractTsumResident(r1, r2, r3);
            } else {
            // 表块三路载入（跨 m 双缓冲流水，TQue 内建 MTE2→消费同步；段偏移 C*3*4B 恒 32B 对齐）
            tblUb = tblQue_.AllocTensor<float>();
            DataCopyPad(tblUb, tableGm_[r1 * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {});
            DataCopyPad(tblUb[cTable_], tableGm_[r2 * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {});
            DataCopyPad(tblUb[2 * cTable_], tableGm_[r3 * static_cast<int64_t>(cTable_)],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}, {});
            tblQue_.EnQue(tblUb);
            tblUb = tblQue_.DeQue<float>();

            ExtractTsum(tblUb);
            PipeBarrier<PIPE_ALL>(); // (b)：S 写（tsum 提取）→ V 读
            } // opt1-C2' resident/fallback 分支闭合（两路径守卫与累加面逐字一致）

            // v 行载入（opt2-D3 缓存，dup 相邻 m 命中跳过 MTE2 重载）
            LocalTensor<float> vUb = LoadVRowCached(vIdx);

            // 段内累加（opt2-D2 向量化，C 宽 3 V-op 零 attn S 读；per-lane 序与基线逐位一致）：
            // tmp = tsum + v_row（C 宽，原 per-hh Add lane 序不变）→ tmp ⊙= aexp[j*C]（同乘数
            // IEEE bitwise = 原 per-hh Muls）→ result += tmp（原 per-hh Add）——fwd bitwise 域不破坏
            Add(tmpUb_, tmpUb_, vUb, static_cast<uint32_t>(cTotal_));              // tmp = tsum + v
            Mul(tmpUb_, tmpUb_, aexpUb_[j * cTotal_], static_cast<uint32_t>(cTotal_)); // tmp = a_row⊙(tsum+v)
            Add(resultUb_, resultUb_, tmpUb_, static_cast<uint32_t>(cTotal_));
            if (!resident_) {
                tblQue_.FreeTensor(tblUb); // fallback 路径槽归还（resident 路径无 tblUb；作用域说明见上）
            }
            // vUb 由 opt2-D3 缓存持有，chunk 末 ReleaseVRow 统一归还
        }
        ReleaseVRow(); // opt2-D3：chunk 末归还 v 缓存槽（下 chunk 首 vIdx 重建）
    }

  public:
    __aicore__ inline void Process() {
        // offsets 块载：任务区间 [taskStart, taskEnd) → offsets[taskStart .. taskEnd] 共 taskLen+1 个 int32
        uint64_t taskLen = taskEndIdx_ - taskStartIdx_;
        DataCopyPad(offsUb_, offsGm_[static_cast<int64_t>(taskStartIdx_)],
            {1, static_cast<uint32_t>((taskLen + 1) * sizeof(int32_t)), 0, 0, 0}, {});
        PipeBarrier<PIPE_ALL>(); // (a)
        for (uint64_t q = taskStartIdx_; q < taskEndIdx_; ++q) {
            int64_t segStart = static_cast<int64_t>(offsUb_.GetValue(q - taskStartIdx_));
            int64_t segEnd = static_cast<int64_t>(offsUb_.GetValue(q - taskStartIdx_ + 1));
            Duplicate(resultUb_, 0.0f, static_cast<uint32_t>(cTotal_)); // 段累加器清零（空段 → 输出行 0，边界 1）
            if (segStart < segEnd) { // 空 m 段守卫（唯一外层；跳过累加仍直写 0）
                for (int64_t c0 = segStart; c0 < segEnd; c0 += static_cast<int64_t>(mChunk_)) {
                    uint64_t mCnt = static_cast<uint64_t>(segEnd - c0);
                    if (mCnt > mChunk_) {
                        mCnt = mChunk_; // chunk 尾块截断（段长超 n_max 声明时段内多轮流式）
                    }
                    ProcessChunk(c0, mCnt);
                }
            }
            // 段末单写者直写（零原子，D3-1；q*cTotal*4B 与表块偏移均 32B 对齐）
            PipeBarrier<PIPE_ALL>(); // (c)：V 写（result_c）→ MTE3 出向
            DataCopyPad(outGm_[static_cast<int64_t>(q) * static_cast<int64_t>(cTotal_)], resultUb_,
                {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>(); // (d)：MTE3 出向（resultUb_ 读）→ 下一 q V 清（resultUb_ 跨 q 复用 WAR 守卫，
                // 无此屏障时下一 q Duplicate 清零可与本 q MTE3 读竞速 → 输出行被清零写出）
        }
    }

  private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> attnGm_, vGm_, tableGm_, outGm_;
    GlobalTensor<int32_t> offsGm_, index1Gm_, relIdxGm_;
    GlobalTensor<float> wsTblGm_;        // opt3-E1：workspace 反交错表区（用户区偏移 0）
    GlobalTensor<int32_t> wsSyncGm_;     // opt3-E1：workspace sync 槽区（用户区偏移 syncOffset_）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> tblQue_; // 三路表块（一次 Alloc 内 3 段 DataCopyPad）跨 m 双缓冲（fallback 路径专用）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> vQue_;   // v 行跨 m 双缓冲（槽借予 opt2-D3 缓存持有）
    TBuf<TPosition::VECCALC> offsBuf_, resultBuf_, tmpBuf_, residBuf_, residScratchBuf_, attnBuf_, idx1Buf_,
        relBuf_, aexpBuf_;
    TBuf<TPosition::VECCALC> syncBuf_, tagBuf_; // opt3-E1：poll 块载槽 + tag 写槽（仅 tblShare 分配）
    LocalTensor<int32_t> offsUb_, idx1Ub_, relUb_;
    LocalTensor<float> resultUb_, tmpUb_, tDeintUb_, residScratchUb_, attnUb_, aexpUb_, vHeldUb_;
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, hDim_, cTotal_, tableL_, mChunk_, cTable_; // mTotal_/tableL_：容量冗余字段
    uint64_t avgTaskNum_, usedCoreNum_, offsBytes_;
    uint64_t resident_; // opt1-C2'：常驻反交错表模式（host 决策写入 TilingData，均匀分支）
    uint64_t tblShare_;  // opt3-E1：workspace 共享反交错表模式（镜像 resident_ 形态，均匀分支）
    uint64_t syncOffset_; // opt3-E1：workspace 用户区内 sync 槽区字节偏移
    int32_t syncTag_;    // opt3-E1：本轮 barrier 单调 tag（host g_tagSeq 递增，int32 槽承载）
    TEventID mte2SEvtID_, smte3EvtID_; // opt3-E1：屏障事件对（fps InitEvent 同款 FetchEventID）
    int64_t vCachedIdx_; // opt2-D3：v 行缓存命中键（-1 = 空）
    bool vHeld_;         // opt2-D3：缓存槽在持标志
};

extern "C" __global__ __aicore__ void attention_step2_with_rel_pos_value_v2(GM_ADDR attn, GM_ADDR v,
    GM_ADDR index0_offsets, GM_ADDR index1, GM_ADDR table, GM_ADDR rel_idx, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    AttentionStep2WithRelPosValueV2Kernel kernel(
        &pipe, attn, v, index0_offsets, index1, table, rel_idx, output, workspace, tilingData);
    kernel.Process();
}
