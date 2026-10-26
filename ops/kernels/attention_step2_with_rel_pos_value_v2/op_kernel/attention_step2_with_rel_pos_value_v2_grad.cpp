/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_with_rel_pos_value_v2_grad bwd AscendC kernel（AIV）。
 * 语义真值（参考实现同构，bwd）：
 *   grad_attn[m,h]  = Σ_i grad_out[q,h,i]·(tsum_i + v[index1[m],h,i])  （⛔ 无 attn 因子；
 *                      WRS 归约直写 D3-2 位确定）
 *   grad_v[index1[m],h,i] += attn[m,h]·grad_out[q,h,i]                 （D3-3 DMA 随路原子散射）
 *   grad_table[r_j,h,i,j] += attn[m,h]·grad_out[q,h,i]（j=0/1/2 ↔ r1/r2/r3，D3-4 三路 W_j 原子散射）
 * 结构（硬约束）：TQue<VECIN,2> 双缓冲承载表块/v 行；grad_attn chunk 攒批直写
 *   （task=q 红利：(m,h) 行连续，每 chunk 单次 DataCopyPad，D3-2）；索引/attn/rel_idx TBuf 块载 +
 *   PipeBarrier。
 * 三类跨管线同步纪律 + 实现侧补齐第 (b') 类：
 *   (a) TBuf 规则流块载后读前 PipeBarrier；
 *   (b) S 写（tsum 提取）→ V 读：PipeBarrier；
 *   (b') V 写（prod Muls + wUb Duplicate）→ S 读（prod GetValue 构造 W_j）：PipeBarrier——
 *        v1 grad MaskedReduceHead（WRS→GetValue 前置 PipeBarrier）同型纪律；
 *   (c) V/S 写（prod/wUb/gAttn）→ MTE3 出向：PipeBarrier（v1 grad L456 先例）。
 *   下一 m 对 prod/wUb 的 V 重写发生在其后 (b) 类 PIPE_ALL 屏障之后（先排空本 m 全部 MTE3
 *   原子读），slot 复用无跨 m 竞争；gAttn 跨 chunk 复用由下轮 (a) 屏障排空（v1 同构）。
 * grad_table W_j 构造（opt1-C3 向量化，性能迭代 1；基线 bwd aiv_scalar_ratio 0.835-0.955、
 *   BuildW 4C S-op/m 为 bwd 标量第二大项）：基线 Duplicate(0) 零填充 + 3C lane 标量 SetValue
 *   改为 BroadCast 放置型零扩展（prod→(C,3) 交错三份，dstS={C,3}/srcS={C,1}，
 *   dot_prod_with_idx_grad.cpp:339 / bev_pool_v3_grad.cpp:260 同款上板先例）+ e_j 掩码 Mul
 *   （lane (3k+κ) = prod[k]·(κ==j)）——wUb_j[3k+j]=prod[k]、其余 lane=±0（prod×0.0 符号零；
 *   原子加 +0/-0 恒等 x+0=x，grad_table 宽容档 allclose 不受影响；NaN 传播差异仅限
 *   非 j lane 的 0×NaN=NaN——junk lane 原子加 +NaN 语义变化，golden 有限输入域不触发，
 *   见 result 披露）。逐路 6 V-op 零 S-op；grad_attn 归约路径（ExtractTsum 标量 + WRS）⛔
 *   本轮不动——位确定直写档（D3-2 逐位主判）不容求和树重排。
 *   ⚠ e_j 构造为纯 S SetValue（ctor 一次性，3×3C S-op 摊销）+ ctor 尾一道 PipeBarrier（S→V）。
 * SetAtomicAdd 纪律（D3-3/4）：SetAtomicAdd<float>() → 本批原子 DataCopyPad → SetAtomicNone()
 *   成对最小作用域；grad_attn 攒批直写绝不进入原子作用域（注 4）。
 * ⛔ 全 kernel 零 GlobalTensor 标量访问。V 指令 count ∈ {hdim, C, 9C} ≥ 8
 *   （hdim∈{16,32} host 已拦）；WholeReduceSum 单 repeat（hdim ≤ 64，单 repeat 循环形态）。
 * ⛔ 类内仅定义、无同签名重复声明。
 * ── opt2（性能迭代 2，profiling/opt1 数据驱动；四手段全部值位等价设计）──
 * D1 grad 常驻反交错表（镜像 fwd opt1-C2'；opt1 残余瓶颈 = bwd scalar 0.64-0.78 [ExtractTsum
 *   4C S-op/m] + 逐 m 表块 3×3C MTE2）：host 决策 tblResident（L≥1 ∧ M>2L ∧ 整表+暂存适配 UB）
 *   → resident=1 时每核 ctor 一次性整表反交错进 UB（tDeint[r][j][k] = table[r,hh,i,j]，每行
 *   1 次 DataCopyPad(3C)+6C S 提取，L×(1 MTE2+6C S) 摊销）→ per-m tsum = 2 条稠密 V Add——
 *   ⛔ 求和序 = (t0+t1)+t2 与基线标量提取逐位一致（值位等价 → tsumV Add/Mul/WRS 归约树不变 →
 *   grad_attn 位确定档不受影响）；同时 (b)/(b') 屏障与逐 m 表 MTE2 消除。resident 路径跨 m
 *   新增 (b'') 屏障（ProcessEdge 顶）：上 m MTE3 原子读 prod/wUb → 本 m V 重写 WAR 守卫
 *   （fallback 由 (b') 承担的排空职责在 resident 下的等价替位，UB 跨迭代复用全量扫描结论）。
 * D2 chunk 级 attn 展开矩阵 aexp（每 chunk 1 次 BroadCast<float,2,1>，src=attnUb_ 基址 32B 对齐，
 *   dst 行宽 hdim*4B=64/128B 对齐；BuildWVec 同型 LastDim 放置先例）：aexp[j*C + hh*hdim+i] =
 *   attn[c0+j, hh]（纯放置零算术，值 bitwise = GM attn）；per-m prod 构建 = 1 条 C 宽 Mul
 *   （prod[k] = aexp[j*C+k]·go[k]，乘法交换律 IEEE bitwise = 基线 per-hh Muls(go,a)）——
 *   attn 逐 m h 次 GetValue S 读 + h 条 Muls 全消。per-m 消费偏移 j*C*4B ∈ {128,256,512}B
 *   恒 32B 对齐（⛔ attnUb_[j*h] 8B 中偏移为 507035 ADDR_MISALIGN 陷阱，禁走）。
 * D3 v 行复用缓存（dup index1 相邻 m 命中跳过 MTE2 重载；opt1 证据 B6 fwd mte2 0.86-0.87，
 *   B6 bwd 0.15 同享）：miss 时先 Alloc 新槽再 Free 旧槽（双缓冲流水不回退，MTE2 与上 m V 仍
 *   重叠）；复用数据逐位相同 → 值位等价；chunk 末统一归还（ReleaseVRow）。
 * D4 grad_table 等行预合并（opt1 证据 B7 bwd mte3 0.80 单槽三路原子冲突）：r 相等路径的 wUb 段
 *   在 (c) 屏障前 V 域 Add 合并 → 原子事务 3→1（全等）/3→2（对等）；逐 lane 加数多重集不变
 *   （junk lane = ±0，x+±0 = x IEEE bitwise；GM 端核内 m 升序实加序列不变；n≤8 单核 bitwise
 *   域逐 lane 同序保持）。零额外屏障（合并 Add 位于既有 (c) 之前）。
 * ── opt3（性能迭代 3，profiling/opt2 数据驱动；镜像 fwd E1）──
 * E1 workspace 共享反交错表（bwd PMU scalar 0.43-0.58 中 ctor 6C·L 占 S-busy 30-51%——B4 bwd
 *   ≈68us/132us）：host 门控 tblShare（tblResident ∧ usedCoreNum≥2 ∧ L·C≥384；usedCoreNum≥2
 *   同时天然排除 C1g 单核域 n≤8，守卫散射序与构建路径正交）→ 行分区构建（r+=usedCore 避除法）
 *   → MTE3 写 workspace → 单轮软屏障（arrive=S_MTE3 事件对+4B 槽写；poll=TBuf 块载+MTE2_S 事件
 *   对+GetValue 且排自身；脏页防御=host 单调 syncTag；行→tag 序=行 MTE3 全排空后发 tag；
 *   ⛔ SyncAll 本机 507035 禁用）→ 全表 MTE2 回装。tDeint 与本地路径逐位一致 →
 *   tsumV/tsum_pd/prod/WRS 归约树全不变 → grad_attn 位确定档 / grad_v/grad_table bitwise 域不受影响。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint64_t GATTN_SLACK_FLOATS = 8; // WRS fp32 结果 8-float 窗口越界末槽吸收
} // namespace

class AttentionStep2WithRelPosValueV2GradKernel {
  public:
    __aicore__ inline AttentionStep2WithRelPosValueV2GradKernel() = delete;

    __aicore__ inline ~AttentionStep2WithRelPosValueV2GradKernel() = default;

    __aicore__ inline AttentionStep2WithRelPosValueV2GradKernel(TPipe *pipe, GM_ADDR gradOut, GM_ADDR attn, GM_ADDR v,
        GM_ADDR index0_offsets, GM_ADDR index1, GM_ADDR table, GM_ADDR rel_idx, GM_ADDR gradAttn, GM_ADDR gradV,
        GM_ADDR gradTable, GM_ADDR workspace, const AttentionStep2WithRelPosValueV2GradTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()), mTotal_(tiling.mTotal), hHead_(tiling.hHead), hDim_(tiling.hDim),
          cTotal_(tiling.cTotal), tableL_(tiling.tableL), mChunk_(tiling.mChunk), resident_(tiling.tblResident),
          tblShare_(tiling.tblShare), syncTag_(static_cast<int32_t>(tiling.syncTag)),
          syncOffset_(tiling.syncOffset), vCachedIdx_(-1), vHeld_(false) {
        InitTask(tiling);
        InitGM(gradOut, attn, v, index0_offsets, index1, table, rel_idx, gradAttn, gradV, gradTable);
        InitWs(workspace); // opt3-E1：共享表/sync 槽区绑定（仅 tblShare 路径访问）
        mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S); // opt3-E1 屏障事件对（fps InitEvent 同款）
        smte3EvtID_ = pipe_->FetchEventID(HardEvent::S_MTE3);
        InitBuffer();
        if (resident_) {
            if (tblShare_) {
                BuildResidentTableShared(); // opt3-E1：行分区构建 + 软屏障 + MTE2 回装
            } else {
                BuildResidentTable(); // opt2-D1：整表一次性反交错进本核 UB（每核冗余，ctor 期）
            }
        }
        BuildEj(); // opt1-C3：e_j 相位掩码 ctor 一次性构造（编辑 ctor 时遗漏致 grad_table 全坏——
                   // 掩码缺失仅伤 wUb 掩码面，grad_v 直写 prod 不受影响，症状=grad_table 流独坏）
    }

    // 分核（D2，与 host 公式一一对应）：核心 k 处理 [k*avg, k*avg+avg)，尾核 [·, N)
    __aicore__ inline void InitTask(const AttentionStep2WithRelPosValueV2GradTilingData &tiling) {
        avgTaskNum_ = tiling.avgTaskNum;
        usedCoreNum_ = tiling.usedCoreNum;
        taskStartIdx_ = static_cast<uint64_t>(blkIdx_) * avgTaskNum_;
        taskEndIdx_ = taskStartIdx_ + avgTaskNum_;
        if (static_cast<uint64_t>(blkIdx_) == usedCoreNum_ - 1) {
            taskEndIdx_ = tiling.totalTaskNum; // 尾核余量
        }
    }

    __aicore__ inline void InitGM(GM_ADDR gradOut, GM_ADDR attn, GM_ADDR v, GM_ADDR index0_offsets, GM_ADDR index1,
        GM_ADDR table, GM_ADDR rel_idx, GM_ADDR gradAttn, GM_ADDR gradV, GM_ADDR gradTable) {
        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradOut));
        attnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(attn));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(v));
        offsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index0_offsets));
        index1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index1));
        tableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
        relIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rel_idx));
        gradAttnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradAttn));
        gradVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradV));
        gradTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradTable));
    }

    // ── opt3-E1：workspace 绑定（用户区基址；表区偏移 0，sync 槽区偏移 syncOffset_；镜像 fwd）──
    __aicore__ inline void InitWs(GM_ADDR workspace) {
        if (tblShare_) {
            wsTblGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));
            wsSyncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace + syncOffset_));
        }
    }

    __aicore__ inline void InitBuffer() {
        cTable_ = cTotal_ * 3;
        offsBytes_ = AlignUp((avgTaskNum_ + 1) * sizeof(int32_t), BLOCK_BYTES);
        pipe_->InitBuffer(offsBuf_, offsBytes_);
        pipe_->InitBuffer(aexpBuf_, mChunk_ * cTotal_ * sizeof(float)); // opt2-D2：chunk 级 attn 展开矩阵（host perM 面同式）
        if (resident_) { // opt2-D1：常驻模式无逐 m 表载 → tblQue 不分配（UB 让给反交错整表 + 提取暂存）
            pipe_->InitBuffer(residBuf_, tableL_ * cTable_ * sizeof(float));
            pipe_->InitBuffer(residScratchBuf_, cTable_ * sizeof(float));
        } else {
            pipe_->InitBuffer(tblQue_, DOUBLE_BUFFER, cTable_ * 3 * sizeof(float));
        }
        if (tblShare_) { // opt3-E1：屏障面（poll 块载 usedCoreNum*32B + tag 写槽 32B；镜像 fwd）
            pipe_->InitBuffer(syncBuf_, usedCoreNum_ * 32);
            pipe_->InitBuffer(tagBuf_, 32);
        }
        pipe_->InitBuffer(vQue_, DOUBLE_BUFFER, cTotal_ * sizeof(float));
        // gAttn 攒批槽：mChunk*h + 8 slack（WRS fp32 结果 8-float 窗口跨槽重叠由后写覆盖，
        // 末槽越界由 +8 slack 吸收；出向 blockLen=mCnt*h 只取有效 lane）
        pipe_->InitBuffer(gAttnBuf_, AlignUp((mChunk_ * hHead_ + GATTN_SLACK_FLOATS) * sizeof(float), BLOCK_BYTES));
        pipe_->InitBuffer(goRowBuf_, cTotal_ * sizeof(float));  // grad_out 行（段内所有 m 共享，每 task 载一次）
        pipe_->InitBuffer(prodBuf_, cTotal_ * sizeof(float));   // prod = attn·go（grad_v/grad_table 共用源）
        pipe_->InitBuffer(tsumCBuf_, cTotal_ * sizeof(float));  // tsum 三路提取槽
        pipe_->InitBuffer(tsumVBuf_, cTotal_ * sizeof(float));  // tsum_v 合并槽；tsum_pd 复用
        pipe_->InitBuffer(wBuf_, cTable_ * 3 * sizeof(float));  // W_j 构造区（3 路 × C×3）
        pipe_->InitBuffer(ej0Buf_, cTable_ * sizeof(float));    // e_j 相位掩码 ×3（ctor 一次性 S 构造，opt1-C3）
        pipe_->InitBuffer(ej1Buf_, cTable_ * sizeof(float));
        pipe_->InitBuffer(ej2Buf_, cTable_ * sizeof(float));
        pipe_->InitBuffer(attnBuf_, AlignUp(mChunk_ * hHead_ * sizeof(float), BLOCK_BYTES));
        pipe_->InitBuffer(idx1Buf_, AlignUp(mChunk_ * sizeof(int32_t), BLOCK_BYTES));
        pipe_->InitBuffer(relBuf_, AlignUp(mChunk_ * 3 * sizeof(int32_t), BLOCK_BYTES));
        offsUb_ = offsBuf_.Get<int32_t>();
        gAttnUb_ = gAttnBuf_.Get<float>();
        goRowUb_ = goRowBuf_.Get<float>();
        prodUb_ = prodBuf_.Get<float>();
        tsumCUb_ = tsumCBuf_.Get<float>();
        tsumVUb_ = tsumVBuf_.Get<float>();
        wUb_ = wBuf_.Get<float>();
        ej0Ub_ = ej0Buf_.Get<float>();
        ej1Ub_ = ej1Buf_.Get<float>();
        ej2Ub_ = ej2Buf_.Get<float>();
        attnUb_ = attnBuf_.Get<float>();
        idx1Ub_ = idx1Buf_.Get<int32_t>();
        relUb_ = relBuf_.Get<int32_t>();
        aexpUb_ = aexpBuf_.Get<float>();
        if (resident_) {
            tDeintUb_ = residBuf_.Get<float>();
            residScratchUb_ = residScratchBuf_.Get<float>();
        }
    }

    // ── opt2-D1：整表一次性反交错（每核冗余，ctor 期；与 fwd opt1-C2' 同构）──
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

    // ── opt3-E1：workspace 共享反交错表（行分区构建 + 单轮软屏障 + 全表 MTE2 回装；镜像 fwd）──
    // 屏障原语面 = fps 生产实证集（⛔ SyncAll 本机 507035 禁用）；行→tag 跨地址序 =
    // 行 MTE3 后 PipeBarrier 全排空再发 tag。tDeint 与本地路径逐位一致 → 下游全 bitwise 不变。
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
        PipeBarrier<PIPE_ALL>(); // 行写 MTE3 全排空后才发 tag（行→tag 跨地址序保障）
        // arrive：单调 tag 写自家 32B 槽（fps WriteIdxScalar/SplitArrive 同款）
        auto tagUb = tagBuf_.Get<int32_t>();
        tagUb.SetValue(0, syncTag_);
        SetFlag<HardEvent::S_MTE3>(smte3EvtID_);
        WaitFlag<HardEvent::S_MTE3>(smte3EvtID_);
        DataCopyPad(wsSyncGm_[static_cast<int64_t>(blkIdx_) * 8], tagUb[0], {1, 4, 0, 0, 0});
        PipeBarrier<PIPE_ALL>(); // 本核 MTE3 全排空后才开始轮询（fps SplitArrive 尾部同款）
        // poll 他人槽（⛔ 排自身：GM 自视失效；脏页旧 tag < 本轮 syncTag 无假通过；镜像 fwd）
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

    // ── opt2-D1：resident 模式 tsum = 常驻反交错槽 2 条稠密 V Add（V→V 同管线序，无 (b)/(b')）──
    // tsum[k] = tDeint[r1]j0[k] + tDeint[r2]j1[k] + tDeint[r3]j2[k]，加法序 (t0+t1)+t2 与基线
    // 标量提取逐位一致（值位等价 → grad_attn WRS 归约树不变，位确定档保持）；全 V 无 S。
    __aicore__ inline void ExtractTsumResident(int64_t r1, int64_t r2, int64_t r3) {
        uint64_t b1 = static_cast<uint64_t>(r1) * cTable_;
        uint64_t b2 = static_cast<uint64_t>(r2) * cTable_;
        uint64_t b3 = static_cast<uint64_t>(r3) * cTable_;
        Add(tsumCUb_, tDeintUb_[b1], tDeintUb_[b2 + cTotal_], static_cast<uint32_t>(cTotal_));
        Add(tsumCUb_, tsumCUb_, tDeintUb_[b3 + 2 * cTotal_], static_cast<uint32_t>(cTotal_));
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

    // ── e_j 相位掩码构造（opt1-C3，ctor 一次性）：e_j[3k+κ] = (κ==j) ? 1.0f : 0.0f ──
    // 纯 S SetValue（9C S-op 摊销全 task 生命周期，BuildEj 同型 dot_prod_with_idx_grad.cpp:193 先例）；
    // 与首个 V 消费点之间由 ctor 尾 PipeBarrier<PIPE_ALL> 收尾（BuildGatherMask 同型，
    // attention_step1_v2.cpp:119 先例）。
    __aicore__ inline void BuildEj() {
        for (uint64_t t = 0; t < cTable_; ++t) {
            uint64_t phase = t % 3;
            ej0Ub_.SetValue(t, phase == 0 ? 1.0f : 0.0f);
            ej1Ub_.SetValue(t, phase == 1 ? 1.0f : 0.0f);
            ej2Ub_.SetValue(t, phase == 2 ? 1.0f : 0.0f);
        }
        PipeBarrier<PIPE_ALL>(); // S(SetValue) → V(后续 Mul 掩码读) 收尾（构造期一次性）
    }

    // ── tsum 三路提取（S 标量基线，同 fwd；OPT-R1 GatherMask 替换点）──
    __aicore__ inline void ExtractTsum(const LocalTensor<float> &tblUb) {
        PipeBarrier<PIPE_ALL>(); // (b')：V 写（上一 m tsumCUb_ Add）→ S 写（tsumCUb_ tsum 提取）——跨 m 同 buffer 复用对称守卫（与 prod/wUb (b') 同型）
        for (uint64_t k = 0; k < cTotal_; ++k) {
            float t0 = tblUb.GetValue(k * 3);
            float t1 = tblUb.GetValue(cTable_ + k * 3 + 1);
            float t2 = tblUb.GetValue(2 * cTable_ + k * 3 + 2);
            tsumCUb_.SetValue(k, t0 + t1 + t2);
        }
    }

    // ── grad_table W_j 构造（opt1-C3 向量化；基线标量 BuildW 见 git 历史）──
    // wUb_j[3k+κ] = prod[k]·(κ==j)：BroadCast 放置型零扩展（prod→(C,3) 交错三份，
    // dstS={C,3}/srcS={C,1}，qRep[3c+k]=q[c] 同款 dot_prod_with_idx_grad.cpp:339/
    // bev_pool_v3_grad.cpp:260 上板先例）+ e_j 掩码 Mul。全 V 零 S-op（基线 4C S-op/m）。
    // 调用前置：prod Muls（V）之后同管线顺序消费，无需跨管线屏障（(b') S 读已随向量化消除）。
    __aicore__ inline void BuildWVec() {
        uint32_t dstS[2] = {static_cast<uint32_t>(cTotal_), 3};
        uint32_t srcS[2] = {static_cast<uint32_t>(cTotal_), 1};
        BroadCast<float, 2, 1>(wUb_, prodUb_, dstS, srcS);
        Mul(wUb_, wUb_, ej0Ub_, static_cast<uint32_t>(cTable_));
        BroadCast<float, 2, 1>(wUb_[cTable_], prodUb_, dstS, srcS);
        Mul(wUb_[cTable_], wUb_[cTable_], ej1Ub_, static_cast<uint32_t>(cTable_));
        BroadCast<float, 2, 1>(wUb_[2 * cTable_], prodUb_, dstS, srcS);
        Mul(wUb_[2 * cTable_], wUb_[2 * cTable_], ej2Ub_, static_cast<uint32_t>(cTable_));
    }

    // 单 m 处理：grad_attn 归约（位确定直写攒批）+ grad_v/grad_table 原子散射
    __aicore__ inline void ProcessEdge(uint64_t j, uint64_t mLocal) {
        if (resident_) {
            // (b'')：上 m MTE3 原子读（prod/wUb）→ 本 m V 重写（tsumCUb_/prod/wUb/gAttn）跨 m WAR 守卫
            // ——fallback 由 ExtractTsum 内 (b') 承担的排空职责在 resident 下的等价替位（V 提取后
            // 原屏障点消失，UB 跨迭代复用全量扫描唯一新增守卫点）
            PipeBarrier<PIPE_ALL>();
        }
        int64_t vIdx = static_cast<int64_t>(idx1Ub_.GetValue(j)); // UB 标量读
        int64_t r1 = static_cast<int64_t>(relUb_.GetValue(j * 3));
        int64_t r2 = static_cast<int64_t>(relUb_.GetValue(j * 3 + 1));
        int64_t r3 = static_cast<int64_t>(relUb_.GetValue(j * 3 + 2));

        LocalTensor<float> tblUb; // fallback 路径表块槽（resident 路径不触碰；声明提前保作用域，基线 Free 时序不变）
        if (resident_) { // opt2-D1：tsum 走常驻槽 2 条 V Add；无逐 m 表 MTE2、无 (b)/(b') 屏障
            ExtractTsumResident(r1, r2, r3);
        } else {
            // 表块三路载入（跨 m 双缓冲流水，TQue）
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
            PipeBarrier<PIPE_ALL>(); // (b)：S 写（tsum）→ V 读
        } // opt2-D1 resident/fallback 分支闭合（两路径守卫与累加面逐字一致）

        // v 行载入（opt2-D3 缓存；dot 含 v 项，v 行载入不可省）
        LocalTensor<float> vUb = LoadVRowCached(vIdx);

        // grad_attn 归约（D3-2，位确定）：dot = Σ_i go_i·(tsum_i + v_i)，⛔ 无 attn 因子（注 7）；
        // WholeReduceSum fp32 单 repeat count=hdim∈{16,32}；结果槽即 dot(m,hh)，
        // 8-float 窗口重叠区由后续 WRS 依序覆盖（+8 slack 吸收末槽越界，注 5）
        for (uint64_t hh = 0; hh < hHead_; ++hh) {
            uint32_t off = static_cast<uint32_t>(hh * hDim_);
            Add(tsumVUb_[off], tsumCUb_[off], vUb[off], static_cast<uint32_t>(hDim_)); // v 项合并
            // tsum_pd 复用 tsum_v 槽；in-place Mul dst==src1 与 v1 Add in-place 同型
            Mul(tsumVUb_[off], tsumVUb_[off], goRowUb_[off], static_cast<uint32_t>(hDim_)); // go·(tsum+v)
            WholeReduceSum(gAttnUb_[mLocal * hHead_ + hh], tsumVUb_[off], static_cast<int32_t>(hDim_), 1, 1, 1, 8);
        }

        // prod 构建（grad_v/grad_table 共用源，opt2-D2 向量化）：prod[k] = aexp[j*C+k]·go[k]
        // （基线 per-hh Muls(prod[off], goRow[off], a, hdim)×h + attn GetValue×h → 1 条 C 宽 Mul
        // 全 V 零 S；aexp[j*C+hh*hdim+i] = attn[c0+j,hh] 纯放置，乘法交换律 IEEE bitwise = 基线）
        Mul(prodUb_, aexpUb_[j * cTotal_], goRowUb_, static_cast<uint32_t>(cTotal_));
        BuildWVec(); // opt1-C3：全 V（BroadCast×3 + ej Mul×3），基线 (b') 屏障 + Duplicate 零填充随 S 读消除

        // opt2-D4：grad_table 等行预合并（V 域，置于既有 (c) 之前零新增屏障）：r 相等路径 wUb 段
        // 先加和，原子事务 3→1（全等）/3→2（对等）；逐 lane 加数多重集不变（junk lane=±0，
        // x+±0=x bitwise），GM 端核内 m 升序实加序列不变（n≤8 单核 bitwise 域保持）
        if (r1 == r2 && r2 == r3) {
            Add(wUb_, wUb_, wUb_[cTable_], static_cast<uint32_t>(cTable_));
            Add(wUb_, wUb_, wUb_[2 * cTable_], static_cast<uint32_t>(cTable_));
        } else if (r1 == r2) {
            Add(wUb_, wUb_, wUb_[cTable_], static_cast<uint32_t>(cTable_));
        } else if (r1 == r3) {
            Add(wUb_, wUb_, wUb_[2 * cTable_], static_cast<uint32_t>(cTable_));
        } else if (r2 == r3) {
            Add(wUb_[cTable_], wUb_[cTable_], wUb_[2 * cTable_], static_cast<uint32_t>(cTable_));
        }
        PipeBarrier<PIPE_ALL>(); // (c)：V 写（wUb/prod/gAttn WRS）→ MTE3 出向（v1 grad L456 同型）

        // 原子散射出向（SetAtomicAdd 成对最小作用域，D3-3/4；grad_attn 直写绝不进入本作用域）
        SetAtomicAdd<float>();
        DataCopyPad(gradVGm_[vIdx * static_cast<int64_t>(cTotal_)], prodUb_,
            {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}); // grad_v 单块 C 宽原子
        if (r1 == r2 && r2 == r3) {
            DataCopyPad(gradTableGm_[r1 * static_cast<int64_t>(cTable_)], wUb_,
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // opt2-D4：三路合一（j=0/1/2 等行）
        } else if (r1 == r2) {
            DataCopyPad(gradTableGm_[r1 * static_cast<int64_t>(cTable_)], wUb_,
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // opt2-D4：j=0+1 合一（r1==r2）
            DataCopyPad(gradTableGm_[r3 * static_cast<int64_t>(cTable_)], wUb_[2 * cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=2（r3）
        } else if (r1 == r3) {
            DataCopyPad(gradTableGm_[r1 * static_cast<int64_t>(cTable_)], wUb_,
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // opt2-D4：j=0+2 合一（r1==r3）
            DataCopyPad(gradTableGm_[r2 * static_cast<int64_t>(cTable_)], wUb_[cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=1（r2）
        } else if (r2 == r3) {
            DataCopyPad(gradTableGm_[r1 * static_cast<int64_t>(cTable_)], wUb_,
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=0（r1）
            DataCopyPad(gradTableGm_[r2 * static_cast<int64_t>(cTable_)], wUb_[cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // opt2-D4：j=1+2 合一（r2==r3）
        } else {
            DataCopyPad(gradTableGm_[r1 * static_cast<int64_t>(cTable_)], wUb_,
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=0（r1）——dst=输出梯度表
            DataCopyPad(gradTableGm_[r2 * static_cast<int64_t>(cTable_)], wUb_[cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=1（r2）
            DataCopyPad(gradTableGm_[r3 * static_cast<int64_t>(cTable_)], wUb_[2 * cTable_],
                {1, static_cast<uint32_t>(cTable_ * sizeof(float)), 0, 0, 0}); // j=2（r3）
        }
        SetAtomicNone();

        if (!resident_) {
            tblQue_.FreeTensor(tblUb); // fallback 路径槽归还（resident 路径无 tblUb；作用域说明见上）
        }
        // vUb 由 opt2-D3 缓存持有（LoadVRowCached），chunk 末 ReleaseVRow 统一归还
    }

    // 段内 chunk 处理：规则流块载 + chunk 级 aexp 展开（opt2-D2）+ 逐 m ProcessEdge + gAttn 攒批直写
    __aicore__ inline void ProcessChunk(int64_t c0, uint64_t mCnt) {
        DataCopyPad(attnUb_, attnGm_[c0 * static_cast<int64_t>(hHead_)],
            {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0}, {});
        DataCopyPad(idx1Ub_, index1Gm_[c0], {1, static_cast<uint32_t>(mCnt * sizeof(int32_t)), 0, 0, 0}, {});
        DataCopyPad(relUb_, relIdxGm_[c0 * 3], {1, static_cast<uint32_t>(mCnt * 3 * sizeof(int32_t)), 0, 0, 0}, {});
        PipeBarrier<PIPE_ALL>(); // (a)（同时排空上一 chunk 的 gAttn MTE3 直写与 aexp V 读，槽复用安全）
        // opt2-D2：aexp[j*C + hh*hdim+i] = attn[c0+j, hh]（每 chunk 1 次 BroadCast 摊销；src=attnUb_
        // 基址 32B 对齐、dst 行宽 hdim*4B 对齐——BuildWVec 同型 LastDim 放置；纯放置值 bitwise = GM attn）
        uint32_t aexpDst[2] = {static_cast<uint32_t>(mCnt * hHead_), static_cast<uint32_t>(hDim_)};
        uint32_t aexpSrc[2] = {static_cast<uint32_t>(mCnt * hHead_), 1};
        BroadCast<float, 2, 1>(aexpUb_, attnUb_, aexpDst, aexpSrc);
        for (uint64_t j = 0; j < mCnt; ++j) {
            ProcessEdge(j, j);
        }
        ReleaseVRow(); // opt2-D3：chunk 末归还 v 缓存槽（下 chunk 首 vIdx 重建）
        // grad_attn chunk 攒批直写（位确定，D3-2；(m,h) 行连续块 ✓ task=q 红利）；
        // gAttnUb_ 每 chunk 起点无需清零（chunk 内每 (m_local,hh) 槽被 WRS 依序写满）
        PipeBarrier<PIPE_ALL>(); // (c)：V（WholeReduceSum）写 gAttn → MTE3 直写（v1 grad L456 先例）
        DataCopyPad(gradAttnGm_[c0 * static_cast<int64_t>(hHead_)], gAttnUb_,
            {1, static_cast<uint32_t>(mCnt * hHead_ * sizeof(float)), 0, 0, 0});
    }

  public:
    __aicore__ inline void Process() {
        // offsets 块载（taskLen+1 个 int32）
        uint64_t taskLen = taskEndIdx_ - taskStartIdx_;
        DataCopyPad(offsUb_, offsGm_[static_cast<int64_t>(taskStartIdx_)],
            {1, static_cast<uint32_t>((taskLen + 1) * sizeof(int32_t)), 0, 0, 0}, {});
        PipeBarrier<PIPE_ALL>(); // (a)
        for (uint64_t q = taskStartIdx_; q < taskEndIdx_; ++q) {
            int64_t segStart = static_cast<int64_t>(offsUb_.GetValue(q - taskStartIdx_));
            int64_t segEnd = static_cast<int64_t>(offsUb_.GetValue(q - taskStartIdx_ + 1));
            // grad_out 行整段共享，每 task 载一次
            DataCopyPad(goRowUb_, gradOutGm_[static_cast<int64_t>(q) * static_cast<int64_t>(cTotal_)],
                {1, static_cast<uint32_t>(cTotal_ * sizeof(float)), 0, 0, 0}, {});
            PipeBarrier<PIPE_ALL>(); // (a)
            if (segStart < segEnd) { // 空 m 段守卫（唯一外层；空段 → grad_attn 段行不写（桥接预零兜底）、
                                     // 无散射）
                for (int64_t c0 = segStart; c0 < segEnd; c0 += static_cast<int64_t>(mChunk_)) {
                    uint64_t mCnt = static_cast<uint64_t>(segEnd - c0);
                    if (mCnt > mChunk_) {
                        mCnt = mChunk_; // chunk 尾块截断
                    }
                    ProcessChunk(c0, mCnt);
                }
            }
        }
    }

    private:
    TPipe *pipe_;
    int32_t blkIdx_;
    GlobalTensor<float> gradOutGm_, attnGm_, vGm_, tableGm_, gradAttnGm_, gradVGm_, gradTableGm_;
    GlobalTensor<int32_t> offsGm_, index1Gm_, relIdxGm_;
    GlobalTensor<float> wsTblGm_;        // opt3-E1：workspace 反交错表区（用户区偏移 0）
    GlobalTensor<int32_t> wsSyncGm_;     // opt3-E1：workspace sync 槽区（用户区偏移 syncOffset_）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> tblQue_; // 三路表块跨 m 双缓冲（fallback 路径专用）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> vQue_;   // v 行跨 m 双缓冲（槽借予 opt2-D3 缓存持有）
    TBuf<TPosition::VECCALC> offsBuf_, gAttnBuf_, goRowBuf_, prodBuf_, tsumCBuf_, tsumVBuf_, wBuf_, ej0Buf_,
        ej1Buf_, ej2Buf_, attnBuf_, idx1Buf_, relBuf_, aexpBuf_, residBuf_, residScratchBuf_;
    TBuf<TPosition::VECCALC> syncBuf_, tagBuf_; // opt3-E1：poll 块载槽 + tag 写槽（仅 tblShare 分配）
    LocalTensor<int32_t> offsUb_, idx1Ub_, relUb_;
    LocalTensor<float> gAttnUb_, goRowUb_, prodUb_, tsumCUb_, tsumVUb_, wUb_, ej0Ub_, ej1Ub_, ej2Ub_, attnUb_,
        aexpUb_, tDeintUb_, residScratchUb_, vHeldUb_;
    uint64_t taskStartIdx_, taskEndIdx_;
    uint64_t mTotal_, hHead_, hDim_, cTotal_, tableL_, mChunk_, cTable_; // mTotal_/tableL_：容量冗余字段
    uint64_t avgTaskNum_, usedCoreNum_, offsBytes_;
    uint64_t resident_;      // opt2-D1：常驻反交错表模式（host 决策写入 TilingData，均匀分支）
    uint64_t tblShare_;      // opt3-E1：workspace 共享反交错表模式（镜像 resident_ 形态，均匀分支）
    uint64_t syncOffset_;    // opt3-E1：workspace 用户区内 sync 槽区字节偏移
    int32_t syncTag_;        // opt3-E1：本轮 barrier 单调 tag（grad host 独立 g_tagSeq，int32 槽承载）
    TEventID mte2SEvtID_, smte3EvtID_; // opt3-E1：屏障事件对（fps InitEvent 同款 FetchEventID）
    int64_t vCachedIdx_;     // opt2-D3：v 行缓存命中键（-1 = 空）
    bool vHeld_;             // opt2-D3：缓存槽在持标志
};

extern "C" __global__ __aicore__ void attention_step2_with_rel_pos_value_v2_grad(GM_ADDR grad_out, GM_ADDR attn,
    GM_ADDR v, GM_ADDR index0_offsets, GM_ADDR index1, GM_ADDR table, GM_ADDR rel_idx, GM_ADDR grad_attn,
    GM_ADDR grad_v, GM_ADDR grad_table, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    AttentionStep2WithRelPosValueV2GradKernel kernel(&pipe, grad_out, attn, v, index0_offsets, index1, table, rel_idx,
        grad_attn, grad_v, grad_table, workspace, tilingData);
    kernel.Process();
}
