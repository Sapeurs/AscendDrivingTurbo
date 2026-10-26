/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * KnnQueryAndGroup AscendC kernel (Vector/AIV_ONLY, template<WITH_XYZ> 双实例, 单文件单入口).
 * 语义基准: 参考实现复合 knn_query_and_group。
 * - 单 OpDef 融合: KNN 段 + 分组段单 kernel——每查询点算完 top-k 立即 gather, idx 中间量不落 GM
 *   （仅最终输出写一次）; dist2 不输出（复合语义丢弃, 省 m×nsample×4B GM 写）
 * - KNN 段底本: kernels/knn_query/op_kernel/knn_query.cpp（位级等价论证仓内在案）:
 *   门控扫描（候选首元定位）+ hold-and-sink Reheap + 堆根寄存器化 + 查询点段批量预取;
 *   d2 = Sub→Mul→Add 逐 op 对应源码公式（无 FMA, 位级对拍基础）; 平距相等严格 < 不替换
 *   （tie-break=小索引保留）; 未满槽位哨兵 idx=-1/dist2=1e10, heap_sort 升序沉行尾（v1 语义）
 * - 分组段底本: kernels/grouping/op_kernel/grouping.cpp ProcessTile 结构, idx 源从 GM tile 换为
 *   UB bestIdxF 段（免 GM idx 读——融合收益）; 无效行（j<0 ∨ j>=n 双侧覆盖）分支置零
 *   （≡ mask 乘语义且规避 sign(idx+1) 对 idx<=-2 反号缺陷）; 相对坐标 = 邻居 − 中心, 坐标前特征后
 * - 融合衔接核心新机制 bestCoords[128][XYZ_UB_ROW] UB 缓存: 入堆时同步缓存邻居坐标三元组
 *   （xyz chunk 槽尚在 UB, 零额外 GM 访问）, Reheap/HeapSort 交换堆数组时同步交换坐标;
 *   分组段零坐标 GM 访问——消解 KNN (3,n) 平面布局与分组 (n,3) 行 gather 的布局冲突
 * - GM 数据访问一律 DataCopyPad（GM→UB 4 参 / UB→GM 3 参）, 禁 GlobalTensor 标量访问;
 *   GetValue/SetValue 仅作用于 UB LocalTensor
 * - V 指令 count 恒 >=8: Duplicate=128 / 距离链=CHUNK(2048) / Compare-Select=CHUNK /
 *   ReduceMin=SCAN_BLOCK(32) / Cast=AlignUp8(nsample) / 分支置零=cAlign / Sub(相对坐标)=8
 * - 同步: 主数据流 TQue<VECIN/VECOUT,2> 双缓冲（xyz/feat 队列）, bounds/qBuf/heap/
 *   bestCoords 只读或单生产者走 TBuf + MTE2_S 事件; 跨管线过渡显式 PipeBarrier<PIPE_ALL>;
 *   xyzQue.FreeTensor 后移至 S 扫描结束之后（hazard: 入堆读 xyzUb 坐标, DB=2 下防 MTE2 重载竞态;
 *   代价 = 该队列流水深度 -1, 收益 = 零 GM 坐标访问）; 无裸 AllocTensor 循环（全 TQue 配对）
 * - MTE 搬运 UB 侧地址 32B 对齐: qBuf/heapBuf/featQue/coordBuf 各槽 8 元素步进
 */
#include "kernel_operator.h"
using namespace AscendC;

// 多版本 CANN 兼容（统一 CANN_VERSION_MAJOR 判断模式）：
// CANN_VERSION_MAJOR 未定义或 < 9 时无 Compares 接口，用 CompareScalar（Level 2，
// 5 参数签名完全一致）宏替代，调用点统一只写 Compares，不直接调用 CompareScalar；
// CANN >= 9 直接使用原生 Compares。
#if !defined(CANN_VERSION_MAJOR) || (CANN_VERSION_MAJOR < 9)
#define Compares(dst, src, scalar, mode, count) CompareScalar(dst, src, scalar, mode, count)
#else
// CANN >= 9：原生 Compares，无需处理
#endif

namespace {
constexpr uint32_t CHUNK = 2048;        // KNN 单 chunk 向量宽度（2 的幂, >=8 满足向量 count 下限）
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t HEAP_FLOATS = 128;   // 堆容量 = nsample 上限（与 nsample 无关恒满配, 修复源码栈数组越界）
constexpr uint32_t OFF_SLOT_INTS = 512; // offBuf 单 slot int32 容量（host 已校验 b ≤ 512）
constexpr float SENTINEL_DIST = 1e10f;  // 未满位距离哨兵（源码 1e10, fp32 精确可表示）
constexpr float SENTINEL_IDX = -1.0f;   // 未满位索引哨兵（float 跟踪, cast 后 = -1）
constexpr uint32_t SCAN_BLOCK = 32;     // 门控子块宽度 = ReduceMin count（2048%32==0, count=32>=8）
constexpr float NO_CAND = 1.0e9f;       // 无候选标记（> chunk 内最大 lane 2047, 与哨兵/NaN 域隔离）
constexpr uint32_t GATE_STRIDE = 8;     // 门控结果槽距（32B 对齐, 防 reduce 多值写越槽）
constexpr uint32_t Q_SEG = 512;         // 查询点坐标段宽（qBuf 3×512×4=6KB 固定, 512%8==0 32B 对齐）
constexpr uint32_t XYZ_UB_ROW = 8;      // 坐标行 UB 槽宽（8 float = 32B 对齐, Sub count=8）
constexpr uint32_t XYZ_DIM = 3;         // 坐标维（相对坐标 3 通道在前）
constexpr uint32_t TILE_ROWS_CACHE = 128; // jCache 栈缓存容量（host tiling 保证 tileRows ≤ 8 ≤ 此上限）
// heapBuf/coordBuf 槽布局（⛔ MTE/UB 标量访问 32B 对齐: 各槽按 8 元素步进）
constexpr uint32_t HEAP_DIST_SLOT = 0;  // heapBuf: bestDist float[128]
constexpr uint32_t HEAP_IDX_SLOT = 128; // heapBuf: bestIdxF float[128]
constexpr uint32_t OUT_IDX_SLOT = 0;    // outBuf: idx 行 int32
} // namespace

template <bool WITH_XYZ> class KnnQueryAndGroupKernel {
  public:
    __aicore__ inline KnnQueryAndGroupKernel() = delete;

    __aicore__ inline ~KnnQueryAndGroupKernel() = default;

    __aicore__ inline KnnQueryAndGroupKernel(TPipe *pipe, GM_ADDR feat, GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR offset,
        GM_ADDR newOffset, GM_ADDR groupedFeat, GM_ADDR idx, const KnnQueryAndGroupTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        mTotal_ = tiling.mTotal;
        nTotal_ = tiling.nTotal;
        mPerCore_ = tiling.mPerCore;
        batchNum_ = tiling.batchNum;
        nsample_ = static_cast<uint32_t>(tiling.nsample);
        c_ = tiling.c;
        cAlign_ = tiling.cAlign;
        cPrime_ = tiling.cPrime;
        tileRows_ = tiling.tileRows;
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
        xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xyz));
        newXyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(newXyz));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offset));
        newOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(newOffset));
        groupedFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(groupedFeat));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        InitBuffer();
        InitEvent();
    }

    __aicore__ inline void Process() {
        LoadBounds();
        InitLaneIdx();
        // 分核区间 [blkIdx×mPerCore, min((blkIdx+1)×mPerCore, m)), 末核自然截断（mTail 冗余互证）
        uint64_t coreStart = static_cast<uint64_t>(blkIdx_) * mPerCore_;
        if (coreStart > mTotal_) {
            coreStart = mTotal_;
        }
        uint64_t coreEnd = coreStart + mPerCore_;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_;
        }
        // 查询点坐标按段批量预取（Q_SEG 点/段, 段内一次事件守卫, 点循环内零 DMA/零事件——knn_query M5 先例）
        for (uint64_t segStart = coreStart; segStart < coreEnd; segStart += Q_SEG) {
            uint64_t segCnt = coreEnd - segStart;
            segCnt = segCnt > Q_SEG ? Q_SEG : segCnt;
            LoadQuerySegs(segStart, segCnt);
            for (uint64_t pt = segStart; pt < segStart + segCnt; ++pt) {
                ProcessPoint(pt, pt - segStart);
            }
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(offBuf_, OFF_SLOT_INTS * 2 * sizeof(int32_t));      // 4KB: offset/new_offset 双 slot
        pipe_->InitBuffer(qBuf_, 3 * Q_SEG * sizeof(float));                  // 6KB: 查询点坐标段
        pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER, 3 * CHUNK * sizeof(float)); // 48KB: chunk 源点分量数组
        pipe_->InitBuffer(d2Buf_, CHUNK * sizeof(float));                     // 8KB: 距离向量
        pipe_->InitBuffer(wBuf_, CHUNK * sizeof(float));                      // 8KB: 分量平方 scratch
        pipe_->InitBuffer(laneBuf_, CHUNK * sizeof(float));                   // 8KB: lane 序（CreateVecIndex 一次生成）
        pipe_->InitBuffer(maskBuf_, CHUNK * sizeof(uint8_t));                 // 2KB: 尾块掩码
        pipe_->InitBuffer(heapBuf_, 2 * HEAP_FLOATS * sizeof(float));         // 1KB: bestDist+bestIdxF
        pipe_->InitBuffer(coordBuf_, HEAP_FLOATS * XYZ_UB_ROW * sizeof(float)); // 4KB: bestCoords[128][8] 坐标缓存
        pipe_->InitBuffer(outQue_, DOUBLE_BUFFER, HEAP_FLOATS * sizeof(float)); // 1KB: idx 行 staging（双缓冲）
        pipe_->InitBuffer(gateBuf_, (CHUNK / SCAN_BLOCK) * GATE_STRIDE * sizeof(float)); // 2KB: 首候选 lane 槽
        pipe_->InitBuffer(redTmpBuf_, CHUNK * sizeof(float));                 // 8KB: ReduceMin L2 共享临时缓冲
        pipe_->InitBuffer(featQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * cAlign_ * sizeof(float));
        if (WITH_XYZ) {
            pipe_->InitBuffer(gxyzQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * XYZ_UB_ROW * sizeof(float));
            pipe_->InitBuffer(qSlotBuf_, XYZ_UB_ROW * sizeof(float)); // 中心坐标 32B 槽
        }
    }

    __aicore__ inline void InitEvent() {
        mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S);
    }

    // 一次性载入 batch 边界（TBuf + MTE2_S 事件守卫, 载入一次全程只读）
    __aicore__ inline void LoadBounds() {
        auto offUb = offBuf_.Get<int32_t>();
        DataCopyPad(offUb[0], offsetGm_[0], {1, static_cast<uint32_t>(batchNum_ * sizeof(int32_t)), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(offUb[OFF_SLOT_INTS], newOffsetGm_[0],
            {1, static_cast<uint32_t>(batchNum_ * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    __aicore__ inline void InitLaneIdx() {
        auto lane = laneBuf_.Get<float>();
        // 0..2047 float 整数精确（<2^24）, 尾块掩码比较基准
        CreateVecIndex(lane, 0.0f, CHUNK);
    }

    // 查询点三坐标段载入（(3, m) 转置布局各分量 1D 连续段; 段宽 Q_SEG 固定 ⇒ qBuf 恒 6KB）
    __aicore__ inline void LoadQuerySegs(uint64_t segStart, uint64_t cnt) {
        auto q = qBuf_.Get<float>();
        DataCopyPad(q[0], newXyzGm_[segStart], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG], newXyzGm_[mTotal_ + segStart], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG * 2], newXyzGm_[mTotal_ * 2 + segStart],
            {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    __aicore__ inline void ProcessPoint(uint64_t pt, uint64_t local) {
        auto offUb = offBuf_.Get<int32_t>();
        // batch 边界 UB 线性扫描（与源码 get_bt_idx 同构; 有界扫描, pt 越界契约破坏时整行哨兵不越界读）
        uint32_t bt = 0;
        while (bt < batchNum_ && pt >= static_cast<uint64_t>(offUb.GetValue(OFF_SLOT_INTS + bt))) {
            ++bt;
        }
        int32_t start = 0;
        int32_t end = 0;
        if (bt < batchNum_) {
            start = bt == 0 ? 0 : offUb.GetValue(bt - 1);
            end = offUb.GetValue(bt);
        }

        auto heap = heapBuf_.Get<float>();
        auto bestDist = heap[HEAP_DIST_SLOT];
        auto bestIdxF = heap[HEAP_IDX_SLOT];
        // 堆重置（V 置位 count=128 >=8）; 未满位哨兵 idx=-1/dist2=1e10（v1 语义）;
        // bestCoords 无需初始化（未满槽位 idx=-1 行不消费坐标）
        Duplicate(bestDist, SENTINEL_DIST, HEAP_FLOATS);
        Duplicate(bestIdxF, SENTINEL_IDX, HEAP_FLOATS);
        heapMax_ = SENTINEL_DIST; // 堆根寄存器镜像 bestDist.GetValue(0), 插入下沉后刷新
        // 坐标已由 LoadQuerySegs 按段驻留 UB, 点内仅 3 次 UB 标量读
        auto q = qBuf_.Get<float>();
        qx_ = q.GetValue(local);
        qy_ = q.GetValue(Q_SEG + local);
        qz_ = q.GetValue(Q_SEG * 2 + local);
        if (WITH_XYZ) {
            auto qSlot = qSlotBuf_.Get<float>();
            qSlot.SetValue(0, qx_); // 中心坐标 32B 槽（lane3-7 无效, 相对坐标仅前 3 通道写出）
            qSlot.SetValue(1, qy_);
            qSlot.SetValue(2, qz_);
        }
        for (int32_t chunkBase = start; chunkBase < end; chunkBase += static_cast<int32_t>(CHUNK)) {
            int32_t valid = end - chunkBase;
            valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
            ProcessChunk(chunkBase, valid, bestDist, bestIdxF);
        }
        HeapSort(bestDist, bestIdxF);
        PipeBarrier<PIPE_ALL>(); // S→V: 堆标量写完成后 Cast/gather 才读堆
        auto out = outQue_.AllocTensor<float>();
        Cast(out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(), bestIdxF, RoundMode::CAST_TRUNC, AlignUp8(nsample_));
        outQue_.EnQue(out);
        out = outQue_.DeQue<float>(); // V→MTE3 序守卫
        DataCopyPad(idxGm_[pt * nsample_], out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(),
            {1, static_cast<uint32_t>(nsample_ * sizeof(int32_t)), 0, 0, 0}); // idx 仅此一次落 GM（融合定义）
        outQue_.FreeTensor(out);
        GroupRows(pt); // 分组段: 每查询点 KNN 完成后立即执行（idx 源 = UB bestIdxF 段）
    }

    // KNN 单 chunk: GM(xyz 三分量) → UB → 距离批量计算 + 尾块哨兵化 → 门控 → S 管线扫描维护大根堆
    //（含 bestCoords 同步缓存——入堆时 xyz chunk 槽尚在 UB, 零额外 GM 访问）
    __aicore__ inline void ProcessChunk(int32_t chunkBase, int32_t valid, LocalTensor<float> &bestDist,
        LocalTensor<float> &bestIdxF) {
        auto dUb = d2Buf_.Get<float>();
        auto wUb = wBuf_.Get<float>();

        // MTE2: 三坐标分量数组各 1D 连续搬运（(3, n) 转置布局, knn_query 先例同款;
        // 对照 knn 源码 (n,3) 行主布局需 UB 内 stride-3 重排, 本机无实证机制故取转置）
        LocalTensor<float> xyzUb = xyzQue_.AllocTensor<float>();
        DataCopyPad(xyzUb[0], xyzGm_[chunkBase], {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK], xyzGm_[nTotal_ + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK * 2], xyzGm_[nTotal_ * 2 + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        xyzQue_.EnQue(xyzUb);
        xyzUb = xyzQue_.DeQue<float>(); // MTE2→V 序守卫

        // V: d2 = dx*dx + dy*dy + dz*dz（与源码同序同精度, 无 FMA）
        LocalTensor<float> xSeg = xyzUb[0];
        LocalTensor<float> ySeg = xyzUb[CHUNK];
        LocalTensor<float> zSeg = xyzUb[CHUNK * 2];
        Duplicate(dUb, qx_, CHUNK);
        Sub(dUb, xSeg, dUb, CHUNK);
        Mul(dUb, dUb, dUb, CHUNK);
        Duplicate(wUb, qy_, CHUNK);
        Sub(wUb, ySeg, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK);
        Duplicate(wUb, qz_, CHUNK);
        Sub(wUb, zSeg, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK);

        // 尾块哨兵化: lane >= valid 的 padding 整块置 1e10, 严格 < 永不入堆; 满块跳过 Compare+Select
        if (valid < static_cast<int32_t>(CHUNK)) {
            auto lane = laneBuf_.Get<float>();
            auto maskUb = maskBuf_.Get<uint8_t>();
            Compares(maskUb, lane, static_cast<float>(valid), CMPMODE::LT, CHUNK);
            Select(dUb, maskUb, dUb, SENTINEL_DIST, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
        }

        // 候选首元定位门控（knn_query iter3 M6 底本）: 以 chunk 入口堆根为基准全 chunk Compare+Select,
        // 每 SCAN_BLOCK 子块 ReduceMin 取首候选 lane; 空堆/未满堆（root==哨兵）退化分支全量直扫
        float heapMax0 = heapMax_; // chunk 入口堆根快照（S 循环未跑, 此即入口值）
        bool gated = heapMax0 < SENTINEL_DIST; // 堆已满 ⇔ root < 1e10
        if (gated) {
            auto lane = laneBuf_.Get<float>();
            auto maskUb = maskBuf_.Get<uint8_t>();
            Compares(maskUb, dUb, heapMax0, CMPMODE::LT, CHUNK); // mask=候选（padding 哨兵恒非候选）
            Select(wUb, maskUb, lane, NO_CAND, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
            auto gate = gateBuf_.Get<float>();
            auto redTmp = redTmpBuf_.Get<float>();
            for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                ReduceMin<float>(gate[sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE], wUb[sub], redTmp,
                    static_cast<int32_t>(SCAN_BLOCK));
            }
        }

        PipeBarrier<PIPE_ALL>(); // V→S: 距离(+候选首元定位)算完才能标量读

        // S 管线候选扫描: 仅对"有候选"子块从首候选 lane 起逐点扫描插入（底本等价性论证在案）;
        // 插入时同步缓存邻居坐标三元组（bestCoords 机制, xyzUb 槽尚在 UB）
        auto bestCoords = coordBuf_.Get<float>();
        if (gated) {
            auto gate = gateBuf_.Get<float>();
            for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                float first = gate.GetValue(sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE);
                if (first < NO_CAND) {
                    int32_t subEnd = sub + static_cast<int32_t>(SCAN_BLOCK);
                    if (subEnd > valid) {
                        subEnd = valid;
                    }
                    for (int32_t i = static_cast<int32_t>(first); i < subEnd; ++i) {
                        float d2 = dUb.GetValue(i);
                        if (d2 < heapMax_) {
                            bestDist.SetValue(0, d2);
                            bestIdxF.SetValue(0, static_cast<float>(chunkBase + i));
                            if constexpr (WITH_XYZ) {
                                bestCoords.SetValue(0, xyzUb.GetValue(i));
                                bestCoords.SetValue(1, xyzUb.GetValue(CHUNK + i));
                                bestCoords.SetValue(2, xyzUb.GetValue(2 * CHUNK + i));
                            }
                            Reheap(bestDist, bestIdxF, static_cast<int32_t>(nsample_));
                            heapMax_ = bestDist.GetValue(0);
                        }
                    }
                }
            }
        } else {
            // 空堆/未满堆全量直扫（入口 heapMax0=1e10 期首 k 元素全插入, 此后逐点动态判定）
            for (int32_t i = 0; i < valid; ++i) {
                float d2 = dUb.GetValue(i);
                if (d2 < heapMax_) {
                    bestDist.SetValue(0, d2);
                    bestIdxF.SetValue(0, static_cast<float>(chunkBase + i));
                    if constexpr (WITH_XYZ) {
                        bestCoords.SetValue(0, xyzUb.GetValue(i));
                        bestCoords.SetValue(1, xyzUb.GetValue(CHUNK + i));
                        bestCoords.SetValue(2, xyzUb.GetValue(2 * CHUNK + i));
                    }
                    Reheap(bestDist, bestIdxF, static_cast<int32_t>(nsample_));
                    heapMax_ = bestDist.GetValue(0);
                }
            }
        }
        PipeBarrier<PIPE_ALL>(); // S→V: 标量读写完成后下一 chunk 的 V 才能复用 d2Buf
        // d.6 hazard: FreeTensor 后移至 S 扫描结束之后——入堆读 xyzUb 坐标, 防双缓冲 MTE2 重载竞态
        //（底本在哨兵化后即 free, 本设计代价 = 该队列流水深度 -1, 收益 = 零 GM 坐标访问）
        xyzQue_.FreeTensor(xyzUb);
    }

    // 大根堆下沉（hold-and-sink, knn_query iter2 M4 底本; 堆数组交换处坐标三元组同步移动——
    // bestCoords 缓存机制的关键审查项: dist/idx/coord 三者交换同步）
    __aicore__ inline void Reheap(LocalTensor<float> &dist, LocalTensor<float> &idxF, int32_t k) {
        float holdD = dist.GetValue(0);
        float holdI = idxF.GetValue(0);
        float holdX = 0.0f;
        float holdY = 0.0f;
        float holdZ = 0.0f;
        if constexpr (WITH_XYZ) {
            auto coord = coordBuf_.Get<float>();
            holdX = coord.GetValue(0);
            holdY = coord.GetValue(1);
            holdZ = coord.GetValue(2);
        }
        int32_t root = 0;
        int32_t child = root * 2 + 1;
        while (child < k) {
            float childD = dist.GetValue(child);
            if (child + 1 < k) {
                float childD1 = dist.GetValue(child + 1);
                if (childD1 > childD) {
                    ++child;
                    childD = childD1;
                }
            }
            if (holdD > childD) {
                break;
            }
            dist.SetValue(root, childD); // 较大孩子上移入洞
            idxF.SetValue(root, idxF.GetValue(child));
            if constexpr (WITH_XYZ) {
                auto coord = coordBuf_.Get<float>();
                coord.SetValue(root * XYZ_UB_ROW + 0, coord.GetValue(child * XYZ_UB_ROW + 0));
                coord.SetValue(root * XYZ_UB_ROW + 1, coord.GetValue(child * XYZ_UB_ROW + 1));
                coord.SetValue(root * XYZ_UB_ROW + 2, coord.GetValue(child * XYZ_UB_ROW + 2));
            }
            root = child;
            child = root * 2 + 1;
        }
        dist.SetValue(root, holdD);
        idxF.SetValue(root, holdI);
        if constexpr (WITH_XYZ) {
            auto coord = coordBuf_.Get<float>();
            coord.SetValue(root * XYZ_UB_ROW + 0, holdX);
            coord.SetValue(root * XYZ_UB_ROW + 1, holdY);
            coord.SetValue(root * XYZ_UB_ROW + 2, holdZ);
        }
    }

    // 原地堆排序升序（底本 heap_sort 逐行对照; root↔i 交换内联展开, 坐标三元组同步交换）
    __aicore__ inline void HeapSort(LocalTensor<float> &dist, LocalTensor<float> &idxF) {
        if constexpr (WITH_XYZ) {
            auto coord = coordBuf_.Get<float>();
            for (int32_t i = static_cast<int32_t>(nsample_) - 1; i > 0; --i) {
                float rootD = dist.GetValue(0);
                float rootI = idxF.GetValue(0);
                float rootX = coord.GetValue(0);
                float rootY = coord.GetValue(1);
                float rootZ = coord.GetValue(2);
                dist.SetValue(0, dist.GetValue(i));
                idxF.SetValue(0, idxF.GetValue(i));
                coord.SetValue(0, coord.GetValue(i * XYZ_UB_ROW + 0));
                coord.SetValue(1, coord.GetValue(i * XYZ_UB_ROW + 1));
                coord.SetValue(2, coord.GetValue(i * XYZ_UB_ROW + 2));
                dist.SetValue(i, rootD);
                idxF.SetValue(i, rootI);
                coord.SetValue(i * XYZ_UB_ROW + 0, rootX);
                coord.SetValue(i * XYZ_UB_ROW + 1, rootY);
                coord.SetValue(i * XYZ_UB_ROW + 2, rootZ);
                Reheap(dist, idxF, i);
            }
        } else {
            for (int32_t i = static_cast<int32_t>(nsample_) - 1; i > 0; --i) {
                float rootD = dist.GetValue(0);
                float rootI = idxF.GetValue(0);
                dist.SetValue(0, dist.GetValue(i));
                idxF.SetValue(0, idxF.GetValue(i));
                dist.SetValue(i, rootD);
                idxF.SetValue(i, rootI);
                Reheap(dist, idxF, i);
            }
        }
    }

    // 分组段（grouping kernel ProcessTile 结构, idx 源 = UB bestIdxF 段; 输出行号 r = pt*nsample + row0 + k
    // 恰为 grouped_feat 平铺偏移）
    __aicore__ inline void GroupRows(uint64_t pt) {
        uint32_t numTiles = (nsample_ + tileRows_ - 1) / tileRows_; // tile 不跨中心
        for (uint32_t t = 0; t < numTiles; ++t) {
            uint32_t row0 = t * tileRows_;
            uint32_t rows = tileRows_ < (nsample_ - row0) ? tileRows_ : (nsample_ - row0);
            ProcessGroupTile(pt, row0, rows);
        }
    }

    __aicore__ inline void ProcessGroupTile(uint64_t pt, uint32_t row0, uint32_t rows) {
        auto heap = heapBuf_.Get<float>();
        auto bestIdxF = heap[HEAP_IDX_SLOT];

        // ① idx 就绪: bestIdxF 在 heapBuf UB（HeapSort 后 + S→V 屏障已过）, jCache 栈缓存（≤128, grouping M2 先例;
        //    免 GM idx 读——融合收益）
        int32_t jCache[TILE_ROWS_CACHE];
        for (uint32_t k = 0; k < rows; ++k) {
            jCache[k] = static_cast<int32_t>(bestIdxF.GetValue(row0 + k));
        }

        // ② feat gather: 有效行（0<=j<n）每行一次 c×dtype 拷贝（行内 c 维连续, 行间任意跳）; 无效行不搬运
        auto featUb = featQue_.AllocTensor<float>();
        for (uint32_t k = 0; k < rows; ++k) {
            int32_t j = jCache[k];
            if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                DataCopyPad(featUb[static_cast<uint64_t>(k) * cAlign_], featGm_[static_cast<uint64_t>(j) * c_],
                    {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
        }
        featQue_.EnQue(featUb);
        featUb = featQue_.DeQue<float>();

        // ③ 无效行 V 置零 +（with_xyz）相对坐标（邻居 − 中心; 分支置零 ≡ mask 乘语义; count=8/cAlign >=8）
        LocalTensor<float> gxyzUb;
        if (WITH_XYZ) {
            auto bestCoords = coordBuf_.Get<float>();
            auto qSlot = qSlotBuf_.Get<float>();
            gxyzUb = gxyzQue_.AllocTensor<float>();
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                    Sub(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW],
                        bestCoords[static_cast<uint64_t>(row0 + k) * XYZ_UB_ROW], qSlot, XYZ_UB_ROW);
                } else {
                    Duplicate(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW], 0.0f, XYZ_UB_ROW); // 坐标段 mask 置零
                    Duplicate(featUb[static_cast<uint64_t>(k) * cAlign_], 0.0f, cAlign_);       // 特征段 mask 置零
                }
            }
            gxyzQue_.EnQue(gxyzUb);
            gxyzUb = gxyzQue_.DeQue<float>(); // V→MTE3 序守卫（VECOUT 队列事件）
        } else {
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j < 0 || j >= static_cast<int32_t>(nTotal_)) {
                    Duplicate(featUb[static_cast<uint64_t>(k) * cAlign_], 0.0f, cAlign_); // 无效行全零
                }
            }
        }

        PipeBarrier<PIPE_ALL>(); // V（无效行置零/相对坐标）→ MTE3 写回; 兼兜纯搬运段 MTE2→MTE3

        // ④ 写回（MTE3, 3 参 UB→GM; grouping iter1 M1 收敛版: feat 段 cAlign==c 时 2D 块化单事务/tile,
        //    坐标段恒 per-row 12B——12B 字节步长 2D 数据错位教训, grouping Fault#2）
        uint64_t r0 = pt * nsample_ + row0;
        if (WITH_XYZ) {
            if (cAlign_ == c_) {
                // 特征段 2D: UB 侧行连续（srcStride=0）; GM 侧行间坐标 3 通道 gap → dstStride=12B
                DataCopyPad(groupedFeatGm_[r0 * cPrime_ + XYZ_DIM], featUb,
                    {static_cast<uint16_t>(rows), static_cast<uint32_t>(c_ * sizeof(float)), 0,
                        static_cast<uint32_t>((cPrime_ - c_) * sizeof(float)), 0});
            } else {
                for (uint32_t k = 0; k < rows; ++k) {
                    DataCopyPad(groupedFeatGm_[(r0 + k) * cPrime_ + XYZ_DIM],
                        featUb[static_cast<uint64_t>(k) * cAlign_],
                        {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0});
                }
            }
            for (uint32_t k = 0; k < rows; ++k) {
                DataCopyPad(groupedFeatGm_[(r0 + k) * cPrime_], gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW],
                    {1, XYZ_DIM * sizeof(float), 0, 0, 0});
            }
        } else {
            if (cAlign_ == c_) {
                // 输出行 UB/GM 双侧全连续 → 单条 1D 拷贝整 tile（MTE3 事务 rows→1）
                DataCopyPad(groupedFeatGm_[r0 * c_], featUb,
                    {1, static_cast<uint32_t>(rows * c_ * sizeof(float)), 0, 0, 0});
            } else {
                for (uint32_t k = 0; k < rows; ++k) {
                    DataCopyPad(groupedFeatGm_[(r0 + k) * c_], featUb[static_cast<uint64_t>(k) * cAlign_],
                        {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0});
                }
            }
        }

        PipeBarrier<PIPE_ALL>(); // MTE3 读完成后方可释放槽位（防双缓冲槽复用竞态）
        featQue_.FreeTensor(featUb);
        if (WITH_XYZ) {
            gxyzQue_.FreeTensor(gxyzUb);
        }
    }

    __aicore__ inline uint32_t AlignUp8(uint32_t v) {
        return (v + 7) / 8 * 8;
    }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t mTotal_;
    uint64_t nTotal_;
    uint64_t mPerCore_;
    uint64_t batchNum_;
    uint32_t nsample_;
    uint32_t c_;
    uint32_t cAlign_;
    uint32_t cPrime_;
    uint32_t tileRows_;

    GlobalTensor<float> featGm_;
    GlobalTensor<float> xyzGm_;
    GlobalTensor<float> newXyzGm_;
    GlobalTensor<int32_t> offsetGm_;
    GlobalTensor<int32_t> newOffsetGm_;
    GlobalTensor<float> groupedFeatGm_;
    GlobalTensor<int32_t> idxGm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;   // KNN 段: chunk 源点分量数组
    TQue<TPosition::VECIN, DOUBLE_BUFFER> featQue_;  // 分组段: feat 行 tile
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> outQue_;  // KNN 段: idx 行 staging
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> gxyzQue_; // 分组段（仅 WITH_XYZ）: V-Sub 产 → MTE3 消
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> d2Buf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> laneBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> heapBuf_;
    TBuf<TPosition::VECCALC> coordBuf_; // bestCoords[128][XYZ_UB_ROW]（仅 WITH_XYZ 消费）
    TBuf<TPosition::VECCALC> qSlotBuf_; // 中心坐标 32B 槽（仅 WITH_XYZ）
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> redTmpBuf_;

    float qx_ = 0.0f;
    float qy_ = 0.0f;
    float qz_ = 0.0f;
    float heapMax_ = 0.0f; // 堆根寄存器镜像（ProcessPoint 每点重置）

    TEventID mte2SEvtID_;
};

extern "C" __global__ __aicore__ void knn_query_and_group(GM_ADDR feat, GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR offset,
    GM_ADDR newOffset, GM_ADDR groupedFeat, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(knnQagTiling, tiling);
    TPipe pipe;
    // TilingKey 分发须用 TILING_KEY_IS 宏（grouping/bev_pool_v3 先例）: ccec 依此为每个 key
    // 生成独立 kernelList 条目（_0/_1）, 运行时按 tilingKey 作为 funcEntry 查找;
    // 改用 tiling 数据运行时分支只产单入口, tilingKey=1 时报 BinaryGetFunctionByEntry failed。
    if (TILING_KEY_IS(0)) {
        KnnQueryAndGroupKernel<false> kernel(&pipe, feat, xyz, newXyz, offset, newOffset, groupedFeat, idx, knnQagTiling);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        KnnQueryAndGroupKernel<true> kernel(&pipe, feat, xyz, newXyz, offset, newOffset, groupedFeat, idx, knnQagTiling);
        kernel.Process();
    }
}
