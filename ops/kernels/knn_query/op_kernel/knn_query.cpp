/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * KnnQuery AscendC kernel (Vector/AIV_ONLY, template<PAD_START> 双实例).
 * 语义基准: Pointcept pointops knnquery_cuda_kernel（v1: 哨兵 idx=-1/dist2=1e10）。
 * - v2 扩展（queryandgroup D4）: PAD_START=true 时未满位 idx 哨兵 = 批首全局索引 start
 *   （float 索引跟踪 <2^24 精确，host 已校验；dist2 哨兵 1e10 不变）——仅改堆初始化常量，
 *   M1-M6 位级优化路径全保留；双实例经 TILING_KEY_IS(0)/(1) 分发（grouping 先例），
 *   两实例共用全部执行路径（守卫逐路径一致，OD-63：v2 无新增早退路径）
 * - 每查询点: offset/new_offset UB 线性扫描 batch 边界（与源码 get_bt_idx 同构，扫描有界）
 *   → chunk 向量化距离计算 + S 管线标量大根堆 top-k → heap_sort 升序输出；
 *   d2 = Sub→Mul→Add 逐 op 对应源码公式（无 FMA，T5 位级对拍基础）
 * - 输入 xyz/new_xyz 为 (3, n)/(3, m) 转置布局（python 侧 t().contiguous()，同 farthest_point_sampling）
 * - GM 数据访问一律 DataCopyPad（OD-8，输入 4 参/输出 3 参）；所有 GetValue/SetValue 均作用于 UB LocalTensor
 * - 向量指令 count 恒为 CHUNK(2048) 或 AlignUp8(nsample)（均 >=8，OD-34）；尾块 padding lane 经
 *   Compare+Select 整块哨兵化（1e10 严格 < 永不入堆）
 * - 主数据流 TQue<VECIN/VECOUT,2> 双缓冲；offset/new_offset 载入一次全程只读走 TBuf + MTE2_S 事件
 *   （OD-36 允许路线）；跨管线过渡 PipeBarrier<PIPE_ALL>（OD-23）
 * - 堆驻留 UB TBuf（修复源码栈数组 128 越界缺陷）；索引以 float 跟踪（全局索引 <2^24 精确，host 已校验）
 * - iter1 优化（OD-39② 标量扫描向量化）:
 *   M1 门控扫描——V 阶段每 SCAN_BLOCK(128) 子块 ReduceMin 求块最小值（count=128≥8，OD-34），
 *     S 阶段仅对"块最小 < 当前堆根"的子块做标量堆扫描；堆根单调不增 ⇒ 跳过块与逐点扫描
 *     插入序列位级一致（哨兵化 padding=1e10 只抬高块最小值，方向保守正确；NaN 域外，见 card 契约）
 *     （iter3 M6 将门控细化为 32 宽首候选定位并取代 M1 的 128 宽全块扫描，见 iter3 节）
 *   M2 堆根寄存器化——heapMax_ 镜像 bestDist.GetValue(0)（插入 Reheap 后刷新），消除逐元素重复 UB 标量读
 *   满块免哨兵化——valid==CHUNK 无 padding，跳过 Compare+Select 整块 V 指令
 * - iter2 优化（T8 建议①③，插入密集期 Reheap S 成本主导 + 逐点微 DMA 开销）:
 *   M4 Reheap 寄存器下沉（hold-and-sink）——待插值驻留 S 寄存器逐层下沉，逐层读孩子选较大者
 *     上移入洞（≤3 读 + 2 写/层），终止一次性写回；与逐层交换版（每层 SwapHeap 8 写 + 2~3 读）决策序列
 *     完全一致（holdD 即原 root 值，比较谓词相同；洞填充为标准 sift-down 等价变换），
 *     最终堆内容逐位一致 → 输出位级一致；HeapSort 的 Reheap 同款受益
 *   M5 查询点坐标按段批量预取——(3,m) 转置布局各分量段连续，每 Q_SEG(512) 点段 3 次 DataCopyPad
 *     载入（替代逐点 3 次 4B 微 DMA + 逐点 MTE2_S 事件等待），点内仅 3 次 UB 标量读；
 *     纯数据搬运重构（同值载入无变换）→ 输出位级一致
 * - iter3 优化（T9 建议①，门控扫描读向量化再压缩）:
 *   M6 候选首元定位门控——V 阶段以 chunk 入口堆根 heapMax0 为基准全 chunk Compare(d2<heapMax0)
 *     + Select(候选?lane:NO_CAND)，每 SCAN_BLOCK(iter5=16) 子块 ReduceMin 取首候选 lane（无候选=NO_CAND）；
 *     S 阶段仅对"有候选"子块从首候选 lane 起逐点扫描（替代 iter1 M1 的 128 宽块最小值门控+全块扫描）。
 *     等价性：堆根单调不增 ⇒ 首候选前元素 d2>=heapMax0>=当前堆根 ⇒ 逐点判 d2<当前堆根 恒假无插入
 *     ⇒ 跳过前缀/无候选整块与逐点全扫描插入序列位级一致（子块间/内均升序）；padding 哨兵 1e10>=
 *     heapMax0 恒非候选（fill 期 heapMax0=1e10 时 1e10<1e10 亦假）；NaN 域外契约不变（域内位级一致）
 * - iter4 优化（T8 建议 P0-1，填充 chunk 标量管线减压——本 workload n_batch<=CHUNK 恒单 chunk
 *   且入口堆空 ⇒ M6 门控不激活、逐点全量标量扫描 1024 元素为 scalar 94% 主因（T7 实测））:
 *   M7a 填充 chunk 32 宽块最小值门控——V 阶段每 SCAN_BLOCK(iter5=16) 子块 ReduceMin 求块内 d2 最小值
 *     （M1 机制从 128 细化到 32 宽，槽位布局与 M6 同构复用 gateBuf/GATE_STRIDE/redTmpBuf）；
 *     S 阶段仅对"块最小值 < 当前堆根"子块从块首逐点扫描。等价性：填充期 root=1e10 ⇒ 真点
 *     d2<1e10 恒真 ⇒ 门控自然退化为全块扫描（valid<nsample 未满路径零特判）；堆满后堆根单调
 *     不增 ⇒ 跳过块元素 d2>=bmin>=root(块入口)>=root(扫描期) 恒无插入 ⇒ 跳过块与逐点全扫描
 *     插入序列位级一致（M1 等价性同源）→ 输出位级一致
 *   M7b Reheap hold 值寄存器化——待下沉值(holdD/holdI)由调用方寄存器传入（插入=新候选值、
 *     heap_sort=被换下旧根值），消除每插入"UB 写→读回→终止回写"4 次 UB 往返与 heapMax_ 刷新读
 *     （返回值=新堆根=首层上移孩子或 holdD，与终止后 GetValue(0) 位级一致）；决策序列与 M4 版
 *     逐位一致（严格 > 早退、等值取左孩子、dist/idx 同步移动）→ 最终堆内容逐位一致
 * - iter5 优化（T9 opt2, T8 交付候选①门控块宽细化）:
 *   M8 门控子块 32→16 宽细化——SCAN_BLOCK 32→16（ReduceMin count=16≥8 满足 OD-34 下限；
 *     gateBuf 64→128 槽 2KB→4KB，UB 总量 ~101.3KB/192KB 预算内）。等价性=M7a/M1 机制同源：
 *     块最小值门控只省扫描不改判定，块更小 ⇒ bmin 单调更大（min 集合缩小）⇒ 跳过更保守
 *     （跳过块元素 d2>=bmin16>=root(块入口)>=root(扫描期) 恒无插入）⇒ 插入序列位级一致
 *     → 输出位级一致；M6 候选首元定位路径同宽细化（同一常量，等价性同源）
 *   M10 Reheap 链 UB 访问压缩（T8 交付候选②）——已实证否决（B2 二分定位）：双子 8B 合并读要求
 *     堆节点线性映射偏移 c 为偶（f(2j)≡0 mod 2），而对齐输出要求 f(1)≡0 mod 8（c 为奇），
 *     线性布局两约束数学不相容；1-based 实测（c=1）输出 Cast/Adds src=[1] 槽（+4B 非 32B 对齐）
 *     触发 507035 向量核异常（B2: 回 0 偏移 trap 即消）——UB 向量指令 src/dst 必须 32B 对齐，
 *     标量 GetValue/SetValue 仅需 4B 对齐。方案回滚，Reheap/HeapSort 保持 v1 0-based 原样
 * - UB 核算 ~101.3KB/192KB（CHUNK=2048 双缓冲 + qBuf 按段 6KB 固定 + gateBuf 4KB(iter5 M8 16 宽 128 槽)
 *   + redTmpBuf 8KB，见 InitBuffer 各项；iter3 M6 gateBuf 512B→2KB 子块细化 64 槽；iter4 零新增缓冲；
 *   iter5 M8 gateBuf 2KB→4KB 128 槽）
 */
#include "kernel_operator.h"
using namespace AscendC;

// 兼容 CANN 8.x（仅 CompareScalar）与 CANN 9.0+（原生 Compares）
// CANN 8.x 的 cann_version.h 中 CANN_VERSION < 10^9，Compares 不存在，
// 用 CompareScalar（Level 2，5 参数签名完全一致）宏替代；
// CANN 9.0+ CANN_VERSION >= 10^9，宏不生效，直接调用原生 Compares 函数。
#if !defined(CANN_VERSION) || CANN_VERSION < 1000000000
#define Compares(dst, src, scalar, mode, count) CompareScalar(dst, src, scalar, mode, count)
#endif

namespace {
constexpr uint32_t CHUNK = 2048;        // 单 chunk 向量宽度（2 的幂，>=8 满足向量 count 下限）
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t HEAP_FLOATS = 128;   // 堆容量 = nsample 上限（与 nsample 无关恒满配）
constexpr uint32_t OFF_SLOT_INTS = 512; // offBuf 单 slot int32 容量（host 已校验 b ≤ 512）
constexpr float SENTINEL_DIST = 1e10f;  // 未满位距离哨兵（源码 1e10，fp32 精确可表示）
constexpr float SENTINEL_IDX = -1.0f;   // 未满位索引哨兵（float 跟踪，cast 后 = -1）
// iter1 M1 门控扫描 → iter3 M6 候选首元定位 → iter5 M8 块宽细化参数
constexpr uint32_t SCAN_BLOCK = 16;     // 门控子块宽度 = ReduceMin count（2048%16==0，count=16>=8 OD-34；iter5 M8: 32→16 细化）
constexpr float NO_CAND = 1.0e9f;       // iter3 M6: 无候选标记（> chunk 内最大 lane 2047，与哨兵/NaN 域隔离）
constexpr uint32_t GATE_STRIDE = 8;     // 门控结果槽距（32B 对齐，防 reduce 多值写越槽）
constexpr uint32_t Q_SEG = 512;         // iter2 M5 查询点坐标段宽（qBuf 3×512×4=6KB 固定，512%8==0 32B 对齐）
// ⛔ MTE 搬运 UB 侧地址必须 32B 对齐：qBuf/heapBuf/outBuf 各槽按 8 元素步进（FPS REF_SLOT 同款约束）
constexpr uint32_t HEAP_DIST_SLOT = 0;  // heapBuf: bestDist float[128]（元素 [0,128)，512B 对齐）
constexpr uint32_t HEAP_IDX_SLOT = 128; // heapBuf: bestIdxF float[128]（元素 [128,256)）
constexpr uint32_t OUT_IDX_SLOT = 0;    // outBuf: idx 行 int32（元素 [0,128)）
constexpr uint32_t OUT_D2_SLOT = 128;   // outBuf: dist2 行 float（元素 [128,256)）
} // namespace

template <bool PAD_START> class KnnQueryKernel {
  public:
    __aicore__ inline KnnQueryKernel() = delete;

    __aicore__ inline ~KnnQueryKernel() = default;

    __aicore__ inline KnnQueryKernel(TPipe *pipe, GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR offset, GM_ADDR newOffset,
        GM_ADDR idx, GM_ADDR dist2, const KnnQueryTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        mTotal_ = tiling.mTotal;
        nTotal_ = tiling.nTotal;
        mPerCore_ = tiling.mPerCore;
        batchNum_ = tiling.batchNum;
        nsample_ = static_cast<uint32_t>(tiling.nsample);
        xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xyz));
        newXyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(newXyz));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offset));
        newOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(newOffset));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        dist2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dist2));
        InitBuffer();
        InitEvent();
    }

    __aicore__ inline void Process() {
        LoadBounds();
        InitLaneIdx();
        uint64_t coreStart = static_cast<uint64_t>(blkIdx_) * mPerCore_;
        if (coreStart > mTotal_) {
            coreStart = mTotal_;
        }
        uint64_t coreEnd = coreStart + mPerCore_;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_; // 末核自然截断（mTail 冗余字段互证）
        }
        // iter2 M5: 本核查询点坐标按段批量预取（Q_SEG 点/段，段内一次事件守卫，点循环内零 DMA/零事件）
        for (uint64_t segStart = coreStart; segStart < coreEnd; segStart += Q_SEG) {
            uint64_t segCnt = coreEnd - segStart;
            segCnt = segCnt > Q_SEG ? Q_SEG : segCnt;
            LoadQuerySegs(segStart, segCnt);
            for (uint64_t pt = segStart; pt < segStart + segCnt; ++pt) {
                ProcessPoint(pt, pt - segStart); // iter2 M5: local = 段内点序（qBuf 段内偏移）
            }
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(offBuf_, OFF_SLOT_INTS * 2 * sizeof(int32_t)); // 4KB: offset/new_offset 双 slot
        // iter2 M5: qBuf 按段批量——Q_SEG 个查询点三坐标，x/y/z 分量段各 Q_SEG float（段起始 32B 对齐）
        pipe_->InitBuffer(qBuf_, 3 * Q_SEG * sizeof(float));             // 6KB: 坐标段缓冲（宽度固定，无 m 包络约束）
        pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER, 3 * CHUNK * sizeof(float)); // 48KB: chunk 源点分量数组
        pipe_->InitBuffer(d2Buf_, CHUNK * sizeof(float));                // 8KB: 距离向量
        pipe_->InitBuffer(wBuf_, CHUNK * sizeof(float));                 // 8KB: 分量平方 scratch
        pipe_->InitBuffer(laneBuf_, CHUNK * sizeof(float));              // 8KB: lane 序（CreateVecIndex 一次生成）
        pipe_->InitBuffer(maskBuf_, CHUNK * sizeof(uint8_t));            // 2KB: 尾块掩码
        pipe_->InitBuffer(heapBuf_, 2 * HEAP_FLOATS * sizeof(float));    // 1KB: bestDist+bestIdxF
        pipe_->InitBuffer(outQue_, DOUBLE_BUFFER, 2 * HEAP_FLOATS * sizeof(float)); // 2KB: idx/dist2 行 staging
        pipe_->InitBuffer(gateBuf_, (CHUNK / SCAN_BLOCK) * GATE_STRIDE * sizeof(float)); // iter5 M8: 4KB: 块最小值/首候选槽（16 宽 × 128 子块）
        pipe_->InitBuffer(redTmpBuf_, CHUNK * sizeof(float));            // 8KB: ReduceMin L2 共享临时缓冲
    }

    __aicore__ inline void InitEvent() {
        mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S);
    }

    // 一次性载入 batch 边界（TBuf + MTE2_S 事件守卫，载入一次全程只读）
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
        // 0..2047 float 整数精确（<2^24），尾块掩码比较基准
        CreateVecIndex(lane, 0.0f, CHUNK);
    }

    // iter2 M5: 查询点三坐标段载入（(3, m) 转置布局各分量 1D 连续段，FPS LoadRefPt 的按段展开；
    // 每段 3 次 DataCopyPad + 1 次 MTE2_S 事件，替代逐点 3 次微 DMA + 逐点事件等待；
    // 段宽 Q_SEG 固定 ⇒ qBuf 恒 6KB，任意 m 仅增加段循环次数、无包络约束）
    __aicore__ inline void LoadQuerySegs(uint64_t segStart, uint64_t cnt) {
        auto q = qBuf_.Get<float>();
        DataCopyPad(q[0], newXyzGm_[segStart],
            {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG], newXyzGm_[mTotal_ + segStart],
            {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG * 2], newXyzGm_[mTotal_ * 2 + segStart],
            {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    __aicore__ inline void ProcessPoint(uint64_t pt, uint64_t local) {
        auto offUb = offBuf_.Get<int32_t>();
        // batch 边界 UB 线性扫描（与源码 get_bt_idx 同构；有界扫描，pt 越界契约破坏时整行哨兵不越界读）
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
        // 堆重置（V 置位 count=128 >=8，OD-34）；dist2 哨兵 1e10 双模式不变；
        // idx 哨兵分支: v1=-1（未满位哨兵, 下游 grouping 无效 idx 置零域）/ v2=批首全局索引 start
        // （queryandgroup D4 padding=start；float 索引跟踪 <2^24 精确，host 已校验）。
        // v2 仅改本初始化常量：真点插入判定 d2<堆根 严格小于、heap_sort 升序不变 →
        // padding 槽（1e10 最大）排尾且值=start，满槽决策序列与 v1/源逐位一致
        Duplicate(bestDist, SENTINEL_DIST, HEAP_FLOATS);
        if (PAD_START) {
            Duplicate(bestIdxF, static_cast<float>(start), HEAP_FLOATS);
        } else {
            Duplicate(bestIdxF, SENTINEL_IDX, HEAP_FLOATS);
        }
        heapMax_ = SENTINEL_DIST; // iter1 M2: 寄存器堆根镜像 bestDist.GetValue(0)，插入下沉后刷新
        // iter2 M5: 坐标已由 LoadQuerySegs 按段驻留 UB，点内仅 3 次 UB 标量读
        auto q = qBuf_.Get<float>();
        qx_ = q.GetValue(local);
        qy_ = q.GetValue(Q_SEG + local);
        qz_ = q.GetValue(Q_SEG * 2 + local);
        for (int32_t chunkBase = start; chunkBase < end; chunkBase += static_cast<int32_t>(CHUNK)) {
            int32_t valid = end - chunkBase;
            valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
            ProcessChunk(chunkBase, valid, bestDist, bestIdxF);
        }
        HeapSort(bestDist, bestIdxF);
        PipeBarrier<PIPE_ALL>(); // S→V: 堆标量写完成后 Cast 才读堆
        auto out = outQue_.AllocTensor<float>();
        Cast(out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(), bestIdxF, RoundMode::CAST_TRUNC, AlignUp8(nsample_));
        // float→float 恒等搬移: Cast fp32→fp32 各模式均为整数舍入语义(本平台 CAST_NONE 不支持);
        // Adds(+0.0f) 位级恒等(d2=平方和>=+0.0 无 -0.0 形态), Level-2 count 模式与 Cast/Duplicate 同构
        Adds(out[OUT_D2_SLOT], bestDist, 0.0f, AlignUp8(nsample_));
        outQue_.EnQue(out);
        out = outQue_.DeQue<float>(); // V→MTE3 序守卫
        DataCopyPad(idxGm_[pt * nsample_], out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(),
            {1, static_cast<uint32_t>(nsample_ * sizeof(int32_t)), 0, 0, 0});
        DataCopyPad(dist2Gm_[pt * nsample_], out[OUT_D2_SLOT],
            {1, static_cast<uint32_t>(nsample_ * sizeof(float)), 0, 0, 0});
        outQue_.FreeTensor(out);
    }

    // 单 chunk: GM(xyz 三分量) → UB → 距离批量计算 + 尾块哨兵化 → S 管线顺序扫描维护大根堆
    __aicore__ inline void ProcessChunk(int32_t chunkBase, int32_t valid, LocalTensor<float> &bestDist,
        LocalTensor<float> &bestIdxF) {
        auto dUb = d2Buf_.Get<float>();
        auto wUb = wBuf_.Get<float>();

        // MTE2: 三坐标分量数组各 1D 连续搬运（(3, n) 转置布局，FPS ProcessChunk 同款；
        // 对照 knn 源码 (n,3) 行主布局需 UB 内 stride-3 重排，本机无实证机制故取转置）
        LocalTensor<float> xyzUb = xyzQue_.AllocTensor<float>();
        DataCopyPad(xyzUb[0], xyzGm_[chunkBase], {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK], xyzGm_[nTotal_ + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK * 2], xyzGm_[nTotal_ * 2 + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        xyzQue_.EnQue(xyzUb);
        xyzUb = xyzQue_.DeQue<float>(); // MTE2→V 序守卫

        // V: d2 = dx*dx + dy*dy + dz*dz（与源码同序同精度，无 FMA；(x-q)^2 与 (q-x)^2 位级一致）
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

        // 尾块哨兵化：lane >= valid 的 padding（含上一 chunk 残留）整块置 1e10，严格 < 永不入堆；
        // iter1: 满块（valid==CHUNK）无 padding，跳过 Compare+Select 省 2 条整块 V 指令
        if (valid < static_cast<int32_t>(CHUNK)) {
            auto lane = laneBuf_.Get<float>();
            auto maskUb = maskBuf_.Get<uint8_t>();
            Compares(maskUb, lane, static_cast<float>(valid), CMPMODE::LT, CHUNK);
            Select(dUb, maskUb, dUb, SENTINEL_DIST, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
        }
        xyzQue_.FreeTensor(xyzUb);

        // iter3 M6（T9 建议①，替代 iter1 M1 的 128 宽块最小值门控）: V 阶段候选首元定位——
        // 以 chunk 入口堆根 heapMax0 为基准（S 循环未跑，heapMax_ 即入口值；扫描期堆根只降不升），
        // 全 chunk Compare(d2 < heapMax0) + Select(候选?lane:NO_CAND)，每 SCAN_BLOCK(iter5=16) 子块
        // ReduceMin 取首候选 lane；wBuf 分量平方在末次 Add 后已死，复用为 flag 缓冲（零新增 UB）。
        // 空堆/未满堆退化分支（iter3 修复，见 faults T10#2）：heapMax0==SENTINEL（root=哨兵 1e10，
        // 堆未满）时全部元素为候选 ⇒ 门控零收益纯开销（单 chunk 小 shape 实测 +3.1%）⇒ 跳过 V 门控，
        // S 侧全量直扫（插入决策与门控版逐位一致——门控只省扫描不改判定，iter1 M1 等价性同源）
        float heapMax0 = heapMax_; // chunk 入口堆根快照（S 循环未跑，此即入口值）
        bool gated = heapMax0 < SENTINEL_DIST; // 堆已满 ⇔ root < 1e10（哨兵槽最大，未满时 root=1e10）
        if (gated) {
            auto lane = laneBuf_.Get<float>();
            auto maskUb = maskBuf_.Get<uint8_t>();
            Compares(maskUb, dUb, heapMax0, CMPMODE::LT, CHUNK); // mask=候选（padding 哨兵 1e10>=heapMax0 恒非候选）
            Select(wUb, maskUb, lane, NO_CAND, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
            auto gate = gateBuf_.Get<float>();
            auto redTmp = redTmpBuf_.Get<float>();
            for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                ReduceMin<float>(gate[sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE], wUb[sub], redTmp,
                    static_cast<int32_t>(SCAN_BLOCK));
            }
        } else {
            // iter4 M7a（T8 P0-1）V 侧: 填充 chunk 块最小值门控——每 SCAN_BLOCK(iter5=16) 子块对 d2
            // ReduceMin 求块最小值（count=16>=8, OD-34；尾块越界 lane 已被哨兵化 1e10 只抬高
            // 块最小值方向保守正确）。空堆 chunk（本 workload n_batch<=CHUNK 恒单 chunk 入口堆空，
            // M6 门控不激活）由此获得块级跳过；门控结果落 gateBuf 与 M6 槽位布局同构
            auto gate = gateBuf_.Get<float>();
            auto redTmp = redTmpBuf_.Get<float>();
            for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                ReduceMin<float>(gate[sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE], dUb[sub], redTmp,
                    static_cast<int32_t>(SCAN_BLOCK));
            }
        }

        PipeBarrier<PIPE_ALL>(); // V→S: 距离(+候选首元定位)算完才能标量读（OD-23）

        // S 管线候选扫描（iter3 M6，M2 堆根寄存器镜像保持；iter4 M7b 插入走寄存器 hold）：
        // 仅对"有候选"（首候选 lane < NO_CAND）子块，从首候选 lane 起逐点扫描插入
        //（逐点判 d2 < 当前堆根 heapMax_，插入 Reheap 后刷新）。
        // 等价性：首候选前元素 d2 >= heapMax0 >= 当前 heapMax_ ⇒ 逐点判恒假无插入，跳过前缀与无候选
        // 整块不改变插入序列；子块间升序、子块内（首候选→子块尾）升序与全扫描一致 ⇒ 插入序列位级一致
        // → 输出位级一致；stale 候选（d2 ∈ [当前堆根, heapMax0)）在扫描段内被逐点判自然跳过插入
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
                            heapMax_ = Reheap(bestDist, bestIdxF, static_cast<int32_t>(nsample_), d2,
                                static_cast<float>(chunkBase + i));
                        }
                    }
                }
            }
        } else {
            // iter4 M7a（T8 P0-1）: 填充 chunk 32 宽块最小值门控扫描——V 阶段已按 SCAN_BLOCK(iter5=16)
            // 子块 ReduceMin 求块内 d2 最小值（M1 机制从 128 细化到 32 宽，槽位布局与 M6 同构，
            // gateBuf/GATE_STRIDE/redTmpBuf 复用零新增缓冲）。S 侧仅对"块最小值 < 当前堆根"子块
            // 从块首逐点扫描；填充期（root=1e10）真点 d2<1e10 恒真 ⇒ 门控自然退化为全块扫描
            // （valid<nsample 未满路径零特判同精度）；堆满后 root 单调不增 ⇒ 跳过块元素
            // d2 >= bmin >= root(块入口) >= root(扫描期) 恒无插入 ⇒ 插入序列与原全量直扫位级一致
            // → 输出位级一致（M1 等价性同源；尾块边界 subEnd=min(sub+32, valid) 与 M6 守卫同构，OD-63）
            auto gate = gateBuf_.Get<float>();
            for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                if (gate.GetValue(sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE) < heapMax_) {
                    int32_t subEnd = sub + static_cast<int32_t>(SCAN_BLOCK);
                    if (subEnd > valid) {
                        subEnd = valid;
                    }
                    for (int32_t i = sub; i < subEnd; ++i) {
                        float d2 = dUb.GetValue(i);
                        if (d2 < heapMax_) {
                            heapMax_ = Reheap(bestDist, bestIdxF, static_cast<int32_t>(nsample_), d2,
                                static_cast<float>(chunkBase + i));
                        }
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>(); // S→V: 标量读写完成后下一 chunk 的 V 才能复用 d2Buf
    }

    // 大根堆下沉——iter2 M4 hold-and-sink + iter4 M7b 寄存器化（T8 P0-1）:
    // 待下沉值(holdD/holdI)改由调用方寄存器传入（插入=新候选值、heap_sort=被换下旧根值，
    // 调用方持有同值寄存器），消除"UB 写入→Reheap 读回→终止回写"每插入 4 次 UB 往返；
    // 返回值=新堆根（首层上移孩子值或 holdD），调用方免 bestDist.GetValue(0) 刷新读。
    // 决策序列与 M4 版逐位一致（比较谓词 holdD > dist[child] 严格早退、取大子严格 > 且
    // 等值取左孩子、dist/idx 同步移动、终止回写不变）→ 最终堆内容逐位一致 → 输出位级一致；
    // 槽 0 陈旧值安全性：下沉发生时首层上移写覆盖槽 0，无下沉时终止回写覆盖槽 0，
    // 两情形前均无槽 0 读（循环只读当前洞的孩子，孩子序号 ≥ 1）
    // （iter5 M10 8B 双子合并读方案已实证否决：UB 向量指令 src 非 32B 对齐触发 507035，
    // 见 output/faults.md Fault#T9-2）
    __aicore__ inline float Reheap(LocalTensor<float> &dist, LocalTensor<float> &idxF, int32_t k,
        float holdD, float holdI) {
        int32_t root = 0;
        int32_t child = root * 2 + 1;
        float newRoot = holdD; // 无下沉 ⇔ 堆根=holdD（M4 版终止回写后的 GetValue(0) 等价值）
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
            dist.SetValue(root, childD); // 较大孩子上移入洞（逐层必写——洞位本身后续层不回读，但被上移的孩子值必须落 UB）
            idxF.SetValue(root, idxF.GetValue(child));
            if (root == 0) {
                newRoot = childD; // 首层上移值=新堆根（M7b 寄存器镜像，与终止后 GetValue(0) 位级一致）
            }
            root = child;
            child = root * 2 + 1;
        }
        dist.SetValue(root, holdD);
        idxF.SetValue(root, holdI);
        return newRoot;
    }

    // 原地堆排序升序（逐行对照源码 heap_sort；root↔i 交换内联展开，语义与原 SwapHeap(0,i) 一致；
    // iter4 M7b: 被换下旧根值经寄存器传入 Reheap（旧叶值 leafD/leafI 即待下沉 hold 值），
    // 槽 0 不再预写——首层上移写或终止回写覆盖陈旧旧根，最终堆内容逐位一致）
    __aicore__ inline void HeapSort(LocalTensor<float> &dist, LocalTensor<float> &idxF) {
        for (int32_t i = static_cast<int32_t>(nsample_) - 1; i > 0; --i) {
            float rootD = dist.GetValue(0);
            float rootI = idxF.GetValue(0);
            float leafD = dist.GetValue(i);
            float leafI = idxF.GetValue(i);
            dist.SetValue(i, rootD);
            idxF.SetValue(i, rootI);
            Reheap(dist, idxF, i, leafD, leafI);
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

    GlobalTensor<float> xyzGm_;
    GlobalTensor<float> newXyzGm_;
    GlobalTensor<int32_t> offsetGm_;
    GlobalTensor<int32_t> newOffsetGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> dist2Gm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> outQue_;
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> d2Buf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> laneBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> heapBuf_;
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> redTmpBuf_;

    float qx_ = 0.0f;
    float qy_ = 0.0f;
    float qz_ = 0.0f;
    float heapMax_ = 0.0f; // iter1 M2: 堆根寄存器镜像（ProcessPoint 每点重置）

    TEventID mte2SEvtID_;
};

extern "C" __global__ __aicore__ void knn_query(GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR offset, GM_ADDR newOffset,
    GM_ADDR idx, GM_ADDR dist2, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(knnTiling, tiling);
    TPipe pipe;
    // TilingKey 分发须用 TILING_KEY_IS 宏（grouping/bev_pool_v3 先例）: ccec 依此为每个 key
    // 生成独立 kernelList 条目（_0/_1），运行时按 tilingKey 作为 funcEntry 查找；
    // 改用 tiling 数据运行时分支只产单入口，tilingKey=1 时报 BinaryGetFunctionByEntry failed。
    // PAD_START=false=v1(idx=-1 哨兵) / true=v2(padding=批首索引 start)（queryandgroup D4）
    if (TILING_KEY_IS(0)) {
        KnnQueryKernel<false> kernel(&pipe, xyz, newXyz, offset, newOffset, idx, dist2, knnTiling);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        KnnQueryKernel<true> kernel(&pipe, xyz, newXyz, offset, newOffset, idx, dist2, knnTiling);
        kernel.Process();
    }
}
