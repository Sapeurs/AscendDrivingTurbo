/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * QueryAndGroup AscendC kernel (Vector/AIV_ONLY, template<WITH_XYZ> 双实例, 单文件单入口).
 * 语义基准: Pointcept pointops 复合 queryandgroup（pointops.py:964-1001; T1 analysis.md,
 * T2 operator_spec.yaml v1.0 + design_plan.md 五裁决）。
 * - 单 OpDef 融合: KNN 段 + 分组段单 kernel——每查询点算完 top-k 立即 gather, idx 中间量不落 GM
 *   （仅最终输出写一次, 且 OPTIONAL: reserve0=0 时连该写也省略）; dist2 不输出（复合语义丢弃）
 * - KNN 段底本: kernels/knn_query/op_kernel/knn_query.cpp（位级等价论证仓内在案）:
 *   门控扫描（iter3 M6 候选首元定位）+ hold-and-sink Reheap + 堆根寄存器化 + 查询点段批量预取;
 *   d2 = Sub→Mul→Add 逐 op 对应源码公式（无 FMA, (dx²+dy²)+dz² 结合序同 CUDA, 位级对拍基础）;
 *   平距相等严格 < 不替换（tie-break=小索引保留, knn.cu:97）; heap_sort 升序近→远,
 *   未触槽（1e10 最大）沉行尾
 * - ★v2 padding（padMode=1 固定, knn_query.cpp:222-226 移植）: 堆重置 idx=批首全局索引 start
 *   （非 v1 哨兵 -1）; 插入条件 d2<堆根 严格 < → padding 槽 dist2=1e10 ⟺ 从未插入（位级可靠）,
 *   heap_sort 升序后恒沉行尾, 满槽决策序列与 v1/源逐位一致
 * - ★v2 startCoordBuf 坐标源替换（design_plan §1.3, KAG kernel:185 脏数据修复）:
 *   KAG v1 假设"未满槽位 idx=-1 行不消费坐标"在 v2 下失效——未触槽 bestCoords 为陈旧脏值且被
 *   分组段相对坐标路径消费 → 每查询点一次 12B DataCopyPad 载入批首行 xyz[start]（带 start<n 守卫,
 *   越界置零）入 32B 槽; 分组段 padding 行（bestDist==SENTINEL_DIST 判定）相对坐标 = startCoords −
 *   qSlot, 特征行仍走 idx=start 的合法 gather（自动正确）; min_sem_proof S3 负向对照证实承重
 * - ★行主布局直读（D-布局裁决 ROW_MAJOR_DIRECT, design_plan §1）: xyz/new_xyz 为 (n,3)/(m,3),
 *   设备侧 t().contiguous() 从调用路径构造性消除（KAG 竞态先例 lessons L8）
 *   ① 源点分量载入（KNN 段）★R2-F1 降级路径（design_plan §1.4 F1, T4 取证实锤后替换原 2D
 *      DataCopyPad 4B-burst 随路解交织——本栈 Ascend910_9382/CANN 9.0.0 系子-32B block 的 2D
 *      srcStride 不生效, 每 lane 收 block0 → 全平局 + bestCoords 恒批首, 取证链见 T4 build_report
 *      §4.2-4.3 + faults.md F1）: 整块交织载入（1 次 1D 连续 DataCopyPad 12B×valid, 与本 kernel
 *      LoadQuerySegs 同款上板实证形态）+ GatherMask mod-3 位图 UB 内分量重排（48 float 块 = 16
 *      三元组, 48≡0 (mod 3) → 位图相位跨块恒定; 单 rep GatherMaskParams(1,1,8,0) 同
 *      dot_prod_with_idx_grad.cpp GatherTJ:251-263 上板实证形态, 每 块×通道 恰选 16 float → dst
 *      逐块推进 64B 恒 32B 对齐, 规避 OD-120 多 rep dst 累计推进非 32B 对齐 507035 陷阱;
 *      位图 1 bit/float、64 float 读窗 2 word, MASK_J 同源——dot_prod MASK_J:27-30 交织 3 通道同构,
 *      另有 bev_pool_v3.cpp:152 / attention_step1_v2.cpp:203 先例）; UB 侧产出经 d2 链三段折叠,
 *      分量值 bit-exact 传递 → d2 链逐位不变; bestCoords 坐标读改交织布局 raw[3i+j]
 *   ② 查询点载入（qBuf 段）: 行 12B 连续 → 1 次 1D 连续 DataCopyPad 交织 (seg,3) 驻留,
 *      点内 3 次 UB 标量读 q[3*local+i]
 *   ③ dummy 尾块纪律（OD-82①）: 整块载入尾部 dummy 填充语义区外不可信 → V 链沿用尾块哨兵化
 *      （Compare+Select, 满块跳过）, NaN/垃圾 dummy 永不入堆; GatherMask 末读窗越界余量由
 *      xyzQue 槽尾 64 float 扩容承载（单 rep 256B 读窗固定宽, 见 GATHER_WIN_PAD）
 * - 分组段底本: kernels/grouping/op_kernel/grouping.cpp ProcessTile 结构, idx 源从 GM tile 换为
 *   UB bestIdxF 段（免 GM idx 读——融合收益）; 无效行（j<0 ∨ j>=n 双侧覆盖）分支置零
 *   （安全超集, OD-155: padding j=start 并入合法语义集 ≠ 哨兵 -1）; 相对坐标 = 邻居 − 中心,
 *   坐标前特征后（cat(-1) 实码真值 pointops.py:994/996）
 * - 融合衔接 bestCoords[128][XYZ_UB_ROW] UB 缓存（KAG 原机制）: 入堆时同步缓存邻居坐标三元组
 *   （xyz chunk 槽尚在 UB, 零额外 GM 访问）, Reheap/HeapSort 交换堆数组时同步交换坐标;
 *   分组段有效行零坐标 GM 访问
 * - GM 数据访问一律 DataCopyPad（OD-8: GM→UB 4 参 / UB→GM 3 参）, 禁 GlobalTensor 标量访问;
 *   GetValue/SetValue 仅作用于 UB LocalTensor
 * - V 指令 count 恒 >=8（OD-34）: Duplicate=128 / 距离链=CHUNK(2048) / Compare-Select=CHUNK /
 *   ReduceMin=SCAN_BLOCK(32) / Cast=AlignUp8(nsample) / 分支置零=cAlign / Sub(相对坐标)=8
 * - 同步（OD-23/OD-36）: 主数据流 TQue<VECIN/VECOUT,2> 双缓冲（xyz/feat 队列）, bounds/qBuf/heap/
 *   bestCoords/startCoords 只读或单生产者走 TBuf + MTE2_S 事件; 跨管线过渡显式 PipeBarrier<PIPE_ALL>
 *   （KAG kernel:206/277/324/475/510 五处继承位）; xyzQue.FreeTensor 置于 S 扫描结束之后（d.6 hazard:
 *   入堆读 xyzUb 坐标, DB=2 下防 MTE2 重载竞态; 代价 = 该队列流水深度 -1, 收益 = 零 GM 坐标访问）;
 *   无裸 AllocTensor 循环（OD-32, 全 TQue 配对）
 * - MTE 搬运 UB 侧地址 32B 对齐（OD-124 家族）: qBuf/heapBuf/featQue/coordBuf/startCoordBuf 各槽
 *   8 元素步进（32B 槽）
 */
#include "kernel_operator.h"
using namespace AscendC;

// 多版本 CANN 兼容（统一 CANN_VERSION_MAJOR 判断模式, KAG kernel:31-39 同款）：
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
constexpr float SENTINEL_DIST = 1e10f;  // 未满位距离哨兵（源码 1e10, fp32 精确可表示; 插入严格< ⟺ 从未插入）
constexpr float SENTINEL_IDX = -1.0f;   // 未满位索引哨兵（仅 padMode=0 防御对照路径, v1 语义）
constexpr uint32_t SCAN_BLOCK = 32;     // 门控子块宽度 = ReduceMin count（2048%32==0, count=32>=8 OD-34）
constexpr float NO_CAND = 1.0e9f;       // 无候选标记（> chunk 内最大 lane 2047, 与哨兵/NaN 域隔离）
constexpr uint32_t GATE_STRIDE = 8;     // 门控结果槽距（32B 对齐, 防 reduce 多值写越槽）
constexpr uint32_t Q_SEG = 512;         // 查询点坐标段宽（qBuf 3×512×4=6KB 固定, 512×12B=6KB 32B 对齐）
constexpr uint32_t XYZ_UB_ROW = 8;      // 坐标行 UB 槽宽（8 float = 32B 对齐, Sub count=8 满足 OD-34）
constexpr uint32_t XYZ_DIM = 3;         // 坐标维（相对坐标 3 通道在前）
constexpr uint32_t TILE_ROWS_CACHE = 128; // jCache 栈缓存容量（host tiling 保证 tileRows ≤ 8 ≤ 此上限）
constexpr uint32_t PAD_MODE_V2_START = 1; // padMode=1: v2 批首 start（本算子固定运行模式; 0=v1 防御对照）
// ★R2-F1 GatherMask 解交织参数（design_plan §1.4 F1 降级路径; 先例 dot_prod_with_idx_grad.cpp
// GatherTJ:251-263 单 rep {1,1,8,0} + MASK_J:27-30 / bev_pool_v3.cpp:152 / attention_step1_v2.cpp:203）:
// 交织流按 48 float 块（16 三元组）切分, 48≡0 (mod 3) → mod-3 位图相位跨块恒定; 每 块×通道 恰选
// 16 float → dst 逐块推进 64B ≡ 0 (mod 32B), 规避 OD-120 多 rep dst 按累计选取数推进非 32B 对齐
// 507035 陷阱（hdim=21/22 上板二分实证; 本实现全调用 dst 落点恒 32B 对齐 + 单 rep 双重规避）
constexpr uint32_t GATHER_BLOCK = 48;    // GatherMask 解交织块宽（float）= 16 三元组
constexpr uint32_t GATHER_STEP = 16;     // 每 块×通道 选取数（dst 块步进 16 float = 64B, 32B 对齐）
constexpr uint32_t GATHER_WIN_PAD = 64;  // xyzQue 槽尾扩容（float）: 单 rep 256B 读窗越界余量
constexpr uint32_t GATHER_PAT_SLOT = 8;  // pattern 通道槽距（uint32 word）= 32B 槽（基址全 32B 对齐）
// heapBuf/coordBuf 槽布局（⛔ MTE/UB 标量访问 32B 对齐: 各槽按 8 元素步进）
constexpr uint32_t HEAP_DIST_SLOT = 0;  // heapBuf: bestDist float[128]
constexpr uint32_t HEAP_IDX_SLOT = 128; // heapBuf: bestIdxF float[128]
constexpr uint32_t OUT_IDX_SLOT = 0;    // outBuf: idx 行 int32
} // namespace

template <bool WITH_XYZ> class QueryAndGroupKernel {
  public:
    __aicore__ inline QueryAndGroupKernel() = delete;

    __aicore__ inline ~QueryAndGroupKernel() = default;

    __aicore__ inline QueryAndGroupKernel(TPipe *pipe, GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR feat, GM_ADDR offset,
        GM_ADDR newOffset, GM_ADDR groupedFeat, GM_ADDR idx, const QueryAndGroupTilingData &tiling)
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
        padMode_ = tiling.padMode;
        writeIdx_ = tiling.reserve0 != 0; // idx 写出开关（OPTIONAL: false → 省 m×nsample×4B GM 写）
        // ★H1: xyz 布局开关（reserve1 复用, OD-44 预留位; 先例 reserve0=idx 写出开关）:
        // true = (3, n) 分量平面连续布局（x=GM[0..n), y=GM[n..2n), z=GM[2n..3n), ops 层独立
        // Transpose kernel 预转置承担, T7 H1 扫描段布局优化）; false = (n, 3) 行主直读（T3-R2
        // ROW_MAJOR_DIRECT 兼容路径原样保留, 双路径 runtime 分发零回退）
        xyzPlane_ = tiling.reserve1 != 0;
        xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xyz));
        newXyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(newXyz));
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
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
        BuildGatherMasks(); // ★R2-F1: mod-3 位图核级一次构造（S SetValue → PipeBarrier 收尾, 先于首个 V GatherMask 消费, OD-23）
        // 分核区间 [blkIdx×mPerCore, min((blkIdx+1)×mPerCore, m)), 末核自然截断（mTail 冗余互证）
        uint64_t coreStart = static_cast<uint64_t>(blkIdx_) * mPerCore_;
        if (coreStart > mTotal_) {
            coreStart = mTotal_;
        }
        uint64_t coreEnd = coreStart + mPerCore_;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_;
        }
        // 查询点坐标按段批量预取（Q_SEG 点/段, 段内一次事件守卫, 点循环内零 DMA/零事件——
        // knn_query M5 先例; ★行主直读: 1 次交织 (seg,3) 拷贝替代 KAG 3 次分量拷贝）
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
        pipe_->InitBuffer(qBuf_, 3 * Q_SEG * sizeof(float));                  // 6KB: 查询点坐标段（交织 (seg,3)）
        pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER,
            (3 * CHUNK + GATHER_WIN_PAD) * sizeof(float)); // 48KB+512B: chunk 交织块（槽尾 64 float = GatherMask 单 rep 256B 读窗越界余量）
        pipe_->InitBuffer(d2Buf_, CHUNK * sizeof(float));                     // 8KB: 距离向量
        pipe_->InitBuffer(wBuf_, CHUNK * sizeof(float));                      // 8KB: 分量平方 scratch
        pipe_->InitBuffer(laneBuf_, CHUNK * sizeof(float));                   // 8KB: lane 序（CreateVecIndex 一次生成）
        pipe_->InitBuffer(maskBuf_, CHUNK * sizeof(uint8_t));                 // 2KB: 尾块掩码
        pipe_->InitBuffer(heapBuf_, 2 * HEAP_FLOATS * sizeof(float));         // 1KB: bestDist+bestIdxF
        pipe_->InitBuffer(coordBuf_, HEAP_FLOATS * XYZ_UB_ROW * sizeof(float)); // 4KB: bestCoords[128][8] 坐标缓存
        pipe_->InitBuffer(outQue_, DOUBLE_BUFFER, HEAP_FLOATS * sizeof(float)); // 1KB: idx 行 staging（双缓冲）
        pipe_->InitBuffer(gateBuf_, (CHUNK / SCAN_BLOCK) * GATE_STRIDE * sizeof(float)); // 2KB: 首候选 lane 槽
        pipe_->InitBuffer(redTmpBuf_, CHUNK * sizeof(float));                 // 8KB: ReduceMin L2 共享临时缓冲
        pipe_->InitBuffer(patternBuf_, XYZ_DIM * GATHER_PAT_SLOT * sizeof(uint32_t)); // 96B: ★R2-F1 GatherMask mod-3 位图（3 通道 × 32B 槽）
        pipe_->InitBuffer(featQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * cAlign_ * sizeof(float));
        if (WITH_XYZ) {
            pipe_->InitBuffer(gxyzQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * XYZ_UB_ROW * sizeof(float));
            pipe_->InitBuffer(qSlotBuf_, XYZ_UB_ROW * sizeof(float));       // 中心坐标 32B 槽
            // ★H1: 4×32B 槽（slot0=compact 批首坐标消费槽, slot1-3=空批散点 scratch——plane 路径
            // 空批无 chunk 可 stash 时 3×4B GM 载入 + S 合拢; +96B 换全批覆盖）
            pipe_->InitBuffer(startCoordBuf_, 4 * XYZ_UB_ROW * sizeof(float));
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

    // ★R2-F1: GatherMask mod-3 位图核级一次构造（dot_prod_with_idx_grad.cpp BuildMask:180 S SetValue
    // 同款核级构造; 48≡0 (mod 3) → 块内相位恒定, 无需其逐字相位漂移防护）。word0 覆盖块内元素
    // [0,32)、word1 覆盖 [32,48), bit k 置位 ⟺ k ≡ j (mod 3) → 每通道每块恰 16 选取（16≡0 mod 8,
    // dst 逐块推进 64B 恒 32B 对齐, OD-120 安全）。位值由 host 侧 probe_f1_gathermask_proof.py P1
    // （73 个 V 抽样 bit-exact 对位）先行验证
    __aicore__ inline void BuildGatherMasks() {
        auto pat = patternBuf_.Get<uint32_t>();
        constexpr uint32_t WORD0[XYZ_DIM] = {0x49249249u, 0x92492492u, 0x24924924u}; // 元素 [0,32): k≡j (mod 3)
        constexpr uint32_t WORD1[XYZ_DIM] = {0x00002492u, 0x00004924u, 0x00009249u}; // 元素 [32,48): (k-32)≡j (mod 3)
        for (uint32_t j = 0; j < XYZ_DIM; ++j) {
            pat.SetValue(j * GATHER_PAT_SLOT + 0, WORD0[j]);
            pat.SetValue(j * GATHER_PAT_SLOT + 1, WORD1[j]);
        }
        PipeBarrier<PIPE_ALL>(); // S(SetValue)→V(GatherMask 读 pattern) 收尾（OD-23; dot_prod BuildPatterns 同款）
    }

    // 查询点段载入（★行主直读: (m,3) 行 12B 连续 → 1 次连续 DataCopyPad 交织 (seg,3) 驻留;
    // KAG 转置布局的 3 次分量拷贝简化为 1 次; 段宽 Q_SEG 固定 ⇒ qBuf 恒 6KB;
    // 点内标量读 q[3*local]/[3*local+1]/[3*local+2], 尾部 dummy 区（cnt*12B 之外）不可信不消费）
    __aicore__ inline void LoadQuerySegs(uint64_t segStart, uint64_t cnt) {
        auto q = qBuf_.Get<float>();
        DataCopyPad(q[0], newXyzGm_[segStart * XYZ_DIM], {1, static_cast<uint32_t>(cnt * XYZ_DIM * sizeof(float)), 0,
                                                        0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    __aicore__ inline void ProcessPoint(uint64_t pt, uint64_t local) {
        auto offUb = offBuf_.Get<int32_t>();
        // batch 边界 UB 线性扫描（与源码 get_bt_idx 同构; 有界扫描, pt 越界契约破坏时整行哨兵不越界读:
        // bt==batchNum → start=end=0 空扫描, KAG kernel:169-179 同构）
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
        // 堆重置（V 置位 count=128 >=8, OD-34）; dist2 哨兵 1e10 恒定;
        // ★v2 padding（padMode=1, 本算子固定运行模式; knn_query.cpp:222-226 移植）:
        // idx 哨兵 = 批首全局索引 start（knn.cu:88-91 初始化语义）; padMode=0 退 v1 哨兵 -1
        // 仅防御对照。padding 槽（1e10 最大）heap_sort 升序恒沉行尾, 满槽决策序列与 v1/源逐位一致
        Duplicate(bestDist, SENTINEL_DIST, HEAP_FLOATS);
        if (padMode_ == PAD_MODE_V2_START) {
            Duplicate(bestIdxF, static_cast<float>(start), HEAP_FLOATS);
        } else {
            Duplicate(bestIdxF, SENTINEL_IDX, HEAP_FLOATS);
        }
        heapMax_ = SENTINEL_DIST; // 堆根寄存器镜像 bestDist.GetValue(0), 插入下沉后刷新
        // 坐标已由 LoadQuerySegs 交织驻留 UB, 点内 3 次 UB 标量读
        auto q = qBuf_.Get<float>();
        qx_ = q.GetValue(local * XYZ_DIM);
        qy_ = q.GetValue(local * XYZ_DIM + 1);
        qz_ = q.GetValue(local * XYZ_DIM + 2);
        if (WITH_XYZ) {
            auto qSlot = qSlotBuf_.Get<float>();
            qSlot.SetValue(0, qx_); // 中心坐标 32B 槽（lane3-7 无效, 相对坐标仅前 3 通道写出）
            qSlot.SetValue(1, qy_);
            qSlot.SetValue(2, qz_);
            // startCoords 消费布局恒 compact [x,y,z]@slot0（分组段 Sub count=8 读 slot0..7, 仅前 3 通道写出）。
            // ★H1 plane 路径: 批首点坐标默认由批首 chunk（chunkBase==start 恒成立, ProcessChunk 内
            // V→S 屏障后 lane0 stash）零 GM 访问承载; 空批（start==end 无 chunk）降级:
            //   start<n（中批空, 批首点存在）→ 3 次 4B 散点 GM 载入 scratch 槽（8/16/24, 32B 槽步进
            //   OD-124 家族; 2D 合拢载入被 T4 取证排除——子-32B block srcStride 失效）+ MTE2_S 事件 +
            //   S 合拢到 slot0（稀疏路径仅空批触发, 无热路径代价）;
            //   start==n（尾空批, 批首点域外）→ 置零（与行主守卫同语义）
            auto startCoords = startCoordBuf_.Get<float>();
            if (xyzPlane_) {
                if (start < end) {
                    // 批首 chunk lane0 stash 承载（ProcessChunk 内完成, 零 GM 访问）
                } else if (start < static_cast<int32_t>(nTotal_)) {
                    DataCopyPad(startCoords[XYZ_UB_ROW], xyzGm_[static_cast<uint64_t>(start)],
                        {1, sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
                    DataCopyPad(startCoords[XYZ_UB_ROW * 2],
                        xyzGm_[static_cast<uint64_t>(nTotal_) + start],
                        {1, sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
                    DataCopyPad(startCoords[XYZ_UB_ROW * 3],
                        xyzGm_[static_cast<uint64_t>(nTotal_) * 2 + start],
                        {1, sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
                    WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
                    startCoords.SetValue(0, startCoords.GetValue(XYZ_UB_ROW));
                    startCoords.SetValue(1, startCoords.GetValue(XYZ_UB_ROW * 2));
                    startCoords.SetValue(2, startCoords.GetValue(XYZ_UB_ROW * 3));
                } else {
                    Duplicate(startCoords, 0.0f, XYZ_UB_ROW);
                }
            } else if (start >= 0 && static_cast<uint64_t>(start) < nTotal_) {
                // ★v2 批首点坐标槽（design_plan §1.3 坐标源替换）: 一次 12B DataCopyPad（32B 槽步进对齐,
                // 尾部 dummy 不消费）; MTE2 载入由 HeapSort 后 PipeBarrier<PIPE_ALL> 兜底 V 消费序
                DataCopyPad(startCoords[0], xyzGm_[static_cast<uint64_t>(start) * XYZ_DIM],
                    {1, XYZ_DIM * sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
            } else {
                Duplicate(startCoords, 0.0f, XYZ_UB_ROW);
            }
        }
        for (int32_t chunkBase = start; chunkBase < end; chunkBase += static_cast<int32_t>(CHUNK)) {
            int32_t valid = end - chunkBase;
            valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
            // ★H1 plane: 首 chunk 恒 chunkBase==start → 传 stashStart（批首坐标 lane0 直取）
            ProcessChunk(chunkBase, valid, bestDist, bestIdxF, chunkBase == start && xyzPlane_);
        }
        HeapSort(bestDist, bestIdxF);
        PipeBarrier<PIPE_ALL>(); // S→V: 堆标量写完成后 Cast/gather/Sub 才读堆（OD-23）
        // idx 写出（OPTIONAL 裁剪点, KAG kernel:211-212 为唯一 idx 落点）:
        // writeIdx_=false 时桥接未产出 idx 张量, 跳过 GM 写（idx 本就恒产出于 UB, GroupRows 走 jCache）
        if (writeIdx_) {
            auto out = outQue_.AllocTensor<float>();
            Cast(out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(), bestIdxF, RoundMode::CAST_TRUNC, AlignUp8(nsample_));
            outQue_.EnQue(out);
            out = outQue_.DeQue<float>(); // V→MTE3 序守卫
            DataCopyPad(idxGm_[pt * nsample_], out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(),
                {1, static_cast<uint32_t>(nsample_ * sizeof(int32_t)), 0, 0, 0});
            outQue_.FreeTensor(out);
        }
        GroupRows(pt); // 分组段: 每查询点 KNN 完成后立即执行（idx 源 = UB bestIdxF 段）
    }

    // ★H1: 入堆邻居坐标三元组缓存（bestCoords 机制源读; 双布局分支）:
    // plane → x=xyzUb[i], y=xyzUb[C+i], z=xyzUb[2C+i]; row → 交织 raw[3i+j]（R2-F1 布局原样）
    __aicore__ inline void CacheCoordFromChunk(LocalTensor<float> &bestCoords, LocalTensor<float> &xyzUb,
        int32_t i) {
        if (xyzPlane_) {
            bestCoords.SetValue(0, xyzUb.GetValue(i));
            bestCoords.SetValue(1, xyzUb.GetValue(static_cast<int32_t>(CHUNK) + i));
            bestCoords.SetValue(2, xyzUb.GetValue(static_cast<int32_t>(CHUNK) * 2 + i));
        } else {
            bestCoords.SetValue(0, xyzUb.GetValue(XYZ_DIM * i));
            bestCoords.SetValue(1, xyzUb.GetValue(XYZ_DIM * i + 1));
            bestCoords.SetValue(2, xyzUb.GetValue(XYZ_DIM * i + 2));
        }
    }

    // KNN 单 chunk: GM(xyz) → UB → 距离批量计算 + 尾块哨兵化 → 门控 → S 管线扫描维护大根堆
    //（含 bestCoords 同步缓存——入堆时坐标槽尚在 UB, 零额外 GM 访问）。
    // 双载入布局（★H1, runtime 分发, T7 基线: scan 段 vs KnnQuery 1.85x 回归, vec 0.412 vs 0.253）:
    // - xyzPlane_=true: (3, n) 分量平面布局 → 3 次 1D 连续 DataCopyPad 直取 x/y/z 平面
    //   （x=GM[chunkBase..], y=GM[n+chunkBase..], z=GM[2n+chunkBase..], knn_query 平面载入同构姿势）,
    //   d2 链直接消费平面 UB——GatherMask mod-3 解交织全链消除（ROW 路径 384 次 GatherMask/chunk +
    //   4x 读窗放大 → 0）; d2 op 序与 ROW 路径逐位一致（无 FMA, (dx²+dy²)+dz² 同序）
    // - xyzPlane_=false: (n, 3) 行主交织直读（T3-R2 R2-F1 路径原样保留: 整块交织载入 + GatherMask
    //   mod-3 位图解交织, 先例 dot_prod_with_idx_grad.cpp GatherTJ; T4 取证见 build_report §4.2-4.3）
    __aicore__ inline void ProcessChunk(int32_t chunkBase, int32_t valid, LocalTensor<float> &bestDist,
        LocalTensor<float> &bestIdxF, bool stashStart) {
        auto dUb = d2Buf_.Get<float>();
        auto wUb = wBuf_.Get<float>();
        auto rUb = redTmpBuf_.Get<float>(); // ROW 路径解交织提取目标（d2 链期内空闲段, 之后门控路径才消费）
        auto pat = patternBuf_.Get<uint32_t>();

        LocalTensor<float> xyzUb = xyzQue_.AllocTensor<float>();
        if (xyzPlane_) {
            // ★H1: 3 分量平面连续载入（槽布局 x=xyzUb[0..C), y=[C..2C), z=[2C..3C); 每平面
            // valid×4B ≤ 8KB, UB dst 落点 8KB 对齐恒 32B 对齐 OD-124 ✓; 语义区外尾部 dummy
            // 不可信不消费（OD-82①, 由下方尾块哨兵化整块沉 1e10 永不入堆）
            DataCopyPad(xyzUb[0], xyzGm_[static_cast<uint64_t>(chunkBase)],
                {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            DataCopyPad(xyzUb[CHUNK], xyzGm_[static_cast<uint64_t>(nTotal_) + chunkBase],
                {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            DataCopyPad(xyzUb[static_cast<uint64_t>(CHUNK) * 2],
                xyzGm_[static_cast<uint64_t>(nTotal_) * 2 + chunkBase],
                {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        } else {
            // MTE2: ★整块交织载入（R2-F1, design_plan §1.4 F1 降级路径——T4 取证实锤后替换原 2D
            // DataCopyPad 4B-burst 随路解交织 {blockCount=valid, blockLen=4B, srcStride=8B}: 本栈
            // Ascend910_9382/CANN 9.0.0 系子-32B block 的 2D srcStride 不生效, 每 lane 收 block0 →
            // xSeg[i]=x0/ySeg[i]=y0/zSeg[i]=z0 → d2' 全 lane 相等 → 全平局行序 + bestCoords 恒批首坐标,
            // 取证链 = T4 build_report.md §4.2-4.3（probe_forensic M3/M4 + probe_alltie_sim 3/3 逐位
            // 复现 + probe_p5 [0]≠[1] 判别闭环）+ faults.md F1; OD-81 修复引用取证）。
            // 1 次 1D 连续 DataCopyPad {1, 3·valid×4B, 0,0,0} 载入交织块 xyzUb[0..3·valid) —— 与本 kernel
            // LoadQuerySegs（qBuf cnt×12B）同款上板实证形态; 语义区外尾部 dummy 不可信不消费（OD-82①,
            // 越界窗 lane 由下方尾块哨兵化整块沉 1e10 永不入堆）
            DataCopyPad(xyzUb[0], xyzGm_[static_cast<uint64_t>(chunkBase) * XYZ_DIM],
                {1, static_cast<uint32_t>(valid * XYZ_DIM * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        }
        xyzQue_.EnQue(xyzUb);
        xyzUb = xyzQue_.DeQue<float>(); // MTE2→V 序守卫

        if (xyzPlane_) {
            // d2 = dx*dx + dy*dy + dz*dz（op 序与 ROW 路径逐位一致, 平面直取免解交织）
            Duplicate(dUb, qx_, CHUNK);
            Sub(dUb, xyzUb[0], dUb, CHUNK); // dUb = x−qx（dst==src2 同 ROW 形态）
            Mul(dUb, dUb, dUb, CHUNK); // dx²
            Duplicate(wUb, qy_, CHUNK);
            Sub(wUb, xyzUb[CHUNK], wUb, CHUNK);
            Mul(wUb, wUb, wUb, CHUNK);
            Add(dUb, dUb, wUb, CHUNK); // dx²+dy²
            Duplicate(wUb, qz_, CHUNK);
            Sub(wUb, xyzUb[static_cast<uint64_t>(CHUNK) * 2], wUb, CHUNK);
            Mul(wUb, wUb, wUb, CHUNK);
            Add(dUb, dUb, wUb, CHUNK);
        } else {
        // V: ★GatherMask mod-3 位图解交织（R2-F1 实证路线: dot_prod_with_idx_grad.cpp GatherTJ:251-263
        // + MASK_J:27-30 交织 3 通道同构 / bev_pool_v3.cpp:152 / attention_step1_v2.cpp:203 仓内上板先例;
        // host 侧先行验证 output/probe_f1_gathermask_proof.py P1-P3）。交织流按 48 float 块（16 三元组）
        // 单 rep 调用 GatherMaskParams(1,1,8,0)（dot_prod:258 同参形态）, 每 块×通道 恰选 16 float →
        // dst 逐块推进 16 float=64B ≡ 0 (mod 32B)。约束核对（OD-82③⑤ / OD-120 / OD-124 家族）:
        // ① dst=rUb 32B 对齐基址（TPipe 块）+ 64B 块步进, 全调用落点恒 32B 对齐（OD-120 多 rep dst
        //   累计推进陷阱双重规避: 每块选取 16≡0 mod 8 + 单 rep）✓
        // ② src=xyzUb 窗基址 48c float=192B ≡ 0 (mod 32B) 步进; 末读窗右端 48(nc48-1)+64 ≤
        //   3·CHUNK+GATHER_WIN_PAD（槽尾 64 float 扩容承载, 单 rep 256B 读窗固定宽）✓
        // ③ pattern uint32 位图 1 bit/float、64 float 读窗 2 word（attention gatherMaskBuf_=2 word
        //   同构）; 3 通道各占 8 word（32B）槽, 基址全 32B 对齐 ✓
        // ④ 每调用选取数 16 ≥ 8（OD-34 V 指令 count 下限; 位图 popcount 语义）✓
        // ⑤ 提取 = bit-exact 值传递（dot_prod 同款）→ 下列 d2 链与原分量布局逐位一致, 无 FMA、
        //   (dx²+dy²)+dz² 结合序同 CUDA 不变 ✓
        uint32_t nc48 = (static_cast<uint32_t>(valid) * XYZ_DIM + (GATHER_BLOCK - 1)) / GATHER_BLOCK; // ≤128
        uint64_t rsvdCnt = 0;
        for (uint32_t c = 0; c < nc48; ++c) { // x 分量 → rUb
            GatherMask(rUb[static_cast<uint64_t>(c) * GATHER_STEP], xyzUb[static_cast<uint64_t>(c) * GATHER_BLOCK],
                pat[0], false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        }
        // d2 = dx*dx + dy*dy + dz*dz（与源码同序同精度 ((dx²+dy²)+dz²), 逐 op 对应, rUb 三段折叠）
        Duplicate(dUb, qx_, CHUNK);
        Sub(dUb, rUb, dUb, CHUNK); // dst==src1 就地减（原 Sub(dUb, xSeg, dUb) 同构）
        Mul(dUb, dUb, dUb, CHUNK); // dx²
        for (uint32_t c = 0; c < nc48; ++c) { // y 分量 → rUb（x 已折入 dUb）
            GatherMask(rUb[static_cast<uint64_t>(c) * GATHER_STEP], xyzUb[static_cast<uint64_t>(c) * GATHER_BLOCK],
                pat[GATHER_PAT_SLOT], false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        }
        Duplicate(wUb, qy_, CHUNK);
        Sub(wUb, rUb, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK); // dx²+dy²
        for (uint32_t c = 0; c < nc48; ++c) { // z 分量 → rUb（y 已折入 dUb）
            GatherMask(rUb[static_cast<uint64_t>(c) * GATHER_STEP], xyzUb[static_cast<uint64_t>(c) * GATHER_BLOCK],
                pat[2 * GATHER_PAT_SLOT], false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        }
        Duplicate(wUb, qz_, CHUNK);
        Sub(wUb, rUb, wUb, CHUNK);
        Mul(wUb, wUb, wUb, CHUNK);
        Add(dUb, dUb, wUb, CHUNK);
        }

        // 尾块哨兵化: lane >= valid 的 padding（4B 粒度载入 dummy 区, 语义外不可信 OD-82①）
        // 整块置 1e10, 严格 < 永不入堆; 满块跳过 Compare+Select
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

        PipeBarrier<PIPE_ALL>(); // V→S: 距离(+候选首元定位)算完才能标量读（OD-23）

        // ★H1 plane 批首坐标 stash（首 chunk 恒 chunkBase==start, ProcessPoint 传入）:
        // lane0 = 批首点, 从 UB 平面直取 3 分量入 startCoords slot0（compact 布局, 分组段消费）;
        // 零 GM 坐标访问; S SetValue 于 V→S 屏障后, HeapSort 后 S→V 屏障兜底分组段消费序
        if constexpr (WITH_XYZ) {
            if (stashStart) {
                auto startCoords = startCoordBuf_.Get<float>();
                startCoords.SetValue(0, xyzUb.GetValue(0));
                startCoords.SetValue(1, xyzUb.GetValue(static_cast<int32_t>(CHUNK)));
                startCoords.SetValue(2, xyzUb.GetValue(static_cast<int32_t>(CHUNK) * 2));
            }
        }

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
                                CacheCoordFromChunk(bestCoords, xyzUb, i);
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
                        CacheCoordFromChunk(bestCoords, xyzUb, i);
                    }
                    Reheap(bestDist, bestIdxF, static_cast<int32_t>(nsample_));
                    heapMax_ = bestDist.GetValue(0);
                }
            }
        }
        PipeBarrier<PIPE_ALL>(); // S→V: 标量读写完成后下一 chunk 的 V 才能复用 d2Buf（OD-23）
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
    // 恰为 grouped_feat 平铺偏移）; ★v2: padding 行（bestDist==1e10 ⟺ 从未插入, 位级可靠）坐标改由
    // startCoordBuf 提供（bestCoords 未触槽为陈旧脏值不消费——KAG kernel:185 假设失效修复）,
    // 特征行无需分支（idx=start 本就是合法 gather, 自动正确）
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
        auto bestDist = heap[HEAP_DIST_SLOT];

        // ① idx 就绪: bestIdxF 在 heapBuf UB（HeapSort 后 + S→V 屏障已过）, jCache 栈缓存（≤128, grouping M2 先例;
        //    免 GM idx 读——融合收益）
        int32_t jCache[TILE_ROWS_CACHE];
        for (uint32_t k = 0; k < rows; ++k) {
            jCache[k] = static_cast<int32_t>(bestIdxF.GetValue(row0 + k));
        }

        // ② feat gather: 有效行（0<=j<n）每行一次 c×dtype 拷贝（行内 c 维连续, 行间任意跳）; 无效行不搬运;
        //    ★v2 padding 行 j=start ∈ [0,n) 为合法行 → 批首点特征重复行自动产出（源 gather 语义）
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

        // ③ 无效行 V 置零 +（with_xyz）相对坐标（邻居 − 中心; 分支置零 ≡ mask 乘语义; count=8/cAlign >=8）:
        //    行三分支: 域外防御（j<0 ∨ j>=n, 含尾空批 start==n）→ 置零; v2 padding（bestDist==1e10）→
        //    坐标 = startCoords − qSlot（批首行相对坐标, 非置零——重复行语义）; 有效行 → bestCoords − qSlot
        LocalTensor<float> gxyzUb;
        if (WITH_XYZ) {
            auto bestCoords = coordBuf_.Get<float>();
            auto startCoords = startCoordBuf_.Get<float>();
            auto qSlot = qSlotBuf_.Get<float>();
            gxyzUb = gxyzQue_.AllocTensor<float>();
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                    if (bestDist.GetValue(row0 + k) == SENTINEL_DIST) {
                        // ★v2 padding 行: idx=start 合法但堆槽从未插入（1e10 严格<插入条件 ⟺）→
                        // bestCoords 为陈旧脏值不消费, 相对坐标 = 批首点 − 中心（startCoordBuf 承载）
                        Sub(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW], startCoords, qSlot, XYZ_UB_ROW);
                    } else {
                        Sub(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW],
                            bestCoords[static_cast<uint64_t>(row0 + k) * XYZ_UB_ROW], qSlot, XYZ_UB_ROW);
                    }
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

        PipeBarrier<PIPE_ALL>(); // V（无效行置零/相对坐标）→ MTE3 写回; 兼兜纯搬运段 MTE2→MTE3（OD-23）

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

        PipeBarrier<PIPE_ALL>(); // MTE3 读完成后方可释放槽位（防双缓冲槽复用竞态, OD-23）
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
    uint32_t padMode_; // 1=v2 批首 start（固定运行模式）; 0=v1 哨兵 -1（防御对照）
    bool writeIdx_;    // idx GM 写出开关（reserve0; false = OPTIONAL 裁剪, KNN 段 idx 仍恒产出于 UB）
    bool xyzPlane_;    // ★H1: xyz (3,n) 分量平面布局开关（reserve1; false = (n,3) 行主 T3-R2 兼容路径）

    GlobalTensor<float> xyzGm_;
    GlobalTensor<float> newXyzGm_;
    GlobalTensor<float> featGm_;
    GlobalTensor<int32_t> offsetGm_;
    GlobalTensor<int32_t> newOffsetGm_;
    GlobalTensor<float> groupedFeatGm_;
    GlobalTensor<int32_t> idxGm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;   // KNN 段: chunk 整块交织 xyz（槽尾 64 float GatherMask 读窗余量, R2-F1）
    TQue<TPosition::VECIN, DOUBLE_BUFFER> featQue_;  // 分组段: feat 行 tile
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> outQue_;  // KNN 段: idx 行 staging（writeIdx_ 时写 GM 仅一次）
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> gxyzQue_; // 分组段（仅 WITH_XYZ）: V-Sub 产 → MTE3 消
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> qBuf_;          // 查询点坐标段（交织 (seg,3) 驻留, 行主直读）
    TBuf<TPosition::VECCALC> d2Buf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> laneBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> heapBuf_;
    TBuf<TPosition::VECCALC> coordBuf_;      // bestCoords[128][XYZ_UB_ROW]（仅 WITH_XYZ 消费; 未触槽=陈旧脏值不消费）
    TBuf<TPosition::VECCALC> qSlotBuf_;      // 中心坐标 32B 槽（仅 WITH_XYZ）
    TBuf<TPosition::VECCALC> startCoordBuf_; // ★v2: 批首点坐标（slot0 compact 消费 + slot1-3 空批 scratch, 仅 WITH_XYZ）
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> redTmpBuf_;     // d2 链期兼任 R2-F1 解交织提取目标（门控路径消费前空闲）
    TBuf<TPosition::VECCALC> patternBuf_;    // ★R2-F1: GatherMask mod-3 位图（3 通道 × 8 word 32B 槽）

    float qx_ = 0.0f;
    float qy_ = 0.0f;
    float qz_ = 0.0f;
    float heapMax_ = 0.0f; // 堆根寄存器镜像（ProcessPoint 每点重置）

    TEventID mte2SEvtID_;
};

extern "C" __global__ __aicore__ void query_and_group(GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR feat, GM_ADDR offset,
    GM_ADDR newOffset, GM_ADDR groupedFeat, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(qagTiling, tiling);
    TPipe pipe;
    // TilingKey 分发须用 TILING_KEY_IS 宏（grouping/bev_pool_v3/KAG 先例）: ccec 依此为每个 key
    // 生成独立 kernelList 条目（_0/_1）, 运行时按 tilingKey 作为 funcEntry 查找;
    // 改用 tiling 数据运行时分支只产单入口, tilingKey=1 时报 BinaryGetFunctionByEntry failed。
    if (TILING_KEY_IS(0)) {
        QueryAndGroupKernel<false> kernel(&pipe, xyz, newXyz, feat, offset, newOffset, groupedFeat, idx, qagTiling);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        QueryAndGroupKernel<true> kernel(&pipe, xyz, newXyz, feat, offset, newOffset, groupedFeat, idx, qagTiling);
        kernel.Process();
    }
}
