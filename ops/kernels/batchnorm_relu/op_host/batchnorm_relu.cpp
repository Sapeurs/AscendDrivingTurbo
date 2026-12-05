/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingBatchnormRelu（BatchNorm 训练前向 + ReLU）融合算子 Host 侧：
 * OpDef 注册、Tiling、Shape/Dtype 推导。
 *
 * 数学语义（x 按 [N, C, inner] 解释，inner = prod(shape[2:])，参数按通道）：
 *     训练态：
 *       mean = Σx / (N*inner)；var = Σx²/(N*inner) - mean²（有偏，用于归一化）
 *       rstd = 1 / sqrt(var + eps)
 *       running_mean' = (1-m)*running_mean + m*mean
 *       running_var'  = (1-m)*running_var + m*var*(N*inner)/(N*inner-1)   # 无偏，对齐 torch
 *       save_mean = mean, save_rstd = rstd
 *       y = relu((x - mean) * rstd * gamma + beta)
 *     推理态：
 *       mean/rstd 取自 running_mean/running_var，running_*_out 原样回拷，
 *       save_mean/save_rstd 输出 running 统计量对应值。
 *
 * 切分策略（2026-11 性能优化版）：
 *   任务 = (channel, part)：单通道按「行区间」再拆 splitCore 份，任务连续均分到各核。
 *   - splitCore 由 cNum 与核数的 gcd 推导，使 cNum*splitCore 能被核数整除（负载均衡）；
 *     C=32 的点云/图像 shape 因此从"只起 32 核"变成 64 核满载。
 *   - 训练态 pass A 统计：每任务把 Σ(x-ref)、Σ(x-ref)² 写入 workspace（每任务 8 float 槽位），
 *     splitCore>1 时由 kernel 内 SyncAll 后各核自行折叠（同一 ref，数值口径与单核完全一致）。
 *   - pass B 归一化：每任务折叠自己通道的局部和 → mean/rstd → a/b，再按 tile 处理。
 *   - inner 能整行进 UB 且 inner*sizeof(T) 是 32B 整数倍时，一次 2D DataCopyPad 覆盖
 *     rowsPerTile 行（点云 inner=48 时 rowsPerTile≈80，搬运粒度从 192B 提升到 ~15KB）。
 *
 * UB 预算（每元素）：7 个 float 工作/累加buffer（28B）+ in/out 双队列（2*2*dtypeSize）；
 * 固定 buffer（标量/局部和 staging）与 TPipe 对齐由 UB_RESERVED_BYTES 预留。
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "batchnorm_relu_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t UB_RESERVED_BYTES = 28 * 1024;   // 含跨核栅障 UB（2KB+32B）
constexpr uint32_t FLOAT_SIZE = 4;
constexpr uint32_t BYTE_ALIGN_32 = 32;
constexpr int64_t TILE_ALIGN = 64;            // ReduceSum / 向量对齐
constexpr int64_t MIN_TILE_ELEMS = 512;
constexpr int64_t MAX_TILE_ELEMS = 8192;
constexpr int64_t WS_SLOT = 8;                // workspace 每任务 8 个 float（32B）
constexpr int64_t BNR_BAR_SLOT = 8;           // 跨核栅障：每核 8 个 int32（32B），追加在 userWs 末尾
constexpr int64_t MAX_SPLIT = 16;             // 单通道最多拆 16 份
constexpr int64_t MIN_ELEMS_PER_SPLIT = 256;
constexpr int64_t MAX_TASKS_PER_CORE = 32;
constexpr int64_t MAX_BLOCK_COUNT = 4095;     // DataCopyExtParams.blockCount 上限
// 整块连续（contig）路线：单核内每个元素 4 个 fp32 buffer（data / a 模板 / b 模板 / ReduceSum work），
// 通道级小 buffer（15 块 × align(C,64) float）预留固定字节
constexpr uint32_t CONTIG_CHAN_RESERVE_BYTES = 28 * 1024;   // 含跨核栅障 UB（2KB+32B）
constexpr int64_t CONTIG_MAX_CHAN = 256;      // 15*align(C,64)*4B ≤ 24KB；超过走原路径
constexpr int64_t CONTIG_MIN_ELEMS = 65536;   // 太小走原路径（启动开销已可忽略）
constexpr uint32_t MIN_DIM_NUM = 2;
constexpr uint32_t ATTR_IDX_EPSILON = 0;
constexpr uint32_t ATTR_IDX_MOMENTUM = 1;
constexpr uint32_t ATTR_IDX_IS_TRAINING = 2;
constexpr uint32_t TILING_KEY_DEFAULT = 0;

constexpr float DEFAULT_MOMENTUM = 0.1f;
constexpr float DEFAULT_EPSILON = 1e-5f;

int64_t GcdI64(int64_t a, int64_t b) {
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

int64_t AlignUpI64(int64_t x, int64_t a) {
    return (x + a - 1) / a * a;
}

// 跨核栅障 token：每次调用唯一（进程随机种子 ^ 单调序号 × 黄金比例常数），保证非 0，
// 且不会与 workspace 中上次调用残留的槽位值相等，避免栅障被误判为已到齐。
uint32_t MakeSyncToken() {
    static const uint32_t seed = []() {
        uint32_t s = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() & 0xffffffffULL);
        return s | 0x1U;
    }();
    static std::atomic<uint32_t> seq{0};
    uint32_t token = seed ^ (seq.fetch_add(1, std::memory_order_relaxed) * 2654435761U);
    return token == 0 ? 1U : token;
}

// 选择单通道拆分份数：优先取能让 cNum*S 被核数整除的最小 S（负载完全均衡），
// 但每份至少 MIN_ELEMS_PER_SPLIT 个元素、每核任务数不超过 MAX_TASKS_PER_CORE。
int64_t SelectSplit(int64_t cDim, int64_t totalM, uint32_t coreNum) {
    if (cDim <= 0 || totalM <= 0 || coreNum == 0) {
        return 1;
    }
    int64_t gcd = GcdI64(cDim, static_cast<int64_t>(coreNum));
    int64_t split = std::min(static_cast<int64_t>(coreNum) / gcd, MAX_SPLIT);

    int64_t maxByM = std::max<int64_t>(1, totalM / MIN_ELEMS_PER_SPLIT);
    split = std::min(split, maxByM);

    while (split > 1) {
        int64_t tasks = cDim * split;
        int64_t blocks = std::min(static_cast<int64_t>(coreNum), tasks);
        int64_t perCore = (tasks + blocks - 1) / blocks;
        if (perCore <= MAX_TASKS_PER_CORE) {
            break;
        }
        split /= 2;
    }
    return std::max<int64_t>(1, split);
}
} // namespace

namespace optiling {
static ge::graphStatus TilingForBatchnormRelu(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto xShapePtr = context->GetInputShape(0);
    if (xShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &xShape = xShapePtr->GetStorageShape();
    if (xShape.GetDimNum() < static_cast<size_t>(MIN_DIM_NUM)) {
        return ge::GRAPH_FAILED;
    }
    uint64_t nNum = static_cast<uint64_t>(xShape.GetDim(0));
    uint64_t cNum = static_cast<uint64_t>(xShape.GetDim(1));
    uint64_t inner = 1;
    for (size_t i = MIN_DIM_NUM; i < xShape.GetDimNum(); ++i) {
        inner *= static_cast<uint64_t>(xShape.GetDim(i));
    }

    auto xDesc = context->GetInputDesc(0);
    if (xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = xDesc->GetDataType();
    uint32_t dtypeSize = FLOAT_SIZE;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        dtypeSize = 2;
    }

    // OpDef 为绕开 ini 生成约束对参数类 I/O 声明了多 dtype，这里强制参数必须是 fp32
    for (uint32_t idx = 1; idx <= 4; ++idx) {
        auto paramDesc = context->GetInputDesc(idx);
        if (paramDesc == nullptr || paramDesc->GetDataType() != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
    }

    float eps = DEFAULT_EPSILON;
    float momentum = DEFAULT_MOMENTUM;
    bool isTraining = true;
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    const float *epsPtr = attrs->GetAttrPointer<float>(ATTR_IDX_EPSILON);
    const float *momentumPtr = attrs->GetAttrPointer<float>(ATTR_IDX_MOMENTUM);
    const bool *trainingPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_IS_TRAINING);
    if (epsPtr != nullptr) {
        eps = *epsPtr;
    }
    if (momentumPtr != nullptr) {
        momentum = *momentumPtr;
    }
    if (trainingPtr != nullptr) {
        isTraining = *trainingPtr;
    }
    if (!(eps > 0.0f)) {
        return ge::GRAPH_FAILED;
    }
    if (!(momentum >= 0.0f && momentum <= 1.0f)) {
        return ge::GRAPH_FAILED;
    }

    BatchnormReluTilingData tiling;
    tiling.set_eps(eps);
    tiling.set_momentum(momentum);
    tiling.set_isTraining(isTraining ? 1U : 0U);

    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);

    if (nNum == 0 || cNum == 0 || inner == 0) {
        // 空张量：单核直接早退
        tiling.set_nNum(static_cast<uint32_t>(nNum));
        tiling.set_cNum(static_cast<uint32_t>(cNum));
        tiling.set_inner(static_cast<uint32_t>(inner));
        tiling.set_reduceCount(static_cast<uint32_t>(nNum * inner));
        tiling.set_tileElems(static_cast<uint32_t>(TILE_ALIGN));
        tiling.set_rowsPerTile(1);
        tiling.set_rowMode(0);
        tiling.set_contigMode(0);
        tiling.set_contigRowLen(0);
        tiling.set_splitCore(1);
        tiling.set_totalTasks(0);
        tiling.set_tasksPerCore(0);
        tiling.set_tasksTail(0);
        tiling.set_usedCoreNum(1);
        tiling.set_userWsFloats(static_cast<uint32_t>(WS_SLOT + BNR_BAR_SLOT));
        tiling.set_syncToken(MakeSyncToken());
        ADD_TILING_DATA(context, tiling);
        context->SetBlockDim(1);
        context->SetTilingKey(TILING_KEY_DEFAULT);
        currentWorkspace[0] = sysWorkspaceSize + static_cast<size_t>((WS_SLOT + BNR_BAR_SLOT) * FLOAT_SIZE);
        return ge::GRAPH_SUCCESS;
    }

    // ---------------- UB 预算 → tileElems ----------------
    // 每元素：7 个 float buffer（work/sq/calc/acc/accSq/accBig/accSqBig）+ in/out 各 2 缓冲
    int64_t perElemBytes = 7 * static_cast<int64_t>(FLOAT_SIZE) + 2 * 2 * static_cast<int64_t>(dtypeSize);
    int64_t availBytes = (static_cast<int64_t>(ubSize) > static_cast<int64_t>(UB_RESERVED_BYTES))
                             ? (static_cast<int64_t>(ubSize) - static_cast<int64_t>(UB_RESERVED_BYTES))
                             : static_cast<int64_t>(UB_RESERVED_BYTES);
    int64_t tileElems = availBytes / perElemBytes;
    tileElems = tileElems / TILE_ALIGN * TILE_ALIGN;
    tileElems = std::max<int64_t>(tileElems, MIN_TILE_ELEMS);
    tileElems = std::min<int64_t>(tileElems, MAX_TILE_ELEMS);

    // ---------------- 跨行 2D tile ----------------
    // 条件：整行能进 UB；行字节数是 32B 整数倍（2D DataCopyPad 无 padding 紧排）；srcStride 不溢出
    uint64_t rowBytes = inner * dtypeSize;
    bool rowMode = (static_cast<int64_t>(inner) <= tileElems) &&
                   ((rowBytes % BYTE_ALIGN_32) == 0) &&
                   (cNum * rowBytes < (1ULL << 31));
    int64_t rowsPerTile = 1;
    if (rowMode) {
        rowsPerTile = std::min(tileElems / static_cast<int64_t>(inner), MAX_BLOCK_COUNT);
        rowsPerTile = std::max<int64_t>(rowsPerTile, 1);
    }

    // ---------------- 整块连续（contig）路线 ----------------
    // 观察：[N, C, inner] 中连续 K 个 N 行（K*C*inner 个元素）在 GM 上完全连续，
    // 因此当 C*inner 本身是 32B 整数倍时，可整块 1D 搬运，避免 inner=1 时逐元素 4B 事务。
    int64_t contigRowLen = static_cast<int64_t>(cNum) * static_cast<int64_t>(inner);
    bool contigMode = false;
    int64_t contigTileElems = tileElems;
    // 仅训练态 + fp32（通道级小向量按 fp32 常驻 UB）
    // inner == 1：a/b 模板按通道直接铺满一行（[C] → [rows, C]）。inner > 1 时行内是
    // gamma[c] 重复 inner 次，需额外的 inner 重复展开，当前未实现，故先禁用（实测会算错）。
    if (!rowMode && isTraining && inner == 1 && dtypeSize == FLOAT_SIZE &&
        static_cast<int64_t>(cNum) <= CONTIG_MAX_CHAN &&
        static_cast<int64_t>(nNum) * contigRowLen >= CONTIG_MIN_ELEMS &&
        (contigRowLen * static_cast<int64_t>(dtypeSize)) % BYTE_ALIGN_32 == 0) {
        // 每元素 4 个 fp32 buffer：data / a 模板 / b 模板 / ReduceSum work
        int64_t perElemBytesCtg = 4 * static_cast<int64_t>(FLOAT_SIZE);
        int64_t availCtg = static_cast<int64_t>(ubSize) - static_cast<int64_t>(UB_RESERVED_BYTES) -
                           static_cast<int64_t>(CONTIG_CHAN_RESERVE_BYTES);
        if (availCtg > 0) {
            int64_t t = availCtg / perElemBytesCtg / TILE_ALIGN * TILE_ALIGN;
            t = std::max<int64_t>(t, TILE_ALIGN);
            t = std::min<int64_t>(t, MAX_TILE_ELEMS);
            if (contigRowLen <= t) {
                contigMode = true;
                contigTileElems = t;
            }
        }
    }
    // 调试/对比开关：BNR_CTG_DISABLE=1 时强制回退非 contig 路线（同一份包内做 A/B 测量）
    const char* ctgDisableEnv = std::getenv("BNR_CTG_DISABLE");
    if (ctgDisableEnv != nullptr && ctgDisableEnv[0] == '1' && ctgDisableEnv[1] == '\0') {
        contigMode = false;
    }
    if (contigMode) {
        tileElems = contigTileElems;
    }

    // ---------------- 任务切分 ----------------
    int64_t totalM = static_cast<int64_t>(nNum) * static_cast<int64_t>(inner);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    if (contigMode) {
        // contig：按 N 行切核（每核连续一段行，行内是全部通道）
        // rowsPerTile 取 2 的幂：kernel 用「对半折叠加」做通道列和，级次 = log2(rows)
        int64_t rowsPerTileCtg = std::max<int64_t>(tileElems / contigRowLen, 1);
        int64_t pow2Rows = 1;
        while (pow2Rows * 2 <= rowsPerTileCtg) {
            pow2Rows *= 2;
        }
        rowsPerTileCtg = pow2Rows;
        int64_t usedCoreNum = std::max<int64_t>(1, std::min<int64_t>(static_cast<int64_t>(aivNum),
                                                                    static_cast<int64_t>(nNum)));
        int64_t ctgChanStride = AlignUpI64(contigRowLen, TILE_ALIGN);
        // workspace：每核 2 段（Σx / Σx²）通道局部和 + 末尾跨核栅障区（每核 32B）
        int64_t userWsFloats = usedCoreNum * 2 * ctgChanStride + usedCoreNum * BNR_BAR_SLOT;

        tiling.set_nNum(static_cast<uint32_t>(nNum));
        tiling.set_cNum(static_cast<uint32_t>(cNum));
        tiling.set_inner(static_cast<uint32_t>(inner));
        tiling.set_reduceCount(static_cast<uint32_t>(nNum * inner));
        tiling.set_tileElems(static_cast<uint32_t>(tileElems));
        tiling.set_rowsPerTile(static_cast<uint32_t>(rowsPerTileCtg));
        tiling.set_rowMode(0);
        tiling.set_contigMode(1);
        tiling.set_contigRowLen(static_cast<uint32_t>(contigRowLen));
        tiling.set_splitCore(1);
        tiling.set_totalTasks(static_cast<uint32_t>(usedCoreNum));
        tiling.set_tasksPerCore(0);
        tiling.set_tasksTail(0);
        tiling.set_usedCoreNum(static_cast<uint32_t>(usedCoreNum));
        tiling.set_userWsFloats(static_cast<uint32_t>(userWsFloats));
        tiling.set_syncToken(MakeSyncToken());
        ADD_TILING_DATA(context, tiling);

        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
        // 跨核栅障要求全核同波常驻，声明 batch mode（否则各核可能不同时在跑，栅障会一直等）。
        context->SetScheduleMode(1);
        context->SetTilingKey(TILING_KEY_DEFAULT);
        currentWorkspace[0] = sysWorkspaceSize + static_cast<size_t>(AlignUpI64(userWsFloats * FLOAT_SIZE, 32));
        return ge::GRAPH_SUCCESS;
    }

    int64_t splitCore = SelectSplit(static_cast<int64_t>(cNum), totalM, aivNum);
    splitCore = std::min<int64_t>(splitCore, static_cast<int64_t>(nNum)); // part 按行切，不能超过 N
    splitCore = std::max<int64_t>(splitCore, 1);
    int64_t totalTasks = static_cast<int64_t>(cNum) * splitCore;
    int64_t usedCoreNum = std::min<int64_t>(static_cast<int64_t>(aivNum), totalTasks);
    usedCoreNum = std::max<int64_t>(usedCoreNum, 1);

    int64_t tasksPerCore = totalTasks / usedCoreNum;
    int64_t tasksTail = totalTasks % usedCoreNum;
    int64_t userWsFloats = totalTasks * WS_SLOT + usedCoreNum * BNR_BAR_SLOT;

    tiling.set_nNum(static_cast<uint32_t>(nNum));
    tiling.set_cNum(static_cast<uint32_t>(cNum));
    tiling.set_inner(static_cast<uint32_t>(inner));
    tiling.set_reduceCount(static_cast<uint32_t>(nNum * inner));
    tiling.set_tileElems(static_cast<uint32_t>(tileElems));
    tiling.set_rowsPerTile(static_cast<uint32_t>(rowsPerTile));
    tiling.set_rowMode(rowMode ? 1U : 0U);
    tiling.set_contigMode(0);
    tiling.set_contigRowLen(0);
    tiling.set_splitCore(static_cast<uint32_t>(splitCore));
    tiling.set_totalTasks(static_cast<uint32_t>(totalTasks));
    tiling.set_tasksPerCore(static_cast<uint32_t>(tasksPerCore));
    tiling.set_tasksTail(static_cast<uint32_t>(tasksTail));
    tiling.set_usedCoreNum(static_cast<uint32_t>(usedCoreNum));
    tiling.set_userWsFloats(static_cast<uint32_t>(userWsFloats));
    tiling.set_syncToken(MakeSyncToken());
    ADD_TILING_DATA(context, tiling);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    if (splitCore > 1) {
        // splitCore > 1 时 kernel 在统计与归一化之间有跨核栅障；声明 batch mode 让全核同波常驻。
        context->SetScheduleMode(1);
    }
    context->SetTilingKey(TILING_KEY_DEFAULT);
    currentWorkspace[0] = sysWorkspaceSize + static_cast<size_t>(AlignUpI64(userWsFloats * FLOAT_SIZE, 32));
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForBatchnormRelu(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() < static_cast<size_t>(MIN_DIM_NUM)) {
        return ge::GRAPH_FAILED;
    }
    int64_t channel = xShape->GetDim(1);
    auto yShape = context->GetOutputShape(0);
    auto rmShape = context->GetOutputShape(1);
    auto rvShape = context->GetOutputShape(2);
    auto smShape = context->GetOutputShape(3);
    auto srShape = context->GetOutputShape(4);
    if (yShape == nullptr || rmShape == nullptr || rvShape == nullptr || smShape == nullptr || srShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    rmShape->SetDimNum(1);
    rmShape->SetDim(0, channel);
    *rvShape = *rmShape;
    *smShape = *rmShape;
    *srShape = *rmShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForBatchnormRelu(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const ge::DataType xType = context->GetInputDataType(0);
    context->SetOutputDataType(0, xType);
    for (int64_t i = 1; i < 5; ++i) {
        context->SetOutputDataType(i, ge::DT_FLOAT);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingBatchnormRelu : public OpDef {
  public:
    explicit AdDrivingBatchnormRelu(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("running_mean_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("running_var_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("save_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("save_rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // 本仓 op_build 约束：任一 I/O 声明多 dtype 时，全部 I/O 的 dtype 组合数必须一致，
        // 否则 ops-info 丢 dtype（报 "The dtype size of input[0] of op ... is 0"）。
        // 因此 x/y 声明 {fp32, fp16}，参数与统计量输出声明 {fp32, fp32}——两种合法组合为：
        //   组合0：x/y fp32 + 参数/统计量 fp32
        //   组合1：x/y fp16 + 参数/统计量 fp32（参数由 tiling 与包装层 TORCH_CHECK 强制 fp32）
        // bf16 待工具链修复后按同口径扩为 3-dtype（kernel 已模板化，无需改动）。
        this->Attr("epsilon").AttrType(OPTIONAL).Float(DEFAULT_EPSILON);
        this->Attr("momentum").AttrType(OPTIONAL).Float(DEFAULT_MOMENTUM);
        this->Attr("is_training").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_batchnorm_relu");

        this->AICore().SetTiling(optiling::TilingForBatchnormRelu);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingBatchnormRelu)
    .InferShape(InferShapeForBatchnormRelu)
    .InferDataType(InferDataTypeForBatchnormRelu);

OP_ADD(AdDrivingBatchnormRelu);
} // namespace ops
