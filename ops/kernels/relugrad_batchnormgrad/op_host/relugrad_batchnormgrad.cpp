/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * ReluGrad + BatchNormGradV3(training) 融合算子 Host 侧：OpDef 注册、Tiling、Shape/Dtype 推导。
 *
 * 融合语义（C 为 dim 1，m 为每通道元素数）：
 *     masked_dy   = grad_relu_out * (relu_out > 0)
 *     xhat        = (x - save_mean) * save_rstd
 *     sum_dy      = Σ masked_dy
 *     sum_dy_xhat = Σ (masked_dy * xhat)
 *     dx          = weight * save_rstd * (masked_dy - sum_dy/m - xhat * sum_dy_xhat/m)
 *     dweight     = sum_dy_xhat
 *     dbias       = sum_dy
 * running_mean / running_var 仅为对齐调用方签名保留，训练反向不使用。
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "relugrad_batchnormgrad_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t INPUT_IDX_X = 2;
constexpr uint32_t INPUT_IDX_WEIGHT = 3;
constexpr uint32_t FLOAT_SIZE = 4;
// UB 预留：kernel 侧固定小 buffer（param/total/red/partial/scalar/mask ≈ 16KB）+ TPipe 对齐 + 安全余量
// 取 26KB：192KB UB 下 tileElems = floor((192K-26K)*8/353) = 3840，正好让 bDim=1920 也能跨 2 行
constexpr uint32_t UB_RESERVED_BYTES = 26 * 1024;
// 每个元素的 UB 预算（字节 × 8，避免浮点）：
//   3 个输入 queue × 2 缓冲 = 24B，dx queue = 4B，tmp/accDy/accX/reduceWork = 16B，mask 1bit ≈ 0.125B
//   => 44.125 B/元素
constexpr uint32_t TILE_BYTES_PER_ELEM_X8 = 44 * 8 + 1; // 353 / 8 = 44.125
// route 3（UCache）每元素预算：3 输入 queue×2=24B + dx queue×2=8B + cvt=4B
//   + accDy/accX=8B + reduceWork=4B + mask 1bit=0.125B => 48.125B
constexpr uint32_t CACHE_PER_ELEM_X8 = 48 * 8 + 1;      // 385 / 8 = 48.125
constexpr uint32_t CACHE_FIXED_BYTES = 8 * 1024;       // route3 固定 buffer（param/scalar/chanOut/mask/对齐）
constexpr uint32_t CACHE_SAFE_BYTES = 8 * 1024;         // TPipe 对齐 + 余量
constexpr int64_t MIN_CACHE_TILE = 1024;                 // cache 路径最小 tile（4KB），低于此值不启用
constexpr uint32_t TILE_ALIGN = 64;      // Compare count 需 256B(64 float) 对齐
constexpr uint32_t MIN_TILE_ELEMS = 512;
constexpr uint32_t MAX_TILE_ELEMS = 8192;
constexpr int64_t WS_SLOT = 8;           // workspace 每个 (channel, split) 局部和占用 8 个 float（32B）
constexpr int64_t MAX_SPLIT = 16;        // 单通道最多拆 16 份
constexpr int64_t MIN_ELEMS_PER_SPLIT = 256;
constexpr int64_t MAX_TASKS_PER_CORE = 32;
constexpr int64_t MAX_MASK_WS_FLOATS = 64LL * 1024 * 1024; // mask 区上限 256MB
constexpr uint32_t MIN_DIM_NUM = 2;
constexpr uint32_t TILING_KEY_DEFAULT = 0;

// route 路由：1=行优先 2D 跨行 tile；2=按 a 行连续切核（点云）；3=逐通道 UCache
constexpr int64_t ROUTE_ROW_2D = 1;
constexpr int64_t ROUTE_CONTIG = 2;
constexpr int64_t ROUTE_CACHED = 3;
// route 2 仅在“一整行 [C, bDim] 能放进 UB”时启用：bDim 小（≤256）、8 对齐、C ≤ 128、aDim 够分核
constexpr int64_t CONTIG_MAX_BDIM = 256;
constexpr int64_t CONTIG_MAX_CDIM = 128;
} // namespace

namespace {
int64_t GcdI64(int64_t a, int64_t b) {
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

// 选择单通道拆分份数：优先取能让 cDim * S 被核数整除的最小 S（负载完全均衡），
// 但每份至少 MIN_ELEMS_PER_SPLIT 个元素，且每核任务数不超过 MAX_TASKS_PER_CORE（控制任务切换开销）。
int64_t SelectSplit(int64_t cDim, int64_t totalM, uint32_t coreNum) {
    if (cDim <= 0 || totalM <= 0 || coreNum == 0) {
        return 1;
    }
    int64_t gcd = GcdI64(cDim, static_cast<int64_t>(coreNum));
    int64_t split = static_cast<int64_t>(coreNum) / gcd;
    split = std::min(split, MAX_SPLIT);

    int64_t maxByM = std::max<int64_t>(1, totalM / MIN_ELEMS_PER_SPLIT);
    split = std::min(split, maxByM);

    while (split > 1) {
        int64_t tasks = cDim * split;
        int64_t blocks = std::min<int64_t>(static_cast<int64_t>(coreNum), tasks);
        int64_t perCore = (tasks + blocks - 1) / blocks;
        if (perCore <= MAX_TASKS_PER_CORE) {
            break;
        }
        split /= 2;
    }
    return std::max<int64_t>(1, split);
}

int64_t AlignUpI64(int64_t x, int64_t a) { return (x + a - 1) / a * a; }

// 镜像 kernel route1 的 tile 循环，返回 [begin,end) 内产生多少个 tile。
// 注意 begin 可能落在行中间（split 分段），必须按真实 begin 计算，不能用“从 0 开始”的长度近似。
int64_t CountRoute1TilesRange(int64_t begin, int64_t end, int64_t bDim, int64_t rowStride,
    int64_t tileElems, int64_t rowsPerTile) {
    if (end <= begin || bDim <= 0) {
        return 0;
    }
    bool rowMode = (bDim <= tileElems);
    int64_t pos = begin;
    int64_t tiles = 0;
    int64_t guard = 0;
    while (pos < end) {
        if (++guard > 10000000) { // 防御：逻辑异常时不挂死 tiling
            break;
        }
        int64_t aIndex = pos / bDim;
        int64_t bOffset = pos - aIndex * bDim;
        int64_t remainInRow = bDim - bOffset;
        if (rowMode && bOffset == 0) {
            int64_t rows = std::min((end - pos) / bDim, rowsPerTile);
            if (rows > 0) {
                ++tiles;
                pos += rows * bDim;
                continue;
            }
        }
        if (rowMode) {
            int64_t len = std::min(remainInRow, end - pos);
            ++tiles;
            pos += len;
        } else {
            int64_t len = std::min(remainInRow, std::min(end - pos, tileElems));
            ++tiles;
            pos += len;
        }
    }
    return tiles;
}

// route3（UCache）单 tile 元素数：按 cache 后的剩余 UB 反算
int64_t CalcCacheTile(uint64_t ubSize, int64_t cacheBytes) {
    int64_t avail = static_cast<int64_t>(ubSize) - cacheBytes -
                    static_cast<int64_t>(CACHE_FIXED_BYTES) - static_cast<int64_t>(CACHE_SAFE_BYTES);
    if (avail <= 0) {
        return 0;
    }
    int64_t t = avail * 8 / static_cast<int64_t>(CACHE_PER_ELEM_X8);
    t = t / TILE_ALIGN * TILE_ALIGN;
    t = t / 8 * 8;
    return std::min<int64_t>(std::max<int64_t>(t, 0), MAX_TILE_ELEMS);
}
} // namespace

namespace optiling {
static ge::graphStatus TilingForRelugradBatchnormgrad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto xTensor = context->GetInputTensor(INPUT_IDX_X);
    if (xTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto storageShape = xTensor->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());
    if (dimNum < static_cast<int64_t>(MIN_DIM_NUM)) {
        return ge::GRAPH_FAILED;
    }

    int64_t aDim = storageShape.GetDim(0);
    int64_t cDim = storageShape.GetDim(1);
    int64_t bDim = 1;
    for (int64_t i = MIN_DIM_NUM; i < dimNum; ++i) {
        bDim *= storageShape.GetDim(i);
    }
    int64_t totalM = aDim * bDim;

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t availBytes = ubSize > UB_RESERVED_BYTES ? ubSize - UB_RESERVED_BYTES : UB_RESERVED_BYTES;
    int64_t baseTileElems = static_cast<int64_t>(availBytes * 8 / TILE_BYTES_PER_ELEM_X8);
    baseTileElems = baseTileElems / TILE_ALIGN * TILE_ALIGN;
    baseTileElems = std::min<int64_t>(std::max<int64_t>(baseTileElems, MIN_TILE_ELEMS), MAX_TILE_ELEMS);

    int64_t splitCore = SelectSplit(cDim, totalM, coreNum);
    int64_t totalTasks = (cDim > 0 && totalM > 0) ? cDim * splitCore : 0;

    // ---------------- route 3（UCache）可行性 ----------------
    int64_t cacheTile2 = 0;
    int64_t cacheTile1 = 0;
    int64_t cacheBytes2 = 0;
    int64_t cacheBytes1 = 0;
    int64_t cacheElems = 0;
    bool cacheGeom = (totalM > 0) && (cDim > 0) && (bDim > 0) && (bDim % 8 == 0) &&
                     (cDim >= static_cast<int64_t>(coreNum));
    if (cacheGeom) {
        cacheElems = totalM + 64;   // Compare padding / 尾 tile 余量
        cacheBytes2 = AlignUpI64(cacheElems * 4, 32) * 2; // dyhat + xmu (fp32)
        cacheBytes1 = AlignUpI64(cacheElems * 4, 32);     // dyhat only
        cacheTile2 = CalcCacheTile(ubSize, cacheBytes2);
        cacheTile1 = CalcCacheTile(ubSize, cacheBytes1);
    }
    // cache 模式：2 = 缓存 dyhat + xmu（4N），1 = 只缓存 dyhat（5N），0 = 不启用
    int64_t cacheMode = 0;
    if (cacheGeom) {
        if (cacheTile2 >= MIN_CACHE_TILE) {
            cacheMode = 2;
        } else if (cacheTile1 >= MIN_CACHE_TILE) {
            cacheMode = 1;
        }
    }

    // ---------------- route 选择 ----------------
    // route 2：每个核负责一段连续 a 行（[rows, C, bDim] 在 GM 上完全连续），
    //          最后按通道做一次跨核归约。只用于 C*bDim 能整体放进 UB 的窄行形态（点云）。
    //          bDim*255 >= tileElems 保证末尾 ReduceSum(AR) 的行数 rows*C ≤ 255（单指令 repeat 上限）。
    bool contigOk = (totalM > 0) && (cDim > 0) && (bDim > 0) && (bDim % 8 == 0) &&
                    (bDim <= CONTIG_MAX_BDIM) && (cDim <= CONTIG_MAX_CDIM) &&
                    (cDim * bDim <= static_cast<int64_t>(baseTileElems)) &&
                    (bDim * 255 >= static_cast<int64_t>(baseTileElems)) &&
                    (aDim >= static_cast<int64_t>(coreNum));
    int64_t route = contigOk ? ROUTE_CONTIG : ROUTE_ROW_2D;
    if (cacheMode > 0) {
        route = ROUTE_CACHED;
    }

    int64_t blocks = 1;
    int64_t tileElems = baseTileElems;
    if (route == ROUTE_CACHED) {
        splitCore = 1;                            // cache 路径要求通道不跨核
        totalTasks = cDim;
        blocks = std::min<int64_t>(static_cast<int64_t>(coreNum), cDim);
        tileElems = (cacheMode == 2) ? cacheTile2 : cacheTile1;
    } else if (route == ROUTE_CONTIG) {
        // 所有 AIV 核都要参与 SyncAll（rows==0 的核也要进）
        blocks = static_cast<int64_t>(coreNum);
    } else {
        blocks = (totalTasks > 0) ? std::min<int64_t>(static_cast<int64_t>(coreNum), totalTasks) : 1;
    }
    blocks = std::max<int64_t>(blocks, 1);

    // ---------------- mask 落盘（pass2 不再读 y）----------------
    // 只对 route1（图像）开启：pass1 把 Compare 得到的 1bit mask 按 tile 写入 workspace，pass2 读回。
    int64_t maskMode = 0;
    int64_t maskTiles = 0;
    int64_t maskSlotFloats = 0;
    if (route == ROUTE_ROW_2D && totalTasks > 0) {
        maskSlotFloats = AlignUpI64(tileElems / 8, 32) / 4;
        if (maskSlotFloats < 8) {
            maskSlotFloats = 8;
        }
        int64_t rowStride = AlignUpI64(bDim, 8);
        int64_t rowsPerTile = (bDim <= tileElems) ?
            std::min<int64_t>(std::max<int64_t>(tileElems / rowStride, 1), 4095) : 1;
        for (int64_t part = 0; part < splitCore; ++part) {
            int64_t begin = totalM * part / splitCore;
            int64_t end = totalM * (part + 1) / splitCore;
            int64_t tiles = CountRoute1TilesRange(begin, end, bDim, rowStride, tileElems, rowsPerTile);
            maskTiles = std::max<int64_t>(maskTiles, tiles);
        }
        if (maskTiles > 0) {
            maskMode = 1;
        }
    }

    int64_t tasksPerCore = (totalTasks > 0) ? totalTasks / blocks : 0;
    int64_t tasksTail = (totalTasks > 0) ? totalTasks % blocks : 0;
    int64_t redPerCore = (cDim > 0) ? cDim / blocks : 0;
    int64_t redTail = (cDim > 0) ? cDim % blocks : 0;

    // ---------------- workspace ----------------
    size_t partials = 0;
    size_t totals = 0;
    if (route == ROUTE_CACHED) {
        maskMode = 0;
        maskTiles = 0;
        maskSlotFloats = 0;
    } else if (route == ROUTE_CONTIG) {
        // route2 每核局部和按对齐行距 2*AlignUpI64(cDim,8) 落盘（与 kernel 侧 cDimAlign_ 一致）
        partials = static_cast<size_t>(blocks) * 2 * static_cast<size_t>(AlignUpI64(cDim, 8));
    } else {
        partials = static_cast<size_t>(totalTasks * WS_SLOT);
        totals = static_cast<size_t>(2 * cDim);
    }
    size_t maskWsOffset = static_cast<size_t>(AlignUpI64(static_cast<int64_t>(partials + totals), 8));
    size_t maskWsFloats = 0;
    if (maskMode) {
        size_t tilesTotal = static_cast<size_t>(totalTasks) * static_cast<size_t>(maskTiles);
        maskWsFloats = tilesTotal * static_cast<size_t>(maskSlotFloats);
        if (maskWsFloats > static_cast<size_t>(MAX_MASK_WS_FLOATS)) {
            maskMode = 0;
            maskWsFloats = 0;
        }
    }
    size_t userWsFloats = maskWsOffset + maskWsFloats;

    RelugradBatchnormgradTilingData tiling;
    tiling.set_aDim(aDim);
    tiling.set_bDim(bDim);
    tiling.set_cDim(cDim);
    tiling.set_totalM(totalM);
    tiling.set_splitCore(splitCore);
    tiling.set_totalTasks(totalTasks);
    tiling.set_tasksPerCore(tasksPerCore);
    tiling.set_tasksTail(tasksTail);
    tiling.set_redPerCore(redPerCore);
    tiling.set_redTail(redTail);
    tiling.set_tileElems(tileElems);
    tiling.set_route(route);
    tiling.set_usedCores(blocks);
    tiling.set_cacheMode(cacheMode);
    tiling.set_cacheElems(cacheElems);
    tiling.set_maskMode(maskMode);
    tiling.set_maskSlotFloats(maskSlotFloats);
    tiling.set_maskTiles(maskTiles);
    tiling.set_maskWsOffset(static_cast<int64_t>(maskWsOffset));
    tiling.set_wsPartFloats(static_cast<int64_t>(partials));
    tiling.set_userWsFloats(static_cast<int64_t>(userWsFloats));
    ADD_TILING_DATA(context, tiling);

    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(TILING_KEY_DEFAULT);

    size_t userWsBytes = userWsFloats * FLOAT_SIZE;
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize + userWsBytes;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForRelugradBatchnormgrad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto xShape = context->GetInputShape(INPUT_IDX_X);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto weightShape = context->GetInputShape(INPUT_IDX_WEIGHT);
    if (weightShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto dxShape = context->GetOutputShape(0);
    auto dweightShape = context->GetOutputShape(1);
    auto dbiasShape = context->GetOutputShape(2);
    if (dxShape == nullptr || dweightShape == nullptr || dbiasShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *dxShape = *xShape;
    *dweightShape = *weightShape;
    *dbiasShape = *weightShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForRelugradBatchnormgrad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const auto inputDtype = context->GetInputDataType(INPUT_IDX_X);
    context->SetOutputDataType(0, inputDtype);
    context->SetOutputDataType(1, context->GetInputDataType(INPUT_IDX_WEIGHT));
    context->SetOutputDataType(2, context->GetInputDataType(INPUT_IDX_WEIGHT));
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingRelugradBatchnormgrad : public OpDef {
  public:
    explicit AdDrivingRelugradBatchnormgrad(const char *name) : OpDef(name) {
        this->Input("grad_relu_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("relu_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("running_var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("save_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("save_rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("dx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dweight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dbias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_relugrad_batchnormgrad");

        this->AICore().SetTiling(optiling::TilingForRelugradBatchnormgrad);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingRelugradBatchnormgrad)
    .InferShape(InferShapeForRelugradBatchnormgrad)
    .InferDataType(InferDataTypeForRelugradBatchnormgrad);

OP_ADD(AdDrivingRelugradBatchnormgrad);
} // namespace ops
