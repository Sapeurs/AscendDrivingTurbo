/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "batched_nms_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t CHUNK_ROWS = 64;      // SCALAR 兜底搬运粒度
constexpr uint64_t N_SCALAR_MAX = 65536; // 契约 N 上限（SCALAR 兜底 suppB 上限）
constexpr uint64_t N_VEC_MAX = 65536;    // [两级掩码] VECTOR 路径上限：条带缓冲 min(N,stripe)*N_pad，O(N) 常数
constexpr uint64_t W_BLOCK = 1024;       // 向量化列块宽
constexpr uint64_t MASK_BATCH = 8;       // 掩码批处理行数（kernel 双批 ping-pong）
constexpr uint64_t MASK_ALIGN = 256;     // 掩码行宽对齐（MTE3 小块存储规避面）
constexpr uint64_t SOA_ALIGN = 8;        // SoA 列 32B 对齐（元素数粒度 8）
constexpr uint64_t STRIPE_ROWS = 1024;            // [两级掩码] 条带行数下限（自适应，见 TilingForBatchedNms）
constexpr uint64_t STRIPE_CAP_BYTES = 64 << 20;    // [自适应条带] GM 条带缓冲预算（条带行数放大上限）
} // namespace

namespace optiling {
static ge::graphStatus TilingForBatchedNms(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto boxesShape = context->GetRequiredInputShape(0);
    CHECK_NULLPTR(boxesShape);
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const float *thrPtr = attrsPtr->GetAttrPointer<float>(0);
    const int64_t *offsetPtr = attrsPtr->GetAttrPointer<int64_t>(1);
    CHECK_NULLPTR(thrPtr);
    // [T7-fix r14/r15] OPTIONAL attr 与默认等值不物化时指针可空/野值，双保险按 SPEC 钳回 0
    float offsetF = 0.0f;
    if (offsetPtr != nullptr) {
        const int64_t v = *offsetPtr;
        offsetF = static_cast<float>((v == 0 || v == 1) ? v : 0);
    }

    auto storageShape = boxesShape->GetStorageShape();
    const int64_t N = storageShape.GetDim(0);
    if (N < 0) {
        return ge::GRAPH_FAILED;
    }
    if (static_cast<uint64_t>(N) > N_SCALAR_MAX) {
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();

    const uint64_t n = static_cast<uint64_t>(N);
    const uint32_t nChunks = static_cast<uint32_t>((n + CHUNK_ROWS - 1) / CHUNK_ROWS);
    const uint32_t tailRows =
        (n == 0) ? 0 : static_cast<uint32_t>(n - static_cast<uint64_t>(nChunks - 1) * CHUNK_ROWS);

    uint32_t mode = 1;
    uint32_t blockDim = 1;
    uint32_t rowsPerCore = 0;
    uint32_t W = 0;
    uint32_t nColBlocks = 0;
    uint32_t N_sa = 0;
    uint32_t N_pad = 0;
    uint32_t stripeRows = 0;

    if (n > 0 && n <= N_VEC_MAX) {
        uint64_t ubTotal = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotal);
        // [两级掩码] VECTOR 路径 UB 预算：单 pool 分相别名（阶段A 向量计算缓冲 / 阶段B
        // removed+maskRow / SCALAR 回退 supp），pool 取三者最大值。
        // 与 kernel Init 的 vecPool_ 分配严格同式，漂移即 UB 溢出。
        const uint64_t nPad = (n + MASK_ALIGN - 1) / MASK_ALIGN * MASK_ALIGN;
        // [自适应条带] 条带缓冲驻 GM（非 UB 常驻），按 64MiB 预算放大条带行数压缩条带数，
        // 摊薄阶段A列重载倍数（N=9058: 9→2 条带；N=20480: 20→7 条带）。
        // 取 256 倍数（kernel base 尾块恒等式 / remBytes ≤ remRead 预留的参数化前提）；
        // 下限 STRIPE_ROWS，n ≤ 下限时取下限（单条带，等价旧行为）。
        uint64_t stripeAdapt = std::min<uint64_t>(n, STRIPE_CAP_BYTES / nPad);
        stripeAdapt = stripeAdapt / MASK_ALIGN * MASK_ALIGN;
        if (stripeAdapt < STRIPE_ROWS) {
            stripeAdapt = STRIPE_ROWS;
        }
        const uint64_t aBytes = 6 * W_BLOCK * 4 * 2      // iBufs + jBufs
                                + 3 * W_BLOCK * 4        // bcast + zero + off
                                + 7 * W_BLOCK * 4        // work
                                + 2 * MASK_BATCH * W_BLOCK // maskOut ping-pong
                                + W_BLOCK                // maskTmp
                                + stripeAdapt;           // remRead（条带 skip 读缓冲，字节 = stripeRows）
        const uint64_t bBytes = 2 * nPad;                // removed + maskRow（与阶段A别名，分相使用）
        const uint64_t suppBytes = (n + 31) / 32 * 32;   // SCALAR 回退 supp 视图（别名同上）
        const uint64_t poolBytes = std::max(std::max(aBytes, bBytes), suppBytes);
        const uint64_t vecNeed = poolBytes
                                 + CHUNK_ROWS * 16 + CHUNK_ROWS * 8 + 6 * CHUNK_ROWS * 4 // soaBuild 三件
                                 + 4096                  // flagBuf（blockDim*32B 槽位，≤128 核）
                                 + 64 + 256 + 32 + 64    // row/temp/numOut/keep64 公共小件
                                 + 2048;                 // 余量
        if (vecNeed <= ubTotal) {
            mode = 2;
            W = static_cast<uint32_t>(W_BLOCK);
            stripeRows = static_cast<uint32_t>(stripeAdapt);
            nColBlocks = static_cast<uint32_t>((n + W_BLOCK - 1) / W_BLOCK);
            // 分核：目标每核约 64 行，最多用满 GetCoreNumAiv() 个核；
            // rowsPerCore 上取整到 8 保证 SoA 行首 32B 对齐；rpc 可 > W（kernel 按行子块循环承载）
            const uint64_t targetCores = std::min<uint64_t>(coreNum, (n + 63) / 64);
            const uint64_t rpcRaw = (targetCores < 1) ? n : ((n + targetCores - 1) / targetCores);
            const uint64_t rpc = (rpcRaw + SOA_ALIGN - 1) / SOA_ALIGN * SOA_ALIGN;
            blockDim = static_cast<uint32_t>((n + rpc - 1) / rpc);
            if (blockDim < 1) {
                blockDim = 1;
            }
            rowsPerCore = static_cast<uint32_t>(rpc);
            N_sa = static_cast<uint32_t>((n + SOA_ALIGN - 1) / SOA_ALIGN * SOA_ALIGN);
            N_pad = static_cast<uint32_t>((n + MASK_ALIGN - 1) / MASK_ALIGN * MASK_ALIGN);
        }
    }

    BatchedNmsTilingData tiling;
    tiling.set_N(static_cast<uint32_t>(n));
    tiling.set_N_pad(N_pad);
    tiling.set_N_sa(N_sa);
    tiling.set_nColBlocks(nColBlocks);
    tiling.set_W(W);
    tiling.set_blockDim(blockDim);
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.set_stripeRows(stripeRows);
    tiling.set_iouThreshold(*thrPtr);
    tiling.set_offsetF(offsetF);
    tiling.set_mode(mode);
    tiling.set_nChunks(nChunks);
    tiling.set_tailRows(tailRows);

    // SCALAR 兜底 UB 常驻缓存档位（仅 mode==1 时 kernel 消费）
    uint64_t ubTotal = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotal);
    constexpr uint64_t SC_UB_RESERVE = 5120;
    constexpr uint64_t SC_FIXED_BYTES = 768;
    const uint64_t suppBytes = ((n + 31) / 32) * 32;
    uint32_t scalarCache = 0;
    if (20 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 1;
    } else if (4 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 3;
    } else if (16 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 2;
    }
    tiling.set_scalarCache(scalarCache);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    // 用户区 = [SoA 6*N_sa*4] + [掩码条带 min(N,stripe)*N_pad] + [removedGM N_pad] + [域门 flags]
    // （VECTOR 两级路径）；SCALAR 路径零 workspace 依赖，仅留最小段。
    // removedGM 区宽取 N_pad（256 对齐）：条带零化/镜像写按 256B 尾对齐不出界。
    const uint64_t maskRows = (n < stripeRows) ? n : stripeRows;
    const uint64_t flagBytes = ((static_cast<uint64_t>(blockDim) * 32 + 255) / 256) * 256;
    const uint64_t userBytes = (mode == 2)
        ? (6 * static_cast<uint64_t>(N_sa) * 4 + maskRows * N_pad + N_pad + flagBytes)
        : 1024;
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize) + userBytes;

    ADD_TILING_DATA(context, tiling);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForBatchedNms(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    CHECK_NULLPTR(context->GetInputShape(0));
    const int64_t N = context->GetInputShape(0)->GetDim(0);
    gert::Shape *keepShape = context->GetOutputShape(0);
    CHECK_NULLPTR(keepShape);
    keepShape->SetDimNum(1);
    keepShape->SetDim(0, N);
    gert::Shape *numOutShape = context->GetOutputShape(1);
    CHECK_NULLPTR(numOutShape);
    numOutShape->SetDimNum(1);
    numOutShape->SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForBatchedNms(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_INT64);
    context->SetOutputDataType(1, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class BatchedNms : public OpDef {
  public:
    explicit BatchedNms(const char *name) : OpDef(name) {
        this->Input("boxes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scores")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("idxs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("iou_threshold").AttrType(REQUIRED).Float();
        this->Attr("offset").AttrType(REQUIRED).Int(); // [T7-fix r15] OPTIONAL→REQUIRED（防默认等值不物化）

        this->Output("keep")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("num_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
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
            .ExtendCfgInfo("opFile.value", "batched_nms");

        this->AICore().SetTiling(optiling::TilingForBatchedNms);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(BatchedNms).InferShape(InferShapeForBatchedNms).InferDataType(InferDataTypeForBatchedNms);

OP_ADD(BatchedNms);
} // namespace ops
