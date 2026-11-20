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
constexpr uint64_t N_SCALAR_MAX = 65536; // SCALAR 兜底 suppB 上限
constexpr uint64_t N_VEC_MAX = 12000;    // VECTOR bitmask 路径上限（掩码 N*N_pad 字节）
constexpr uint64_t W_BLOCK = 1024;       // 向量化列块宽（r7: bitmask 域 UB 充裕，恢复 1024）
constexpr uint64_t MASK_BATCH = 8;       // 掩码批处理行数（kernel 双批 ping-pong）
constexpr uint64_t MASK_ALIGN = 256;     // 掩码行宽对齐（MTE3 小块存储规避面）
constexpr uint64_t SOA_ALIGN = 8;        // SoA 列 32B 对齐（元素数粒度 8）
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

    if (n > 0 && n <= N_VEC_MAX) {
        uint64_t ubTotal = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotal);
        // [A5-opt r7] VECTOR 路径 UB 预算（与 kernel Init 分配严格同式，漂移即 UB 溢出）。
        // packed-bitmask 版：removed/maskRow 为 N_padBm 字节；W 回 1024。
        const uint64_t nPadBm = ((n + 7) / 8 + 31) / 32 * 32;
        const uint64_t suppBytesMax = ((n + 31) / 32) * 32;
        // [A5-opt r9] 块级 y-range：yRangeBuf 256B + yMergeBuf 上界（blockDim 上界 × 槽宽上界，
        // 槽宽上界 = 16 块 × 8B 上取整 32B = 128B；kernel 实际 = blockDim × ceil(nColBlocks*8/32)*32）
        const uint64_t yMergeMax = std::min<uint64_t>(coreNum, (n + 63) / 64) * 128;
        const uint64_t segOfUBytes = ((65 + n) * 2 + 31) / 32 * 32; // [A5-opt r13b] segU 全量（uint16×(65+n) 32B 上取整，与 kernel segAllB_ 一致）
        const uint64_t vecNeed = 6 * W_BLOCK * 4 * 2                 // iBufs + jBufs
                                 + 3 * W_BLOCK * 4                   // bcast + zero + off
                                 + 7 * W_BLOCK * 4                   // work
                                 + 2 * MASK_BATCH * (W_BLOCK / 8)    // maskOut ping-pong（bitmask 行）
                                 + ((W_BLOCK / 8) < 256 ? 256 : (W_BLOCK / 8)) // maskTmp（u8）
                                 + 2 * nPadBm                        // removed + maskRow（u8）
                                 + suppBytesMax                      // suppBuf（u8）
                                 + 4096                              // flagBuf
                                 + 4096                              // keepStageBuf（r5: keep 批量暂存 512×8B）
                                 + segOfUBytes                       // segOf 全量（[A5-opt r13]）
                                 + 256 + yMergeMax                   // yRange + yMerge（[A5-opt r9]）
                                 + 2048 + 1024 + 512 + 6 * 64 * 4 + 64 + 32 + 64; // row/temp/numOut/keep64/so
        if (vecNeed <= ubTotal) {
            mode = 2;
            W = static_cast<uint32_t>(W_BLOCK);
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
    // [A5-opt r7] 用户区 = [SoA 6*N_sa*4] + [packed-bitmask 掩码矩阵 N*nPadBm] + [per-core 域门
    // flags]
    //（VECTOR 路径）；nPadBm = ceil(ceil(n/8)/32)*32（与 kernel Init 严格同式）。
    // [A5-opt r9] 尾段追加 per-core per-block y-range 区：基址 = flag 区 256B 取整后（32B 对齐），
    // 尺寸 = blockDim × 槽宽（槽宽 = ceil(nColBlocks*2*4/32)*32，与 kernel yCoreStride_ 严格同式）。
    // SCALAR 路径零 workspace 依赖，仅留最小段。
    const uint64_t nPadBmU = ((n + 7) / 8 + 31) / 32 * 32;
    const uint64_t flagBytes = ((static_cast<uint64_t>(blockDim) * 32 + 255) / 256) * 256;
    const uint64_t yCoreStrideW =
        ((static_cast<uint64_t>(nColBlocks) * 2 * 4) + 31) / 32 * 32;
    const uint64_t userBytes =
        (mode == 2) ? (6 * static_cast<uint64_t>(N_sa) * 4 +
                       n * nPadBmU + flagBytes +
                       static_cast<uint64_t>(blockDim) * yCoreStrideW +
                       static_cast<uint64_t>(blockDim) * 32 + // [A5-fix r10] per-core 坐标 max 槽区
                       264 + // [A5-opt r13] 段表头区（segOn/segStart 槽位偏移，与 kernel segGm_ 基址一致）
                       ((65 + n) * 2 + 31) / 32 * 32) // [A5-opt r13b] segU 全量（32B 上取整，MTE pad 兜底）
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
        // [A5-opt r9-fit] 第 4 输入 score_order（int32, (N,)）：与 r13 csrc 的 4 输入 aclnn
        // 契约对齐（EXEC_NPU_CMD 按位置传参：输入→attr→输出，缺位即 keepOut 槽错位 →
        // EZ1001 keepOut != nullptr）。本实现 kernel 不消费（VECTOR 两阶段按 (idx asc,
        // score desc) 输入序自算掩码；csrc N>MAX 分支亦传占位张量），仅占位对齐参数表。
        this->Input("score_order")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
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
