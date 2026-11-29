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
constexpr uint64_t MAX_GROUP_CAP = 12000; // [V2] mode=4 per-group budget (mirror of kernel)
constexpr uint64_t MODE4_N_MAX = 1 << 20; // [V2] mode=4 global N cap (1M)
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
    if (static_cast<uint64_t>(N) > MODE4_N_MAX) { // [V2] mode=4 extends range to 1M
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
        const uint64_t vecNeed = 6 * CHUNK_ROWS * 4                  // iBufs（[opt-ub] 每 chunk 仅 64 行，按 CHUNK 分配）
                                 + 6 * W_BLOCK * 4                   // jBufs
                                 + 1 * W_BLOCK * 4                   // zeroAll（[opt-scalar-fuse] 移除 bcast/offAll）
                                 + 7 * W_BLOCK * 4                   // work
                                 + 2 * MASK_BATCH * (W_BLOCK / 8)    // maskOut ping-pong（bitmask 行）
                                 + ((W_BLOCK / 8) < 256 ? 256 : (W_BLOCK / 8)) // maskTmp（u8）
                                 + 3 * nPadBm                        // removed + maskRow + prefetch（u8）
                                 + MASK_BATCH * (W_BLOCK / 8)        // accBuf（[opt-acczero] 零掩码累加器）
                                 + suppBytesMax                      // suppBuf（u8；mode=2 域门回退 ScalarProcess 仍需）
                                 + 4096                              // flagBuf
                                 + 4096                              // keepStageBuf（r5: keep 批量暂存 512×8B）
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

    // [V2] mode=4: N>N_VEC_MAX -> group-parallel vector path (SCALAR>12000 was broken)
    if (n > N_VEC_MAX) {
        mode = 4;
        W = static_cast<uint32_t>(W_BLOCK);
        nColBlocks = static_cast<uint32_t>((MAX_GROUP_CAP + W_BLOCK - 1) / W_BLOCK);
        N_sa = static_cast<uint32_t>((MAX_GROUP_CAP + SOA_ALIGN - 1) / SOA_ALIGN * SOA_ALIGN);
        N_pad = static_cast<uint32_t>((MAX_GROUP_CAP + MASK_ALIGN - 1) / MASK_ALIGN * MASK_ALIGN);
        const uint64_t tv = std::min<uint64_t>(coreNum, std::max<uint64_t>(1, (n + CHUNK_ROWS - 1) / CHUNK_ROWS));
        blockDim = static_cast<uint32_t>(tv);
        rowsPerCore = static_cast<uint32_t>((n + tv - 1) / tv);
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
    // [u8-probe] offset=77 魔数触发原语探测模式（正常 offset∈{0,1} 恒为 0，UT 不受影响）
    tiling.set_probeMode((offsetPtr != nullptr && *offsetPtr == 77) ? 1u : 0u);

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
    // flags]（VECTOR 路径）；nPadBm = ceil(ceil(n/8)/32)*32（与 kernel Init 严格同式）。
    // SCALAR 路径零 workspace 依赖，仅留最小段。
    const uint64_t nPadBmU = ((n + 7) / 8 + 31) / 32 * 32;
    const uint64_t flagBytes = ((static_cast<uint64_t>(blockDim) * 32 + 255) / 256) * 256;
    const uint64_t grpSA = (MAX_GROUP_CAP + SOA_ALIGN - 1) / SOA_ALIGN * SOA_ALIGN;
    const uint64_t grpPadBm = ((MAX_GROUP_CAP + 7) / 8 + 31) / 32 * 32;
    const uint64_t slot4 = 6 * grpSA * 4 + MAX_GROUP_CAP * grpPadBm; // [V2] per-core soa+mask
    const uint64_t userBytes =
        (mode == 2) ? (6 * static_cast<uint64_t>(N_sa) * 4 + n * nPadBmU + flagBytes)
        : (mode == 4) ? (static_cast<uint64_t>(blockDim) * slot4 +
                         static_cast<uint64_t>(blockDim) * (64 + 8) + 4096)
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
