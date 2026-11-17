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
constexpr uint64_t CHUNK_ROWS = 64;      // kernel 单 chunk 行数（列搬运 / 常驻分段粒度）
constexpr uint64_t N_UB_MAX = 10240;     // VECTOR 路径 UB 常驻 4 数组上限（N_pad = ceil(N/64)*64）
constexpr uint64_t N_SCALAR_MAX = 65536; // SCALAR 兜底 suppB 上限（N*1B <= 64KB UB）
constexpr uint64_t WS_REGIONS = 6;       // workspace 分区数（SoA x1/x2/y1/y2/areas + codeF 预留区）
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
    // [T7-fix r14 ★] OPTIONAL attr 值与默认等值（offset=0）时指针可空（实测 T1/T2 offset=0
    // 零抑制 + T3 offset=1 正常：空指针解引用得野值→offsetF=NaN→iw/ih/union 全 0→永不抑制）。
    // 空指针按 SPEC 默认值 0 处理。
    // [T7-fix r15 ★] OPTIONAL attr 与默认等值（offset=0）不物化，GetAttrPointer 指向未初始化槽
    // （实测野值 ≤ -10 → iw/ih 钳 0 → inter/union 全 0 → 零抑制；offset=1/2 物化正常）。
    // 双保险：OpDef offset 改 REQUIRED（强制物化）+ 按 SPEC offset∈{0,1} 钳制野值回默认 0。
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

    const uint64_t n = static_cast<uint64_t>(N);
    const uint32_t nChunks = static_cast<uint32_t>((n + CHUNK_ROWS - 1) / CHUNK_ROWS);
    const uint32_t tailRows =
        (n == 0) ? 0 : static_cast<uint32_t>(n - static_cast<uint64_t>(nChunks - 1) * CHUNK_ROWS);

    BatchedNmsTilingData tiling;
    tiling.set_N(static_cast<uint32_t>(n));
    tiling.set_tailRows(tailRows);
    tiling.set_nChunks(nChunks);
    tiling.set_iouThreshold(*thrPtr);
    tiling.set_offsetF(offsetF); // [T7-fix r14] 空指针防御
    // [T7-fix r11 ★终局] VECTOR 路径退场：其 strided MTE2 列载（blockCount=rows, blockLen=4B,
    // srcStride=12B）命中原教训 OD-73①「dav_c220 本机 MTE2 2D 跨块 stride 不生效」——该破坏面
    // 使 DMA 完成跟踪失效（flag 假退休），标量流穿越全部虚设门控后在首个真 drain-wait 楔死
    // （T7 轮 0-10 共 11 轮 fault PC 取证闭环，T7 faults #1）。SCALAR 全 N 兜底为 T7 实证可用形
    // （域外 N=1/2/3 + 轮11 起 in-domain 全 N）；V 路径代码保留，待 CANN 修复后由 T8 重评重开。
    tiling.set_mode(1u);
    tiling.set_coreUsed(1u); // V1 退化式重算（OD-43）：coreUsed = min(blockDim=1, ceil(N/1)) = 1
    tiling.set_wsUserOffset(sysWorkspaceSize); // [T7-fix r9] 用户区偏移下沉 tiling（kernel 基址跳过系统区）

    // [T8-H1] SCALAR UB 常驻缓存档位门控（与 kernel Init 的 InitBuffer 分配严格同式——
    // 漂移即 UB 溢出）。预算：boxes 16B/行 + idxI32 4B/行（档1）+ supp ceil32(N) + 固定小段
    // 768B（row 64 + temp 32 + numOut 32 + keep64 64 + idx 预扫 512 + 对齐余 64）+ 安全余量。
    // [T8-O1] 余量 6144→5120：实测 ubTotal=196608（Ascend910_9382.ini），N=9058 档1需求
    // 197160 仅超 552B（0.28%）→ 落档2，idx per-pair 32B DMA 致 9058 比 8750 慢 3.3×
    // （T8 基线 PipeUtilization 实证：8750 aiv_mte2=6e-5 vs 9058/10240 aiv_mte2=0.62）。
    // 5120 后 9058 档1需求 196136 ≤ 196608（472B 余）。
    // [T8-O3] 新增档3=idx-only（4B/行）：tier1 不可达时优先 idx 缓存（wrapper 组连续喂入下
    // break-on-group-change 生效，组内对才走 box legacy DMA）；档2（boxes-only）在其后保留
    //（档3 预算恒小于档2，本 SoC 上档2 不可达，路径保留作兼容）。10240 档3需求 50112 ✓。
    uint64_t ubTotal = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotal);
    constexpr uint64_t SC_UB_RESERVE = 5120; // [T8-O1] 6144→5120（见上注）
    constexpr uint64_t SC_FIXED_BYTES = 768;
    const uint64_t suppBytes = ((n + 31) / 32) * 32;
    uint32_t scalarCache = 0;
    if (20 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 1;
    } else if (4 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 3; // [T8-O3] idx-only 档
    } else if (16 * n + suppBytes + SC_FIXED_BYTES + SC_UB_RESERVE <= ubTotal) {
        scalarCache = 2;
    }
    tiling.set_scalarCache(scalarCache);

    context->SetBlockDim(1);
    context->SetTilingKey(0);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    // 用户区 = 6 分区 × chunk 对齐行数 × 4B（SoA x1/x2/y1/y2/areas + codeF 预留；chunk 对齐保证
    // kernel 侧列搬运尾 chunk 整 256B 不出界）。SCALAR 兜底 suppB（N*1B）复用用户区头部。
    const uint64_t userBytes = WS_REGIONS * static_cast<uint64_t>(nChunks) * CHUNK_ROWS * sizeof(float);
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
