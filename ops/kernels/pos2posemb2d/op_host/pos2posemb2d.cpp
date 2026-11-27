/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * pos2posemb2d：2D 位置正余弦编码（MV2DFusionTransformer MixedCrossAttention.pos2posemb2d）
 * 输入 pos: [..., 2] fp32（最后一维为 x/y 两列）；
 * 输出 posemb: [..., 2N] fp32，N = num_pos_feats，行内布局 = concat(emb_y, emb_x)。
 * 数学定义（与 Python 参考实现逐元素等价）：
 *   freq[k]  = temperature^(-2*floor(k/2)/N)，k ∈ [0, N)
 *   emb_y[j] = sin(y*2π*freq[j] + (j mod 2)*π/2)   （偶位 sin、奇位 cos）
 *   emb_x[j] = sin(x*2π*freq[j] + (j mod 2)*π/2)
 *   out      = concat(emb_y, emb_x)
 * scale 固定 2π（与 Python 实现一致，不作为属性）。
 */
#include "pos2posemb2d_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <math.h>
#include <algorithm>
#include <cstdio>

namespace optiling {
constexpr uint32_t SIZE_OF_FLOAT = 4;
constexpr uint32_t ALIGN_NUM = 8;         // 32B / 4B
constexpr uint32_t RESERVED_UB_FLOATS = 4096; // 预留 16KB（与 sine_positional_encoding 一致）
constexpr uint32_t MAX_NUM_POS_FEATS = 1024;
constexpr uint32_t MAX_ROWS_PER_CHUNK = 4096;

static inline uint32_t CeilU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static inline uint32_t Align8U32(uint32_t a) { return CeilU32(a, ALIGN_NUM) * ALIGN_NUM; }

static ge::graphStatus TilingForPos2posemb2d(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto posTensor = context->GetInputTensor(0);
    CHECK_NULLPTR(posTensor);
    auto posShape = posTensor->GetStorageShape();
    const size_t rank = posShape.GetDimNum();
    if (rank == 0 || posShape.GetDim(rank - 1) != 2) {
        printf("[pos2posemb2d][tiling] ERROR: last dim must be 2, rank=%zu\n", rank);
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    int32_t numPosFeatsInt = *(attrsPtr->GetAttrPointer<int32_t>(0));
    float temperature = *(attrsPtr->GetAttrPointer<float>(1));
    if (numPosFeatsInt < 2 || numPosFeatsInt > static_cast<int32_t>(MAX_NUM_POS_FEATS) ||
        (numPosFeatsInt % 2) != 0) {
        printf("[pos2posemb2d][tiling] ERROR: num_pos_feats=%d must be even in [2, %u]\n",
               numPosFeatsInt, MAX_NUM_POS_FEATS);
        return ge::GRAPH_FAILED;
    }
    if (temperature <= 0.0f) {
        printf("[pos2posemb2d][tiling] ERROR: temperature=%f must be positive\n", temperature);
        return ge::GRAPH_FAILED;
    }

    uint64_t totalRows = 1;
    for (size_t i = 0; i + 1 < rank; i++) {
        totalRows *= static_cast<uint64_t>(posShape.GetDim(i) < 0 ? 0 : posShape.GetDim(i));
    }
    if (totalRows > 0xFFFFFFFFULL) {
        printf("[pos2posemb2d][tiling] ERROR: rows=%lu overflow uint32\n",
               static_cast<unsigned long>(totalRows));
        return ge::GRAPH_FAILED;
    }
    const uint32_t M = static_cast<uint32_t>(totalRows);
    const uint32_t N = static_cast<uint32_t>(numPosFeatsInt);
    const uint32_t aN = Align8U32(N);

    auto platform = context->GetPlatformInfo();
    CHECK_NULLPTR(platform);
    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint64_t ubSize;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 分核：连续行区间，核心 i 处理 [i*rowsPerCore, min((i+1)*rowsPerCore, M))
    uint32_t usedCoreNum = 1;
    uint32_t rowsPerCore = M;
    if (M > 0 && coreNum > 1) {
        usedCoreNum = std::min(coreNum, M);
        rowsPerCore = CeilU32(M, usedCoreNum);
        usedCoreNum = CeilU32(M, rowsPerCore);
    }

    // 每核 chunk 行数：UB 预算内取值（posUB/yUB/xUB 动态 + idx/floor/freq/pari/arg 静态 5*aN）
    uint64_t ubFloats = ubSize / SIZE_OF_FLOAT;
    uint64_t dynamicBudget = 0;
    if (ubFloats > RESERVED_UB_FLOATS + static_cast<uint64_t>(5) * aN + 1024) {
        dynamicBudget = ubFloats - RESERVED_UB_FLOATS - static_cast<uint64_t>(5) * aN - 1024;
    }
    uint64_t rowsChunkU64 = dynamicBudget / (static_cast<uint64_t>(2) * aN + 2);
    if (rowsChunkU64 < 1) {
        rowsChunkU64 = 1;
    }
    if (rowsChunkU64 > MAX_ROWS_PER_CHUNK) {
        rowsChunkU64 = MAX_ROWS_PER_CHUNK;
    }
    const uint32_t rowsPerChunk = static_cast<uint32_t>(rowsChunkU64);

    printf("[pos2posemb2d] M=%u N=%u cores=%u used=%u rowsPerCore=%u rowsPerChunk=%u ub=%lu\n",
           M, N, coreNum, usedCoreNum, rowsPerCore, rowsPerChunk,
           static_cast<unsigned long>(ubSize));

    Pos2posemb2dTilingData tiling;
    tiling.set_totalRows(M);
    tiling.set_numPosFeats(N);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.set_rowsPerChunk(rowsPerChunk);
    tiling.set_lnTemp(logf(temperature));
    tiling.set_freqFactor(2.0f / static_cast<float>(N));

    context->SetBlockDim(usedCoreNum);
    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0; // kernel 不使用 workspace
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeForPos2posemb2d(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    const gert::Shape* posShape = context->GetInputShape(0);
    CHECK_NULLPTR(posShape);
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    int64_t numPosFeats = static_cast<int64_t>(*(attrsPtr->GetAttrPointer<int32_t>(0)));
    gert::Shape* outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    const size_t rank = posShape->GetDimNum();
    *outShape = *posShape;
    outShape->SetDim(rank - 1, numPosFeats * 2);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForPos2posemb2d(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AdDrivingPos2posemb2d : public OpDef {
public:
    explicit AdDrivingPos2posemb2d(const char* name) : OpDef(name)
    {
        this->Input("pos")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("posemb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_pos_feats").AttrType(REQUIRED).Int();
        this->Attr("temperature").AttrType(REQUIRED).Float();

        this->SetInferShape(ge::InferShapeForPos2posemb2d)
            .SetInferDataType(ge::InferDataTypeForPos2posemb2d);

        this->AICore().SetTiling(optiling::TilingForPos2posemb2d);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(AdDrivingPos2posemb2d);
} // namespace ops
