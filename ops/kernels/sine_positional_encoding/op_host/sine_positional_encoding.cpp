/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "sine_positional_encoding_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <math.h>
#include <algorithm>
#include <cstdio>

namespace optiling {
constexpr uint32_t RESERVED_UB_SIZE = 16 * 1024;
constexpr uint32_t SIZE_OF_FLOAT = 4;
constexpr uint32_t ALIGN_NUM = 8; // 32B / 4B
constexpr uint32_t BIG_TILE_NUM = 3; // E(embed), M(mul), S(sin/cos output)

static inline uint32_t CeilU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static inline uint32_t Align8U32(uint32_t a) { return CeilU32(a, ALIGN_NUM) * ALIGN_NUM; }

static ge::graphStatus TilingFuncForSinePositionalEncoding(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto platform = context->GetPlatformInfo();
    CHECK_NULLPTR(platform);
    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint64_t ubSize;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto maskPtr = context->GetInputTensor(0);
    CHECK_NULLPTR(maskPtr);
    auto maskShape = maskPtr->GetStorageShape();
    uint32_t B = static_cast<uint32_t>(maskShape.GetDim(0));
    uint32_t H = static_cast<uint32_t>(maskShape.GetDim(1));
    uint32_t W = static_cast<uint32_t>(maskShape.GetDim(2));

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    uint32_t numFeats = static_cast<uint32_t>(*(attrsPtr->GetAttrPointer<int32_t>(0)));
    float temperature = *(attrsPtr->GetAttrPointer<float>(1));
    float scale = *(attrsPtr->GetAttrPointer<float>(2));
    float offset = *(attrsPtr->GetAttrPointer<float>(3));
    float eps = *(attrsPtr->GetAttrPointer<float>(4));
    bool normalize = *(attrsPtr->GetAttrPointer<bool>(5));

    uint32_t alignedW = Align8U32(W);
    uint32_t alignedNumFeats = Align8U32(numFeats);

    // cumSum 临时空间估算（全尺寸 upper bound）
    uint32_t cumSumTmpSizeEst = 0;
    {
        std::vector<int64_t> dims = {static_cast<int64_t>(H), static_cast<int64_t>(alignedW)};
        uint32_t yMax = 0, yMin = 0, xMax = 0, xMin = 0;
        AscendC::GetCumSumMaxMinTmpSize(ge::Shape(dims), SIZE_OF_FLOAT, false, false, yMax, yMin);
        AscendC::GetCumSumMaxMinTmpSize(ge::Shape(dims), SIZE_OF_FLOAT, true, false, xMax, xMin);
        cumSumTmpSizeEst = (yMin > xMin) ? yMin : xMin;
    }
    if (cumSumTmpSizeEst < ALIGN_NUM * SIZE_OF_FLOAT) {
        cumSumTmpSizeEst = ALIGN_NUM * SIZE_OF_FLOAT;
    }
    uint64_t cumSumTmpFloatsEst = (cumSumTmpSizeEst + SIZE_OF_FLOAT - 1) / SIZE_OF_FLOAT;

    uint64_t availableUb = (ubSize - RESERVED_UB_SIZE) / SIZE_OF_FLOAT;

    // 目标：每路径单元数 ≈ coreNum/2（X/Y 均衡），受 UB 约束
    uint32_t chunkTarget = coreNum / (2 * B);
    if (chunkTarget == 0) {
        chunkTarget = 1;
    }

    // UB 预算：3 个 tile buffer + 小 buffer（dimT, denom, lastRow, cumSumTmp）
    auto computeOverhead = [&](uint32_t colsY, uint32_t rowsX, uint64_t cumSumFloats) -> uint64_t {
        uint32_t aColsY = Align8U32(colsY);
        uint32_t denomLen = (aColsY > rowsX) ? aColsY : rowsX;
        uint32_t lastRowLen = (aColsY > alignedW) ? aColsY : alignedW;
        return static_cast<uint64_t>(alignedNumFeats)
             + denomLen + lastRowLen + cumSumFloats + ALIGN_NUM;
    };

    uint64_t overheadEst = computeOverhead(W, H, cumSumTmpFloatsEst);
    if (availableUb <= overheadEst) {
        printf("[sine_pe][tiling] ERROR: UB too small ub=%lu overhead=%lu\n",
               static_cast<unsigned long>(availableUb), static_cast<unsigned long>(overheadEst));
        return ge::GRAPH_FAILED;
    }
    uint64_t tileBudget = (availableUb - overheadEst) / BIG_TILE_NUM;

    // tileW 和 tileHForX 必须为 8 的倍数（≥8），
    // 确保跨核单元边界 32B 对齐，杜绝 GM cache line 写冲突
    uint32_t maxColsY = static_cast<uint32_t>(tileBudget / H);
    maxColsY = (maxColsY / ALIGN_NUM) * ALIGN_NUM;
    if (maxColsY < ALIGN_NUM) maxColsY = ALIGN_NUM;

    uint32_t maxRowsX = static_cast<uint32_t>(tileBudget / alignedW);
    maxRowsX = (maxRowsX / ALIGN_NUM) * ALIGN_NUM;
    if (maxRowsX < ALIGN_NUM) maxRowsX = ALIGN_NUM;

    uint32_t colsY = std::min(maxColsY, CeilU32(W, chunkTarget));
    colsY = (colsY / ALIGN_NUM) * ALIGN_NUM;
    if (colsY == 0) colsY = ALIGN_NUM;
    if (colsY > W) colsY = W;  // W < 8: 不拆分，单单元无冲突

    uint32_t rowsX = std::min(maxRowsX, CeilU32(H, chunkTarget));
    rowsX = (rowsX / ALIGN_NUM) * ALIGN_NUM;
    if (rowsX == 0) rowsX = ALIGN_NUM;
    if (rowsX > H) rowsX = H;  // H < 8: 不拆分

    // 收缩循环：确保 3*maxTile + overhead ≤ availableUb，保持 8 对齐
    auto verifyAndShrink = [&](uint64_t cumSumFloats) -> bool {
        while (true) {
            uint32_t aColsY = Align8U32(colsY);
            uint64_t yTile = static_cast<uint64_t>(H) * aColsY;
            uint64_t xTile = static_cast<uint64_t>(rowsX) * alignedW;
            uint64_t bigTile = (yTile > xTile) ? yTile : xTile;
            uint64_t overhead = computeOverhead(colsY, rowsX, cumSumFloats);
            if (BIG_TILE_NUM * bigTile + overhead <= availableUb) {
                return true;
            }
            if (yTile >= xTile && colsY > ALIGN_NUM) {
                colsY -= ALIGN_NUM;
            } else if (rowsX > ALIGN_NUM) {
                rowsX -= ALIGN_NUM;
            } else {
                return false;
            }
        }
    };

    if (!verifyAndShrink(cumSumTmpFloatsEst)) {
        printf("[sine_pe][tiling] ERROR: UB cannot fit minimal tile\n");
        return ge::GRAPH_FAILED;
    }

    // 用实际 tile shape 重算 cumSum 临时空间
    uint32_t cumSumTmpSize = 0;
    {
        uint32_t aColsY = Align8U32(colsY);
        std::vector<int64_t> yDims = {static_cast<int64_t>(H), static_cast<int64_t>(aColsY)};
        uint32_t yMax = 0, yMin = 0;
        AscendC::GetCumSumMaxMinTmpSize(ge::Shape(yDims), SIZE_OF_FLOAT, false, false, yMax, yMin);

        std::vector<int64_t> xDims = {static_cast<int64_t>(rowsX), static_cast<int64_t>(alignedW)};
        uint32_t xMax = 0, xMin = 0;
        AscendC::GetCumSumMaxMinTmpSize(ge::Shape(xDims), SIZE_OF_FLOAT, true, false, xMax, xMin);

        cumSumTmpSize = (yMin > xMin) ? yMin : xMin;
    }
    if (cumSumTmpSize < ALIGN_NUM * SIZE_OF_FLOAT) {
        cumSumTmpSize = ALIGN_NUM * SIZE_OF_FLOAT;
    }

    // 如果 cumSumTmp 增长，重新校验
    if (cumSumTmpSize > cumSumTmpSizeEst) {
        uint64_t cumSumFloats = (cumSumTmpSize + SIZE_OF_FLOAT - 1) / SIZE_OF_FLOAT;
        if (!verifyAndShrink(cumSumFloats)) {
            printf("[sine_pe][tiling] ERROR: UB cannot fit after cumSumTmp grow\n");
            return ge::GRAPH_FAILED;
        }
    }

    uint32_t unitsY = B * CeilU32(W, colsY);
    uint32_t unitsX = B * CeilU32(H, rowsX);
    uint32_t totalUnits = unitsY + unitsX;
    uint32_t usedCoreNum = (totalUnits < coreNum) ? totalUnits : coreNum;

    printf("[sine_pe] B=%u H=%u W=%u F=%u cores=%u used=%u unitsY=%u unitsX=%u "
           "colsY=%u rowsX=%u ub=%lu tmp=%u\n",
           B, H, W, numFeats, coreNum, usedCoreNum, unitsY, unitsX,
           colsY, rowsX, static_cast<unsigned long>(ubSize), cumSumTmpSize);

    SinePositionalEncodingTilingData tiling;
    tiling.set_batchSize(B);
    tiling.set_height(H);
    tiling.set_width(W);
    tiling.set_numFeats(numFeats);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_tileH(H);
    tiling.set_tileW(colsY);
    tiling.set_tileHForX(rowsX);
    tiling.set_tileWForX(W);
    tiling.set_temperature(temperature);
    tiling.set_scale(scale);
    tiling.set_offset(offset);
    tiling.set_eps(eps);
    tiling.set_lnTemp(logf(temperature));
    tiling.set_normalize(normalize ? 1 : 0);
    tiling.set_cumSumTmpSize(cumSumTmpSize);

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
static ge::graphStatus InferShapeForSinePositionalEncoding(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    const gert::Shape* maskShape = context->GetInputShape(0);
    CHECK_NULLPTR(maskShape);
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    int64_t numFeats = static_cast<int64_t>(*(attrsPtr->GetAttrPointer<int32_t>(0)));
    gert::Shape* posShape = context->GetOutputShape(0);
    CHECK_NULLPTR(posShape);
    int64_t B = maskShape->GetDim(0);
    int64_t H = maskShape->GetDim(1);
    int64_t W = maskShape->GetDim(2);
    *posShape = {B, numFeats * 2, H, W};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSinePositionalEncoding(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class SinePositionalEncoding : public OpDef {
public:
    explicit SinePositionalEncoding(const char* name) : OpDef(name)
    {
        this->Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("pos")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_feats").AttrType(REQUIRED).Int();
        this->Attr("temperature").AttrType(REQUIRED).Float();
        this->Attr("scale").AttrType(REQUIRED).Float();
        this->Attr("offset").AttrType(REQUIRED).Float();
        this->Attr("eps").AttrType(REQUIRED).Float();
        this->Attr("normalize").AttrType(REQUIRED).Bool();

        this->SetInferShape(ge::InferShapeForSinePositionalEncoding)
            .SetInferDataType(ge::InferDataTypeForSinePositionalEncoding);

        this->AICore().SetTiling(optiling::TilingFuncForSinePositionalEncoding);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(SinePositionalEncoding);
} // namespace ops
