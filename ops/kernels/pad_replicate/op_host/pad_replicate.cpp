/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * PadReplicate 算子 Host 侧实现
 *
 * 功能说明：
 *   - 实现输入张量的四周复制填充（replicate mode）
 *   - 输入输出格式：NC1HWC0（N=batch, C1=通道组数, H/W=高宽, C0=8）
 *   - 填充模式：边缘像素向四周复制，而非常量填充
 *
 * 算子接口：
 *   - 输入 x: [N, C1, H, W, C0] 5维张量
 *   - 输出 y: [N, C1, H+padH, W+padW, C0] 5维张量
 *   - 属性：
 *     * pad_h_l: 顶部填充行数
 *     * pad_h_r: 底部填充行数
 *     * pad_w_l: 左侧填充列数
 *     * pad_w_r: 右侧填充列数
 *
 * Tiling 策略：
 *   - 策略0（hcnt模式）：UB空间充足时使用，一次性批量处理hcnt行
 *   - 策略1（blockW模式）：UB空间不足时使用，逐行分blockW列处理
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>
#include <algorithm>

#include "pad_replicate_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr int32_t C0_VALUE = 8;
constexpr int64_t UB_RESERVED = 16 * 1024;

/**
 * @brief 根据UB可用空间选择Tiling策略
 * @param ubAvailable UB可用字节数（已减去Reserved）
 * @param WOut 输出宽度
 * @param isForward true=前向算子，false=反向算子
 * @return 0=策略0（hcnt模式），1=策略1（blockW模式）
 *
 * 策略选择逻辑：
 *   - 前向：需要 2 * rowStride 空间（ping-pong双缓冲）
 *   - 反向：需要 4 * rowStride 空间（inBase1 + inBase2 + acc + tmp）
 *   - 如果所需空间 > UB可用空间，则降级到策略1
 */
static int32_t GetTilingKey(uint64_t ubAvailable, uint32_t WOut, bool isForward) {
    uint64_t minBytesPerRow = (uint64_t)WOut * C0_VALUE * sizeof(float);
    if (isForward) {
        uint64_t strategy0Needed = minBytesPerRow * 2;
        return (strategy0Needed > ubAvailable) ? 1 : 0;
    } else {
        uint64_t strategy0Needed = minBytesPerRow * 4;
        return (strategy0Needed > ubAvailable) ? 1 : 0;
    }
}

/**
 * @brief 计算策略0模式下的hcnt值（批量处理的行数）
 * @param ubAvailable UB可用字节数
 * @param WOut 输出宽度
 * @param isForward true=前向，false=反向
 * @return 每次批量处理的行数，范围1-16
 *
 * 计算公式（前向）：hcnt = ubAvailable / (2 * rowStride)
 * 计算公式（反向）：hcnt = ubAvailable / (2 * rowStride) - 1
 *   - 减1是因为反向需要额外的acc和tmp空间
 */
static uint32_t CalcHcnt(uint64_t ubAvailable, uint32_t WOut, bool isForward) {
    uint32_t bytesPerRow = WOut * C0_VALUE * sizeof(float);
    if (bytesPerRow == 0) return 1;

    uint32_t hcnt;
    if (isForward) {
        hcnt = (uint32_t)(ubAvailable / (2 * bytesPerRow));
    } else {
        if (ubAvailable <= 2 * bytesPerRow) return 1;
        hcnt = (uint32_t)((ubAvailable / (2 * bytesPerRow)) - 1);
    }
    if (hcnt < 1) hcnt = 1;
    if (hcnt > 16) hcnt = 16;
    return hcnt;
}

/**
 * @brief 计算策略1模式下的blockW参数（宽度分块大小）
 * @param ubAvailable UB可用字节数
 * @param WOut 输出宽度
 * @param tiling 输出tiling参数
 *
 * 计算逻辑：
 *   - maxBlockW = ubAvailable / (2 * C0) （UB能容纳的最大块宽）
 *   - blockW = min(1024, WOut, maxBlockW)（取三者的最小值）
 *   - wSplitNum = ceil(WOut / blockW)（宽度方向的分块数）
 */
static void CalcBlockWTiling(uint64_t ubAvailable, uint32_t WOut,
                             optiling::PadTilingData &tiling) {
    uint32_t maxBlockW = (uint32_t)(ubAvailable / (2 * C0_VALUE * sizeof(float)));
    uint32_t blockW = std::min(std::min((uint32_t)1024, WOut), maxBlockW);
    if (blockW == 0) blockW = 1;

    uint32_t wSplitNum = (WOut + blockW - 1) / blockW;
    if (wSplitNum == 0) wSplitNum = 1;
    uint32_t tailW = WOut - (wSplitNum - 1) * blockW;

    tiling.set_blockW(blockW);
    tiling.set_wSplitNum(wSplitNum);
    tiling.set_tailW(tailW);
}

}  // namespace

namespace optiling {

/**
 * @brief 前向 PadReplicate 算子 Tiling 函数
 * @param context Tiling上下文
 *
 * 计算逻辑分三步：
 *   1. 解析输入形状和填充参数
 *   2. 核调度：按 N*C1*HOut 行切分到多核并行处理
 *   3. UB调度：根据UB空间选择策略0或策略1，计算相应参数
 */
static ge::graphStatus TilingForPadReplicate(gert::TilingContext *context) {
    PadTilingData tiling;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNum();

    auto xShape = context->GetRequiredInputShape(0);
    CHECK_NULLPTR(xShape);
    const auto &shape = xShape->GetStorageShape();

    uint32_t N = shape.GetDim(0);
    uint32_t C1 = shape.GetDim(1);
    uint32_t H = shape.GetDim(2);
    uint32_t W = shape.GetDim(3);

    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    uint32_t padHLeft = static_cast<uint32_t>(*attrs->GetInt(0));
    uint32_t padHRight = static_cast<uint32_t>(*attrs->GetInt(1));
    uint32_t padWLeft = static_cast<uint32_t>(*attrs->GetInt(2));
    uint32_t padWRight = static_cast<uint32_t>(*attrs->GetInt(3));

    uint32_t HOut = H + padHLeft + padHRight;
    uint32_t WOut = W + padWLeft + padWRight;

    tiling.set_N(N);
    tiling.set_C1(C1);
    tiling.set_H(H);
    tiling.set_W(W);
    tiling.set_padHLeft(padHLeft);
    tiling.set_padHRight(padHRight);
    tiling.set_padWLeft(padWLeft);
    tiling.set_padWRight(padWRight);
    tiling.set_HOut(HOut);
    tiling.set_WOut(WOut);

    uint64_t totalRows = (uint64_t)N * C1 * HOut;
    uint32_t blockNum = std::min(static_cast<uint64_t>(coreNum), totalRows);
    if (blockNum == 0) blockNum = 1;
    tiling.set_blockNum(blockNum);
    tiling.set_rowPerCore((totalRows + blockNum - 1) / blockNum);
    tiling.set_tailRow(totalRows - (blockNum - 1) * tiling.get_rowPerCore());

    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t ubAvailable = (int64_t)ubSize - UB_RESERVED;

    tiling.set_c0(C0_VALUE);
    int32_t tilingKey = GetTilingKey(ubAvailable, WOut, true);
    context->SetTilingKey(tilingKey);

    if (tilingKey == 0) {
        tiling.set_hcnt(CalcHcnt(ubAvailable, WOut, true));
    } else {
        CalcBlockWTiling(ubAvailable, WOut, tiling);
    }

    ADD_TILING_DATA(context, tiling);
    uint32_t sysWorkspace = platform.GetLibApiWorkSpaceSize();
    size_t *ws = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(ws);
    ws[0] = sysWorkspace;
    context->SetBlockDim(blockNum);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 反向 PadReplicateBackward 算子 Tiling 函数
 * @param context Tiling上下文
 *
 * 与前向对称：
 *   - 前向遍历 hOut，反向遍历 hIn
 *   - 核调度：按 N*C1*H 切分（H 不再是 HOut）
 *   - 最多使用8核（与前向的对称性保持一致）
 */
static ge::graphStatus TilingForPadReplicateBackward(gert::TilingContext *context) {
    PadTilingData tiling;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNum();

    auto gyShape = context->GetRequiredInputShape(0);
    CHECK_NULLPTR(gyShape);
    const auto &shape = gyShape->GetStorageShape();

    uint32_t N = shape.GetDim(0);
    uint32_t C1 = shape.GetDim(1);
    uint32_t HOut = shape.GetDim(2);
    uint32_t WOut = shape.GetDim(3);

    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    uint32_t padHLeft = static_cast<uint32_t>(*attrs->GetInt(0));
    uint32_t padHRight = static_cast<uint32_t>(*attrs->GetInt(1));
    uint32_t padWLeft = static_cast<uint32_t>(*attrs->GetInt(2));
    uint32_t padWRight = static_cast<uint32_t>(*attrs->GetInt(3));

    uint32_t H = HOut - padHLeft - padHRight;
    uint32_t W = WOut - padWLeft - padWRight;

    tiling.set_N(N);
    tiling.set_C1(C1);
    tiling.set_H(H);
    tiling.set_W(W);
    tiling.set_padHLeft(padHLeft);
    tiling.set_padHRight(padHRight);
    tiling.set_padWLeft(padWLeft);
    tiling.set_padWRight(padWRight);
    tiling.set_HOut(HOut);
    tiling.set_WOut(WOut);

    uint64_t totalRows = (uint64_t)N * C1 * H;
    // uint32_t blockNum = std::min(static_cast<uint64_t>(8), totalRows);
    uint32_t blockNum = std::min(static_cast<uint64_t>(coreNum), totalRows);
    if (blockNum == 0) blockNum = 1;
    tiling.set_blockNum(blockNum);
    tiling.set_rowPerCore((totalRows + blockNum - 1) / blockNum);
    tiling.set_tailRow(totalRows - (blockNum - 1) * tiling.get_rowPerCore());

    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t ubAvailable = (int64_t)ubSize - UB_RESERVED;

    tiling.set_c0(C0_VALUE);
    int32_t tilingKey = GetTilingKey(ubAvailable, WOut, false);
    context->SetTilingKey(tilingKey);

    if (tilingKey == 0) {
        tiling.set_hcnt(CalcHcnt(ubAvailable, WOut, false));
    } else {
        CalcBlockWTiling(ubAvailable, WOut, tiling);
    }

    ADD_TILING_DATA(context, tiling);
    uint32_t sysWorkspace = platform.GetLibApiWorkSpaceSize();
    size_t *ws = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(ws);
    ws[0] = sysWorkspace;
    context->SetBlockDim(blockNum);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling


namespace ge {

/**
 * @brief 前向算子形状推导
 * @param context 形状推导上下文
 *
 * 输出形状计算：
 *   - dim[0] = N（不变）
 *   - dim[1] = C1（不变）
 *   - dim[2] = H + padHLeft + padHRight
 *   - dim[3] = W + padWLeft + padWRight
 *   - dim[4] = C0（不变）
 */
static ge::graphStatus InferShapeForPadReplicate(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto padHLeft = *attrs->GetInt(0);
    auto padHRight = *attrs->GetInt(1);
    auto padWLeft = *attrs->GetInt(2);
    auto padWRight = *attrs->GetInt(3);

    auto xShape = context->GetRequiredInputShape(0);
    CHECK_NULLPTR(xShape);
    auto outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    outShape->SetDimNum(5);
    outShape->SetDim(0, xShape->GetDim(0));
    outShape->SetDim(1, xShape->GetDim(1));
    outShape->SetDim(2, xShape->GetDim(2) + padHLeft + padHRight);
    outShape->SetDim(3, xShape->GetDim(3) + padWLeft + padWRight);
    outShape->SetDim(4, xShape->GetDim(4));
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 前向算子数据类型推导（直接继承输入类型）
 */
static ge::graphStatus InferDataTypeForPadReplicate(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 反向算子形状推导
 * @param context 形状推导上下文
 *
 * 输出形状计算（反向）：
 *   - dim[0] = N（不变）
 *   - dim[1] = C1（不变）
 *   - dim[2] = HOut - padHLeft - padHRight = H
 *   - dim[3] = WOut - padWLeft - padWRight = W
 *   - dim[4] = C0（不变）
 */
static ge::graphStatus InferShapeForPadReplicateBackward(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto padHLeft = *attrs->GetInt(0);
    auto padHRight = *attrs->GetInt(1);
    auto padWLeft = *attrs->GetInt(2);
    auto padWRight = *attrs->GetInt(3);

    auto gyShape = context->GetRequiredInputShape(0);
    CHECK_NULLPTR(gyShape);
    auto outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    outShape->SetDimNum(5);
    outShape->SetDim(0, gyShape->GetDim(0));
    outShape->SetDim(1, gyShape->GetDim(1));
    outShape->SetDim(2, gyShape->GetDim(2) - padHLeft - padHRight);
    outShape->SetDim(3, gyShape->GetDim(3) - padWLeft - padWRight);
    outShape->SetDim(4, gyShape->GetDim(4));
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

// ============================================================
// OpDef: PadReplicate (前向算子)
// ============================================================
namespace ops {

class PadReplicate : public OpDef {
public:
    explicit PadReplicate(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("pad_h_l").AttrType(REQUIRED).Int();
        this->Attr("pad_h_r").AttrType(REQUIRED).Int();
        this->Attr("pad_w_l").AttrType(REQUIRED).Int();
        this->Attr("pad_w_r").AttrType(REQUIRED).Int();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForPadReplicate);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
        this->SetInferShape(ge::InferShapeForPadReplicate).SetInferDataType(ge::InferDataTypeForPadReplicate);
    }
};

// ============================================================
// OpDef: PadReplicateBackward (反向算子)
// ============================================================
class PadReplicateBackward : public OpDef {
public:
    explicit PadReplicateBackward(const char *name) : OpDef(name) {
        this->Input("grad_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("pad_h_l").AttrType(REQUIRED).Int();
        this->Attr("pad_h_r").AttrType(REQUIRED).Int();
        this->Attr("pad_w_l").AttrType(REQUIRED).Int();
        this->Attr("pad_w_r").AttrType(REQUIRED).Int();

        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForPadReplicateBackward);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
        this->SetInferShape(ge::InferShapeForPadReplicateBackward).SetInferDataType(ge::InferDataTypeForPadReplicate);
    }
};

OP_ADD(PadReplicate);
OP_ADD(PadReplicateBackward);

}  // namespace ops
