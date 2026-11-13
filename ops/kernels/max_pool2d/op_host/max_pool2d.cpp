/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool2d.cpp
 * \brief MaxPool2d 算子 host 侧：def + tiling + infershape（cloud_solve_inv 单文件风格）
 *
 * 语义：输入 x(N,C,H,W) + 属性(kh,kw,sh,sw) -> 输出 y，out = (in - k) / stride + 1（padding=0）
 * tiling：按输出行均分到各核，并校验 UB 容量
 *
 * 迁移说明（ad-driving/max_pool2d -> AscendDrivingTurbo/ops）：
 *   - 原工程依赖 op_common/op_host/util/{math_util,platform_util}.h 的
 *     Ops::Base::CeilDiv/CeilAlign/GetUbBlockSize，本仓 include 路径未覆盖，
 *     改为本地实现（ELEMS_PER_BLOCK=8 与 kernel 侧常量一致）；
 *   - 原工程的 ASCENDC_TPL_SEL_PARAM 模板参数机制随单 dtype 去模板化一并移除；
 *   - tiling 注册由 IMPL_OP_OPTILING 改为 AICore().SetTiling()（knn_query 先例）；
 *   - tiling 写入由 GetTilingData<T>() 指针 + memset_s + 直接成员赋值（原工程裸 POD 写法）
 *     改为栈上构造 + set_xxx() + ADD_TILING_DATA（本仓宏链类的唯一合法写入方式）；
 *   - 原工程的 def/infershape/tiling 三文件划分合并为单文件（cloud_solve_inv 风格）。
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "max_pool2d_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t TYPE_SIZE = 4;       // 首期仅 fp32
constexpr int64_t ELEMS_PER_BLOCK = 8;  // 32B / sizeof(float)（sw>1 稀疏块语义，两平台一致）
// A5（DAV_3510，arch35 通道）性能分档：UB 248KB/AIV 换更深流水（队列深度 4）+ 64B 行距
// （api-datacopy.md DAV_3510 实测：UB 行 pitch 为 64B 倍数时 MTE2 效率更高）。
// A3 保持已验证的深度 2 + 32B 行距，行为逐位不变。代价：rowFactor 随深度增大，
// 极大 kw 时 A5 可接受域略窄于 A3（UB 换流水），白名单 (7,7,1,1) 不受影响。
// 注意：本组常量与 op_kernel/max_pool2d.cpp 的同名常量（__CCE_AICORE__ == 310 分档）必须
// 保持一致——host 用它算 rowFactor/ubNeed，kernel 用它做 TQue 模板深度与 UB 行布局。
#if defined(__DRIVING_HOST_AICORE__) && __DRIVING_HOST_AICORE__ == 310
constexpr int64_t IN_QUEUE_DEPTH = 4;    // 输入 4 深流水（预取 3 行）
constexpr int64_t OUT_QUEUE_DEPTH = 4;   // 输出 4 深流水
constexpr int64_t UB_ALIGN_ELEMS = 16;   // 64B / sizeof(float)
#else
constexpr int64_t IN_QUEUE_DEPTH = 2;    // 输入双缓冲
constexpr int64_t OUT_QUEUE_DEPTH = 2;   // 输出双缓冲
constexpr int64_t UB_ALIGN_ELEMS = 8;    // 32B / sizeof(float)
#endif
constexpr size_t WORKSPACE_NUM = 1;
constexpr size_t ATTR_KERNEL_H = 0;
constexpr size_t ATTR_KERNEL_W = 1;
constexpr size_t ATTR_STRIDE_H = 2;
constexpr size_t ATTR_STRIDE_W = 3;
constexpr int64_t MAX_KERNEL_SIZE = 255; // 窗口上限，防止 Ring/UB 计算溢出
constexpr int64_t MAX_STRIDE = 255;      // pooling 步长上限
} // namespace

static inline int64_t CeilDivLocal(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

namespace optiling {

// 获取平台信息：AIV 核数、UB 大小
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    CHECK_NULLPTR(context);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    CHECK_NULLPTR(platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    if (*coreNum <= 0) {
        AD_DRIVING_LOGE("MaxPool2d tiling: coreNum is 0.");
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    if (*ubSize == 0) {
        AD_DRIVING_LOGE("MaxPool2d tiling: ubSize is 0.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 读取 kernel_size / stride 属性（padding 固定为 0，由 kernel 语义保证）
static ge::graphStatus GetKernelAndStride(
    gert::TilingContext* context, int64_t* kh, int64_t* kw, int64_t* sh, int64_t* sw)
{
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d tiling: attrs is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const int64_t* khPtr = attrs->GetAttrPointer<int64_t>(ATTR_KERNEL_H);
    const int64_t* kwPtr = attrs->GetAttrPointer<int64_t>(ATTR_KERNEL_W);
    const int64_t* shPtr = attrs->GetAttrPointer<int64_t>(ATTR_STRIDE_H);
    const int64_t* swPtr = attrs->GetAttrPointer<int64_t>(ATTR_STRIDE_W);
    if (khPtr == nullptr || kwPtr == nullptr || shPtr == nullptr || swPtr == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d tiling: kernel_size/stride attr is nullptr.");
        return ge::GRAPH_FAILED;
    }
    *kh = *khPtr;
    *kw = *kwPtr;
    *sh = *shPtr;
    *sw = *swPtr;
    if (*kh <= 0 || *kw <= 0 || *kh > MAX_KERNEL_SIZE || *kw > MAX_KERNEL_SIZE) {
        AD_DRIVING_LOGE("MaxPool2d tiling: invalid kernel_size kh=%ld, kw=%ld.", *kh, *kw);
        return ge::GRAPH_FAILED;
    }
    if (*sh <= 0 || *sw <= 0 || *sh > MAX_STRIDE || *sw > MAX_STRIDE) {
        AD_DRIVING_LOGE("MaxPool2d tiling: invalid stride sh=%ld, sw=%ld.", *sh, *sw);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeInfo(gert::TilingContext* context, int64_t kh, int64_t kw, int64_t* planes, int64_t* h, int64_t* w)
{
    CHECK_NULLPTR(context);
    auto xShapePtr = context->GetInputShape(0);
    if (xShapePtr == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d tiling: input shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto xShape = xShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 4) {
        AD_DRIVING_LOGE("MaxPool2d tiling: input must be 4D NCHW.");
        return ge::GRAPH_FAILED;
    }

    const int64_t n = xShape.GetDim(0);
    const int64_t c = xShape.GetDim(1);
    *h = xShape.GetDim(2);
    *w = xShape.GetDim(3);
    if (*h < kh || *w < kw) {
        AD_DRIVING_LOGE("MaxPool2d tiling: input H/W smaller than kernel: H=%ld, W=%ld, kh=%ld, kw=%ld.", *h, *w, kh, kw);
        return ge::GRAPH_FAILED;
    }
    *planes = n * c;
    if (*planes <= 0) {
        AD_DRIVING_LOGE("MaxPool2d tiling: N*C must be > 0.");
        return ge::GRAPH_FAILED;
    }

    // dtype 校验：首期仅支持 float32
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d tiling: input desc is nullptr.");
        return ge::GRAPH_FAILED;
    }
    if (inputDesc->GetDataType() != ge::DT_FLOAT) {
        AD_DRIVING_LOGE("MaxPool2d tiling: only float32 is supported, got dtype=%d.",
            static_cast<int>(inputDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaxPool2dTilingFunc(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t kh = 0;
    int64_t kw = 0;
    int64_t sh = 0;
    int64_t sw = 0;
    if (GetKernelAndStride(context, &kh, &kw, &sh, &sw) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t planes = 0;
    int64_t h = 0;
    int64_t w = 0;
    if (GetShapeInfo(context, kh, kw, &planes, &h, &w) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // padding=0 的输出公式：out = (in - k) / stride + 1
    const int64_t outH = (h - kh) / sh + 1;
    const int64_t outW = (w - kw) / sw + 1;

    // UB 行布局分两条通路：
    //   sw == 1：每行按 UB_ALIGN_ELEMS 对齐（A3=32B / A5=64B），一个 queue entry 承载
    //            kw 份连续副本 -> 行数 = IN_QUEUE_DEPTH*kw + OUT_QUEUE_DEPTH + kh
    //   sw >  1：DataCopyPad 的每块在 UB 侧被补齐到 32B，每个输出元素独占一个 block
    //            -> 每行 outW*8 个元素，行数 = IN_QUEUE_DEPTH + OUT_QUEUE_DEPTH + kh
    int64_t rowElems = CeilDivLocal(outW, UB_ALIGN_ELEMS) * UB_ALIGN_ELEMS;
    int64_t rowFactor = IN_QUEUE_DEPTH * kw + OUT_QUEUE_DEPTH + kh;
    if (sw > 1) {
        // blockCount（搬运块个数）取值范围为 [0, 4095]，strided 通路依赖逐块搬运
        if (outW > 4095) {
            AD_DRIVING_LOGE("MaxPool2d tiling: stride_w>1 requires outWidth<=4095, got %ld.", outW);
            return ge::GRAPH_FAILED;
        }
        rowElems = outW * ELEMS_PER_BLOCK;
        rowFactor = IN_QUEUE_DEPTH + OUT_QUEUE_DEPTH + kh;
    }
    const uint64_t ubNeed =
        static_cast<uint64_t>(rowFactor) * static_cast<uint64_t>(rowElems) * TYPE_SIZE;
    if (ubNeed > ubSize) {
        AD_DRIVING_LOGE("MaxPool2d tiling: UB not enough, need=%lu bytes, ubSize=%lu bytes. kh=%ld, kw=%ld, outWidth=%ld, stride_w=%ld.",
            ubNeed, ubSize, kh, kw, outW, sw);
        return ge::GRAPH_FAILED;
    }

    // 任务粒度 = 一个输出行（展平 plane*outH）
    const int64_t totalRows = planes * outH;
    int64_t taskPerCore = CeilDivLocal(totalRows, coreNum);
    if (taskPerCore <= 0) {
        taskPerCore = 1;
    }
    const int64_t usedCoreNum = CeilDivLocal(totalRows, taskPerCore);

    // 宏链生成的 tiling 类字段为私有成员（planes_ + get/set_planes），
    // 须按本仓惯例栈上构造 + set_xxx() + ADD_TILING_DATA 写入（cloud_solve_inv 先例）
    MaxPool2dTilingData tiling;
    tiling.set_planes(planes);
    tiling.set_inHeight(h);
    tiling.set_inWidth(w);
    tiling.set_outHeight(outH);
    tiling.set_outWidth(outW);
    tiling.set_kernelH(kh);
    tiling.set_kernelW(kw);
    tiling.set_strideH(sh);
    tiling.set_strideW(sw);
    tiling.set_taskPerCore(taskPerCore);
    tiling.set_usedCoreNum(usedCoreNum);
    ADD_TILING_DATA(context, tiling);
    AD_DRIVING_LOGI("MaxPool2d tiling: planes=%ld, inHeight=%ld, inWidth=%ld, outHeight=%ld, outWidth=%ld, "
                    "kernelH=%ld, kernelW=%ld, strideH=%ld, strideW=%ld, taskPerCore=%ld, usedCoreNum=%ld.",
        planes, h, w, outH, outW, kh, kw, sh, sw, taskPerCore, usedCoreNum);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

static ge::graphStatus InferShape4MaxPool2d(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const size_t dimNum = xShape->GetDimNum();
    if (dimNum != 4) {
        AD_DRIVING_LOGE("MaxPool2d infershape: input must be 4D NCHW, got dimNum=%zu.", dimNum);
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d infershape: attrs is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const int64_t* khPtr = attrs->GetAttrPointer<int64_t>(ATTR_KERNEL_H);
    const int64_t* kwPtr = attrs->GetAttrPointer<int64_t>(ATTR_KERNEL_W);
    const int64_t* shPtr = attrs->GetAttrPointer<int64_t>(ATTR_STRIDE_H);
    const int64_t* swPtr = attrs->GetAttrPointer<int64_t>(ATTR_STRIDE_W);
    if (khPtr == nullptr || kwPtr == nullptr || shPtr == nullptr || swPtr == nullptr) {
        AD_DRIVING_LOGE("MaxPool2d infershape: kernel_size/stride attr is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const int64_t kh = *khPtr;
    const int64_t kw = *kwPtr;
    const int64_t sh = *shPtr;
    const int64_t sw = *swPtr;
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0) {
        AD_DRIVING_LOGE("MaxPool2d infershape: kernel_size/stride must be > 0, got kh=%ld, kw=%ld, sh=%ld, sw=%ld.",
            kh, kw, sh, sw);
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDim(2) < kh || xShape->GetDim(3) < kw) {
        AD_DRIVING_LOGE("MaxPool2d infershape: input H/W smaller than kernel: H=%ld, W=%ld, kh=%ld, kw=%ld.",
            xShape->GetDim(2), xShape->GetDim(3), kh, kw);
        return ge::GRAPH_FAILED;
    }

    // out = (in - k) / stride + 1
    yShape->SetDimNum(0);
    yShape->AppendDim(xShape->GetDim(0));
    yShape->AppendDim(xShape->GetDim(1));
    yShape->AppendDim((xShape->GetDim(2) - kh) / sh + 1);
    yShape->AppendDim((xShape->GetDim(3) - kw) / sw + 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MaxPool2d(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

class MaxPool2d : public OpDef {
public:
    explicit MaxPool2d(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 滑窗尺寸与池化步长均由外部传入（padding 固定为 0）
        this->Attr("kernel_size_h").AttrType(REQUIRED).Int();
        this->Attr("kernel_size_w").AttrType(REQUIRED).Int();
        this->Attr("stride_h").AttrType(REQUIRED).Int();
        this->Attr("stride_w").AttrType(REQUIRED).Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        // 注册顺序即属性序：输入 x -> 属性 kh/kw/sh/sw -> 输出 y（aclnn 自动生成与 csrc 传参依赖此序）。
        // 注 1：必须注册所支持的全部 SOC（本仓全部算子如此）：适配器生成目标 ascendc_impl_gen 只读
        //       第一个 compute unit 的 ops-info ini（常规构建为 ascend910b、arch35 构建为 ascend950），
        //       缺注册的算子不会生成 <op>.py 适配器，导致 ascendc_bin_<unit>_<op>_copy 拷贝失败、构建中断。
        // 注 2：kernel 在 dav-c220（910_93）上开发并全量验证（BITWISE-EQUAL）；sw>1 稀疏路径的
        //       32B 对齐规避写法为通用 AscendC，910b 可编译，但运行时精度/性能未实测——
        //       python 侧白名单 (7,7,1,1)（sw=1 快路径）不受影响，910b 上放行 sw>1 前需先验证。
        // 注 3：ascend950（A5/Ascend950DT，DAV_3510）为 L1 基础适配：同一 kernel 顶层复用
        //       （USE_ARCH35 无 arch35 子目录时回落顶层），tiling UB 预算动态查询自动按
        //       248KB/AIV 生效；sw>1 路径的 DataCopyPad 逐块 32B 补齐行为 A5 未实测，
        //       放行前需 NPU 验证。评估详见 analysis_max_pool2d.md。
        // 注 4：ascend950 注册必须用 __DRIVING_HOST_AICORE__ == 310 宏隔离（DrivingSDK
        //       bev_pool_v3 同款）：该宏仅 arch35 构建通道对 ascend_all_ops 定义（见
        //       kernels/CMakeLists.txt），常规通道（A3 侧，CANN 不识别 ascend950）下
        //       #if 为假、注册被裁剪，避免破坏普通构建；arch35 通道下宏=310、注册生效，
        //       满足注 1 的 ini 绑定要求（arch35 构建首个 unit 即 ascend950）。
        this->AICore().SetTiling(optiling::MaxPool2dTilingFunc);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(MaxPool2d)
    .InferShape(InferShape4MaxPool2d)
    .InferDataType(InferDataType4MaxPool2d);

OP_ADD(MaxPool2d);
} // namespace ops
