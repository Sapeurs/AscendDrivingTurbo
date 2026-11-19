/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 */
/*
 * 本文件 A2/A3(ascend910b/ascend910_93) 与 A5(ascend950) 构建共用：
 * kernel 侧以 __CCE_AICORE__ == 310 区分 A5 代码（CANN 编译 ascend950 时自动定义），
 * host 侧对应宏为 __DRIVING_HOST_AICORE__ == 310（op_host/npu_roi_align_rotated_grad.cpp）。
 * 两套实现的任务切分协议不同，与 host tiling 分支一一配对：
 * A5：按 boxSize 对全部 AIV 核简单均分 + fusedGradRead 整块读（清零统一由桥接层
 *     at::zeros 承担，kernel 内无 plain GM 写。曾内置 ClearBBox+SyncAll 清零 pass，
 *     其 plain 清零写与跨核 pass2 atomic 写并发到重叠 GM cacheline，在 cbs=1 时
 *     必现 aivec exception 507035，已整体移除，写路径与 A2/A3 保持一致）；
 *     [结构性修复-507035] MTE3 atomic scatter 在 A5 上多核重叠 cacheline 存在时序敏感
 *     竞态（三轮对照实证：批量/逐点/移除 ClearBBox 均崩，Run A 越界写改变时序才侥幸
 *     躲过）——A5 反向改走 SIMT 线程级原子加（asc_atomic_add，硬件 atomicAdd 通路），
 *     彻底绕开 MTE3 atomic；MTE3 实现保留为 ROI_GRAD_SIMT_ENABLED=0 的回退路径；
 * A2/A3：4 种 parallelMode 任务切分（ROI/POOLED_ROW/LARGE_ROI/POOLED_ROW_GROUP）。
 */
#include "kernel_operator.h"

using namespace AscendC;

#if __CCE_AICORE__ == 310
// [三阶段优化] RegBase VF：per-roi 采样点坐标/权重预计算（见 roi_align_rotated_vf.h 头注）
#include "roi_align_rotated_vf.h"

// [结构性修复-507035] A5 反向 SIMT 路径：thread-warp 协作 + 线程级原子加。
// API 依据（CANN 9.1.0 aarch64-linux/asc/include/simt_api/ 实证）：
//   - device_atomic_functions.h：asc_atomic_add(__gm__ float*, float) 仅 __NPU_ARCH__==3510
//     提供，impl 为内建 atomicAdd（硬件原子通路，非 MTE3）；
//   - math_functions.h：sinf/cosf/ceilf 均有设备端实现；
//   - common_functions.h：asc_vf_call = cce::async_invoke（3510 限定）。
// 并行模型：每核一次 VF_CALL 512 线程（16 warp）；record=(roi,bin)，warp grid-stride 认领
// record，warp 内 32 lane 沿 channel 分担 grad_output 读取与 4 角点原子累加——
// 相邻 lane 原子地址连续，warp 级 cacheline 合并度高；标量坐标计算被线程级并行摊薄。
#ifndef ROI_GRAD_SIMT_ENABLED
#define ROI_GRAD_SIMT_ENABLED 1
#endif
#if ROI_GRAD_SIMT_ENABLED
// asc_simt.h 是 SIMT 总入口（内置 SIMT 算子标准 include）：其链上的
// simt_api/common_functions.h 提供 asc_vf_call(dim3 threadNums, Args&&...) 特化重载——
// 固定第一形参吸收 dim3 后转发 cce::async_invoke，VF 形参才与业务实参一一对应。
// 缺它时只有 kernel_common.h 的全变参 asc_vf_call 可见，dim3 落入实参包，
// 触发 kernel_utils.h funcPtr(args...) "too many arguments (expected N, have N+1)"。
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/math_functions.h"

// [507035-SIMT 排障] 对齐内置 SIMT 金标准惯例（scatter_add/polar/avg_pool_grad 实证）：
// 1) VF 形参一律有符号 int64_t/int32_t，禁止 uint32_t（内置零先例；uint32→float 隐式
//    转换指令在 VF 标量管道的可用性存疑，属 aivec exception 候选源）；
// 2) 索引算术 int64_t，float 混合运算全部显式有符号转换；
// 3) 线程数对齐内置惯例 1024（polar/avg_pool/max_pool 均为 1024，无 512 先例）；
// 4) LAUNCH_BOUND 写法对齐 polar（include asc_simt.h 后直接使用，不本地 #define）。
constexpr uint32_t SIMT_GRAD_THREAD_NUM = 1024;
constexpr uint32_t SIMT_GRAD_THREAD_NUM_SMALL = 128;
constexpr uint32_t SIMT_GRAD_WARP = 32;
constexpr uint32_t SIMT_GRAD_PARAM_NUM = 12;
// [507035 分层冒烟开关] 逐级启用功能定位崩溃层（每级只多一个变量）：
//   1 = 仅 launch + UB 参数块读（VF 无 GM 访问、无计算）
//   2 = + GM 标量读（volatile roisGm[0]，防优化剔除）
//   3 = + GM 分散普通写（gradInGm[threadIdx.x]，无原子、无数学）
//   4 = 普通写改单次 atomic（asc_atomic_add(gradInGm+threadIdx.x)）
//   5 = + record grid-stride 循环 + rois SoA GM 读（无数学、无 atomic 写）
//   6 = 5 + sinf/cosf 三角函数
//   7 = 6 + bilinear 全计算（grid 双层循环 + warp lane 分担 + 4 角地址），atomic 换普通写
//   0 = 完整功能（生产路径）
// [轮次07 实测] SMOKE=3 PASS（507035 消失）→ launch/UB参数块/GM 读写全部正常
// [轮次08 实测] SMOKE=4 PASS（单次离散 atomic 稳定）→ atomic 指令无辜；
//   崩溃层锁定完整逻辑增量（循环/SoA读/三角函数/warp划分/重叠原子模式）。
// [轮次09 实测] SMOKE=5 PASS（grid-stride 循环 + SoA rois 读正常）→ ①②排除；
//   剩余：③sinf/cosf ④warp划分/bilinear ⑤重叠 cacheline atomic。切 6 单测三角函数。
// [轮次10 实测] SMOKE=6 PASS（sinf/cosf 正常）→ ③排除；剩余 ④warp划分/bilinear
//   ⑤重叠 cacheline atomic。切 7：全计算但 atomic 换普通写——7 过而 0 崩即锁定 ⑤。
// [轮次11 实测] SMOKE=7 PASS（全计算+普通写稳定，2.8s）→ ④排除！
//   0 与 7 唯一差异 = 4 条 asc_atomic_add vs 普通写 → 切 0 闭环验证 ⑤（预期 507035 重现）。
// [轮次12 结论] SMOKE=0 崩（507035 重现）→ 根因锁定：A5 重叠/密集 cacheline atomic 写
//   模式（SIMT 硬件原子与 MTE3 atomic 同病，平台级行为）。
// [轮次12 修复] SMOKE=8 = 空间块认领方案（零原子/零 workspace/零核间同步）：
//   grad_input (B,H,W,C) 按 (b,h) 行切块，全部核×warp 全局 grid-stride 唯一认领行块；
//   每 warp 遍历全部 rois（bbox y 范围预判相交才深入 bins×采样点），采样点落点在本行
//   的角贡献普通 RMW 累加（块内唯一 writer，float 粒度独立无冲突）——与原版数学等价。
#ifndef SIMT_SMOKE
#define SIMT_SMOKE 9
#endif

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_GRAD_THREAD_NUM) inline void SimtRoiAlignRotatedGradVF(__gm__ float *roisGm,
    __gm__ float *gradOutGm, __gm__ float *gradInGm, __ubuf__ int64_t *simtParam, float scale, int32_t isAligned,
    int32_t isClockwise, int32_t sRatio)
{
    // 标量参数经 UB 参数块传递（对齐 avg_pool_v2_grad SIMT 模式：参数块 SetValue +
    // DataSyncBarrier<MemDsbT::UB> 保证 VF 线程可见），避免 async_invoke 直传参数过多
    const int64_t boxSize = simtParam[0];
    const int64_t roiBegin = simtParam[1];
    const int64_t roiEnd = simtParam[2];
    const int64_t cN = simtParam[3];
    const int64_t hN = simtParam[4];
    const int64_t wN = simtParam[5];
    const int64_t phN = simtParam[6];
    const int64_t pwN = simtParam[7];
#if SIMT_SMOKE == 1
    (void)boxSize; (void)roiBegin; (void)roiEnd; (void)cN; (void)hN; (void)wN; (void)phN; (void)pwN;
    (void)scale; (void)isAligned; (void)isClockwise; (void)sRatio; (void)roisGm; (void)gradOutGm; (void)gradInGm;
    return;
#elif SIMT_SMOKE == 2
    volatile float probe = roisGm[boxSize];
    (void)probe;
    return;
#elif SIMT_SMOKE == 3
    gradInGm[threadIdx.x] = 1.0f;
    return;
#elif SIMT_SMOKE == 4
    (void)asc_atomic_add(gradInGm + threadIdx.x, 1.0f);
    return;
#elif SIMT_SMOKE == 5
{   // 独立作用域：分支内局部变量不与 #endif 后完整逻辑段的同名定义冲突
    // + record grid-stride 循环 + rois SoA GM 读（uint64/int64 除法取模 + int64 地址算术）
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    const int64_t warpsPerCore = SIMT_GRAD_THREAD_NUM / SIMT_GRAD_WARP;
    const int64_t binsPerRoi = phN * pwN;
    const int64_t records = (roiEnd - roiBegin) * binsPerRoi;
    for (int64_t record = warpId; record < records; record += warpsPerCore) {
        const int64_t roiIdx = roiBegin + record / binsPerRoi;
        const int64_t bin = record - (record / binsPerRoi) * binsPerRoi;
        float pX = roisGm[boxSize + roiIdx] * scale;
        float pY = roisGm[boxSize * 2 + roiIdx] * scale;
        float rw = roisGm[boxSize * 3 + roiIdx] * scale;
        float rh = roisGm[boxSize * 4 + roiIdx] * scale;
        float theta = roisGm[boxSize * 5 + roiIdx];
        const int32_t bIdx = static_cast<int32_t>(roisGm[roiIdx]);
        const __gm__ float *gradBase = gradOutGm + (roiIdx * binsPerRoi + bin) * cN;
        float acc = gradBase[lane] + pX + pY + rw + rh + theta + static_cast<float>(bIdx);
        gradInGm[threadIdx.x] = acc;
    }
    return;
}
#elif SIMT_SMOKE == 6
{   // 5 + sinf/cosf 三角函数单测
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    const int64_t warpsPerCore = SIMT_GRAD_THREAD_NUM / SIMT_GRAD_WARP;
    const int64_t binsPerRoi = phN * pwN;
    const int64_t records = (roiEnd - roiBegin) * binsPerRoi;
    for (int64_t record = warpId; record < records; record += warpsPerCore) {
        const int64_t roiIdx = roiBegin + record / binsPerRoi;
        const int64_t bin = record - (record / binsPerRoi) * binsPerRoi;
        float pX = roisGm[boxSize + roiIdx] * scale;
        float pY = roisGm[boxSize * 2 + roiIdx] * scale;
        float rw = roisGm[boxSize * 3 + roiIdx] * scale;
        float rh = roisGm[boxSize * 4 + roiIdx] * scale;
        float theta = roisGm[boxSize * 5 + roiIdx] * (isClockwise ? -1.0f : 1.0f);
        const float sinT = sinf(theta);
        const float cosT = cosf(theta);
        const int32_t bIdx = static_cast<int32_t>(roisGm[roiIdx]);
        const __gm__ float *gradBase = gradOutGm + (roiIdx * binsPerRoi + bin) * cN;
        float acc = gradBase[lane] + pX + pY + rw + rh + sinT + cosT + static_cast<float>(bIdx);
        gradInGm[threadIdx.x] = acc;
    }
    return;
}
#elif SIMT_SMOKE == 7
{   // 6 + bilinear 全计算（grid 双层循环 + warp lane 分担 + 4 角地址），atomic 换普通写：
    // 隔离"重叠 cacheline atomic 模式"——本层崩=计算/循环/划分问题；本层过而 0 崩=重叠原子问题
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    const int64_t warpsPerCore = SIMT_GRAD_THREAD_NUM / SIMT_GRAD_WARP;
    const int64_t binsPerRoi = phN * pwN;
    const int64_t records = (roiEnd - roiBegin) * binsPerRoi;
    const int32_t maxGridH = static_cast<int32_t>((hN + phN - 1) / phN);
    const int32_t maxGridW = static_cast<int32_t>((wN + pwN - 1) / pwN);
    const int32_t hLim = static_cast<int32_t>(hN) - 1;
    const int32_t wLim = static_cast<int32_t>(wN) - 1;
    for (int64_t record = warpId; record < records; record += warpsPerCore) {
        const int64_t roiIdx = roiBegin + record / binsPerRoi;
        const int64_t bin = record - (record / binsPerRoi) * binsPerRoi;
        const int32_t pRow = static_cast<int32_t>(bin / pwN);
        const int32_t pCol = static_cast<int32_t>(bin - (bin / pwN) * pwN);
        float pX = roisGm[boxSize + roiIdx] * scale;
        float pY = roisGm[boxSize * 2 + roiIdx] * scale;
        float rw = roisGm[boxSize * 3 + roiIdx] * scale;
        float rh = roisGm[boxSize * 4 + roiIdx] * scale;
        float theta = roisGm[boxSize * 5 + roiIdx] * (isClockwise ? -1.0f : 1.0f);
        if (isAligned) { pX -= 0.5f; pY -= 0.5f; }
        else { rw = rw > 1.0f ? rw : 1.0f; rh = rh > 1.0f ? rh : 1.0f; }
        const float sinT = sinf(theta);
        const float cosT = cosf(theta);
        const float binH = rh / static_cast<float>(phN);
        const float binW = rw / static_cast<float>(pwN);
        int32_t gridH = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binH));
        int32_t gridW = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binW));
        if (gridH <= 0 || gridH > maxGridH) { gridH = 1; }
        if (gridW <= 0 || gridW > maxGridW) { gridW = 1; }
        const float gridSzH = binH / static_cast<float>(gridH);
        const float gridSzW = binW / static_cast<float>(gridW);
        const float invCount = 1.0f / static_cast<float>(gridW * gridH);
        const float deltaStartH = -0.5f * rh;
        const float deltaStartW = -0.5f * rw;
        const int32_t bIdx = static_cast<int32_t>(roisGm[roiIdx]);
        const __gm__ float *gradBase = gradOutGm + (roiIdx * binsPerRoi + bin) * cN;
        const int64_t rowStride = wN * cN;
        const int64_t batchBase = bIdx * hN * rowStride;
        for (int32_t iy = 0; iy < gridH; iy++) {
            const float yy = deltaStartH + static_cast<float>(pRow) * binH + (iy + 0.5f) * gridSzH;
            for (int32_t ix = 0; ix < gridW; ix++) {
                const float xx = deltaStartW + static_cast<float>(pCol) * binW + (ix + 0.5f) * gridSzW;
                float x = yy * sinT + xx * cosT + pX;
                float y = yy * cosT - xx * sinT + pY;
                if (y < -1.0f || y > static_cast<float>(hN) || x < -1.0f || x > static_cast<float>(wN)) {
                    continue;
                }
                if (y <= 0.0f) { y = 0.0f; }
                if (x <= 0.0f) { x = 0.0f; }
                int32_t yl = static_cast<int32_t>(y);
                int32_t xl = static_cast<int32_t>(x);
                int32_t yh; int32_t xh;
                if (yl >= hLim) { yl = hLim; yh = yl; y = static_cast<float>(yl); } else { yh = yl + 1; }
                if (xl >= wLim) { xl = wLim; xh = xl; x = static_cast<float>(xl); } else { xh = xl + 1; }
                const float ly = y - static_cast<float>(yl);
                const float lx = x - static_cast<float>(xl);
                const float w4 = ly * lx;
                const float w1 = w4 + 1.0f - ly - lx;
                const float w2 = lx - w4;
                const float w3 = ly - w4;
                const int64_t rowY = batchBase + static_cast<int64_t>(yl) * rowStride;
                const int64_t rowYp = batchBase + static_cast<int64_t>(yh) * rowStride;
                const int64_t off11 = rowY + static_cast<int64_t>(xl) * cN;
                const int64_t off12 = rowY + static_cast<int64_t>(xh) * cN;
                const int64_t off21 = rowYp + static_cast<int64_t>(xl) * cN;
                const int64_t off22 = rowYp + static_cast<int64_t>(xh) * cN;
                for (int64_t d = lane; d < cN; d += SIMT_GRAD_WARP) {
                    const float g = gradBase[d] * invCount;
                    // 与完整逻辑唯一差异：普通写替代 atomic（重叠 cacheline 写模式保留）
                    gradInGm[off11 + d] = g * w1;
                    gradInGm[off12 + d] = g * w2;
                    gradInGm[off21 + d] = g * w3;
                    gradInGm[off22 + d] = g * w4;
                }
            }
        }
    }
    return;
}
#elif SIMT_SMOKE == 8
{   // [结构性替代-空间块认领] 零原子/零 workspace/零核间同步（根因：A5 重叠 cacheline
    // atomic 写崩溃，见轮次 11）。grad_input (B,H,W,C) 按 (b,h) 行切块，全部核×warp
    // 全局 grid-stride 唯一认领行块；每 warp 遍历全部 rois——bbox y 范围预判相交才深入
    // bins×采样点——采样点落点在本行的角贡献普通 RMW 累加。行块全局唯一 writer，
    // float 粒度独立无冲突，与原逐采样点散射数学等价（加法交换）。
    // grad_input 预清零契约不变（桥接层 at::zeros）。
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    const int64_t warpsPerCore = SIMT_GRAD_THREAD_NUM / SIMT_GRAD_WARP;
    const int64_t coreId = simtParam[8];
    const int64_t numCores = simtParam[9];
    const int64_t bDim = simtParam[10];
    const int64_t globalWarp = coreId * warpsPerCore + warpId;
    const int64_t totalWarps = numCores * warpsPerCore;
    const int64_t totalBlocks = bDim * hN;
    const int64_t rowStride = wN * cN;
    const int32_t maxGridH = static_cast<int32_t>((hN + phN - 1) / phN);
    const int32_t maxGridW = static_cast<int32_t>((wN + pwN - 1) / pwN);
    const int32_t hLim = static_cast<int32_t>(hN) - 1;
    const int32_t wLim = static_cast<int32_t>(wN) - 1;
    const int64_t binsPerRoi = phN * pwN;

    for (int64_t block = globalWarp; block < totalBlocks; block += totalWarps) {
        const int64_t bIdx = block / hN;
        const int64_t h = block - (block / hN) * hN;
        const float hRow = static_cast<float>(h);
        const int64_t rowBase = bIdx * hN * rowStride + h * rowStride;
        for (int64_t roiIdx = 0; roiIdx < boxSize; roiIdx++) {
            // roi 参数与预处理（与标量版逐项一致）
            float pX = roisGm[boxSize + roiIdx] * scale;
            float pY = roisGm[boxSize * 2 + roiIdx] * scale;
            float rw = roisGm[boxSize * 3 + roiIdx] * scale;
            float rh = roisGm[boxSize * 4 + roiIdx] * scale;
            float theta = roisGm[boxSize * 5 + roiIdx] * (isClockwise ? -1.0f : 1.0f);
            if (isAligned) {
                pX -= 0.5f;
                pY -= 0.5f;
            } else {
                rw = rw > 1.0f ? rw : 1.0f;
                rh = rh > 1.0f ? rh : 1.0f;
            }
            if (bIdx != static_cast<int32_t>(roisGm[roiIdx])) {
                continue;
            }
            const float sinT = sinf(theta);
            const float cosT = cosf(theta);
            // bbox y 范围预判：旋转矩形 y 半径 = 0.5*(rw*|sin|+rh*|cos|)，含双线性 ±1 邻域
            const float absSin = sinT < 0.0f ? -sinT : sinT;
            const float absCos = cosT < 0.0f ? -cosT : cosT;
            const float yR = 0.5f * (rw * absSin + rh * absCos) + 1.0f;
            if (hRow < pY - yR || hRow > pY + yR) {
                continue;
            }
            const float binH = rh / static_cast<float>(phN);
            const float binW = rw / static_cast<float>(pwN);
            int32_t gridH = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binH));
            int32_t gridW = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binW));
            if (gridH <= 0 || gridH > maxGridH) {
                gridH = 1;
            }
            if (gridW <= 0 || gridW > maxGridW) {
                gridW = 1;
            }
            const float gridSzH = binH / static_cast<float>(gridH);
            const float gridSzW = binW / static_cast<float>(gridW);
            const float invCount = 1.0f / static_cast<float>(gridW * gridH);
            const float deltaStartH = -0.5f * rh;
            const float deltaStartW = -0.5f * rw;
            const __gm__ float *gradBase = gradOutGm + roiIdx * binsPerRoi * cN;

            for (int32_t bin = 0; bin < static_cast<int32_t>(binsPerRoi); bin++) {
                const int32_t pRow = bin / static_cast<int32_t>(pwN);
                const int32_t pCol = bin - pRow * static_cast<int32_t>(pwN);
                for (int32_t iy = 0; iy < gridH; iy++) {
                    const float yy = deltaStartH + static_cast<float>(pRow) * binH + (iy + 0.5f) * gridSzH;
                    for (int32_t ix = 0; ix < gridW; ix++) {
                        const float xx = deltaStartW + static_cast<float>(pCol) * binW + (ix + 0.5f) * gridSzW;
                        // 反向梯度旋转（转置共轭）
                        float x = yy * sinT + xx * cosT + pX;
                        float y = yy * cosT - xx * sinT + pY;
                        if (y < -1.0f || y > static_cast<float>(hN) || x < -1.0f || x > static_cast<float>(wN)) {
                            continue;
                        }
                        if (y <= 0.0f) {
                            y = 0.0f;
                        }
                        if (x <= 0.0f) {
                            x = 0.0f;
                        }
                        int32_t yl = static_cast<int32_t>(y);
                        int32_t xl = static_cast<int32_t>(x);
                        int32_t yh;
                        int32_t xh;
                        if (yl >= hLim) {
                            yl = hLim;
                            yh = yl;
                            y = static_cast<float>(yl);
                        } else {
                            yh = yl + 1;
                        }
                        if (xl >= wLim) {
                            xl = wLim;
                            xh = xl;
                            x = static_cast<float>(xl);
                        } else {
                            xh = xl + 1;
                        }
                        const float ly = y - static_cast<float>(yl);
                        const float lx = x - static_cast<float>(xl);
                        const float w4 = ly * lx;
                        const float w1 = w4 + 1.0f - ly - lx;
                        const float w2 = lx - w4;
                        const float w3 = ly - w4;
                        const __gm__ float *gradRow = gradBase + static_cast<int64_t>(bin) * cN;
                        // 仅处理落在本行 (h) 的角：yl==h → (xl,yl)/(xh,yl)；yh==h（且 yh!=yl）→
                        // (xl,yh)/(xh,yh)。行块唯一 writer，普通 RMW 累加。
                        const bool onYL = (yl == static_cast<int32_t>(h));
                        const bool onYH = (yh != yl) && (yh == static_cast<int32_t>(h));
                        if (!onYL && !onYH) {
                            continue;
                        }
                        const int64_t colL = static_cast<int64_t>(xl) * cN;
                        const int64_t colH = static_cast<int64_t>(xh) * cN;
                        for (int64_t d = lane; d < cN; d += SIMT_GRAD_WARP) {
                            const float g = gradRow[d] * invCount;
                            if (onYL) {
                                gradInGm[rowBase + colL + d] += g * w1;
                                gradInGm[rowBase + colH + d] += g * w2;
                            }
                            if (onYH) {
                                gradInGm[rowBase + colL + d] += g * w3;
                                gradInGm[rowBase + colH + d] += g * w4;
                            }
                        }
                    }
                }
            }
        }
    }
    return;
}
#elif SIMT_SMOKE == 9
{   // [空间块认领 v2-性能优化] 针对轮次 14 定位的三项劣化根因：
    //   ① 每(块,roi)预判的 sin/cos + 6 参数读（9377 rois × 5336 行块 = 5000 万对 × ~60
    //      指令，预判淹没计算）→ 块粒度 8 行（预判对数 /8）+ 三层预判链（batch 1 读粗判 →
    //      yRange 上界 0.5*(rw+rh)+1 无三角函数粗判 → sin/cos 精判，sin/cos 降至粗判通过数）
    //   ② 相交行块的 grad_output 全量重复读（小 rois 档固定开销）→ bin 级 y 范围 4 端点
    //      过滤，仅相交 bin 进采样点循环
    //   ③ 深入路径无 bin 过滤（49 bin 仅 ~7 相交）→ 同 ② 覆盖
    // 块唯一认领/RMW 累加/边界钳位等价性与 SMOKE=8 完全一致。
    constexpr int32_t SM_ROWS = 8;
    constexpr int32_t SM_GREG = 8;
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    // [v4 实锚] VF 线程数运行时可变（小 rois 档 128 / 大 rois 1024，见主调 dim3），
    // grid-stride 步长必须按实际 blockDim.x 计算（constexpr 在降档时会错乱认领）
    const int64_t warpsPerCore = blockDim.x / SIMT_GRAD_WARP;
    const int64_t coreId = simtParam[8];
    const int64_t numCores = simtParam[9];
    const int64_t bDim = simtParam[10];
    const int64_t globalWarp = coreId * warpsPerCore + warpId;
    const int64_t totalWarps = numCores * warpsPerCore;
    const int64_t blocksPerBatch = (hN + SM_ROWS - 1) / SM_ROWS;
    const int64_t totalBlocks = bDim * blocksPerBatch;
    const int64_t rowStride = wN * cN;
    const int32_t maxGridH = static_cast<int32_t>((hN + phN - 1) / phN);
    const int32_t maxGridW = static_cast<int32_t>((wN + pwN - 1) / pwN);
    const int32_t hLim = static_cast<int32_t>(hN) - 1;
    const int32_t wLim = static_cast<int32_t>(wN) - 1;
    const int64_t binsPerRoi = phN * pwN;
    const int32_t phI = static_cast<int32_t>(phN);
    const int32_t pwI = static_cast<int32_t>(pwN);

    for (int64_t block = globalWarp; block < totalBlocks; block += totalWarps) {
        const int64_t bIdx = block / blocksPerBatch;
        const int64_t rowStart = (block - bIdx * blocksPerBatch) * SM_ROWS;
        int64_t rowEnd = rowStart + SM_ROWS;
        if (rowEnd > hN) {
            rowEnd = hN;
        }
        const float fRowStart = static_cast<float>(rowStart);
        const float fRowEnd = static_cast<float>(rowEnd);
        const int64_t batchRowBase = bIdx * hN * rowStride;
        for (int64_t roiIdx = 0; roiIdx < boxSize; roiIdx++) {
            // 层1：batch 粗判（单次 GM 读即过滤跨 batch 的 roi）
            if (bIdx != static_cast<int32_t>(roisGm[roiIdx])) {
                continue;
            }
            float pX = roisGm[boxSize + roiIdx] * scale;
            float pY = roisGm[boxSize * 2 + roiIdx] * scale;
            float rw = roisGm[boxSize * 3 + roiIdx] * scale;
            float rh = roisGm[boxSize * 4 + roiIdx] * scale;
            if (isAligned) {
                pX -= 0.5f;
                pY -= 0.5f;
            } else {
                rw = rw > 1.0f ? rw : 1.0f;
                rh = rh > 1.0f ? rh : 1.0f;
            }
            // 层2：yRange 上界粗判（无三角函数：0.5*(rw*|sin|+rh*|cos|) <= 0.5*(rw+rh)）
            const float yRUp = 0.5f * (rw + rh) + 1.0f;
            if (fRowEnd <= pY - yRUp || fRowStart >= pY + yRUp) {
                continue;
            }
            // 层3：sin/cos 精判（仅粗判通过对才计算三角函数）
            float theta = roisGm[boxSize * 5 + roiIdx] * (isClockwise ? -1.0f : 1.0f);
            const float sinT = sinf(theta);
            const float cosT = cosf(theta);
            const float absSin = sinT < 0.0f ? -sinT : sinT;
            const float absCos = cosT < 0.0f ? -cosT : cosT;
            const float yR = 0.5f * (rw * absSin + rh * absCos) + 1.0f;
            if (fRowEnd <= pY - yR || fRowStart >= pY + yR) {
                continue;
            }
            const float binH = rh / static_cast<float>(phN);
            const float binW = rw / static_cast<float>(pwN);
            int32_t gridH = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binH));
            int32_t gridW = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binW));
            if (gridH <= 0 || gridH > maxGridH) {
                gridH = 1;
            }
            if (gridW <= 0 || gridW > maxGridW) {
                gridW = 1;
            }
            const float gridSzH = binH / static_cast<float>(gridH);
            const float gridSzW = binW / static_cast<float>(gridW);
            const float invCount = 1.0f / static_cast<float>(gridW * gridH);
            const float deltaStartH = -0.5f * rh;
            const float deltaStartW = -0.5f * rw;
            const __gm__ float *gradBase = gradOutGm + roiIdx * binsPerRoi * cN;

            for (int32_t pRow = 0; pRow < phI; pRow++) {
                const float yyLo = deltaStartH + static_cast<float>(pRow) * binH;
                const float yyHi = yyLo + binH;
                // [两级 bin 过滤-pRow 粗判] x 取全域保守贡献（±0.5*rw*|sin|），先过滤整条
                // pRow 行带——不与块行域相交的 pRow 直接跳过（含其全部 pCol），仅相交行带
                // 进入 pCol 的 4 端点精判；保守边界保证不漏
                const float yyLoC = yyLo * cosT;
                const float yyHiC = yyHi * cosT;
                const float yyTermLo = yyLoC < yyHiC ? yyLoC : yyHiC;
                const float yyTermHi = yyLoC > yyHiC ? yyLoC : yyHiC;
                const float prLo = pY + yyTermLo - 0.5f * rw * absSin - 1.0f;
                const float prHi = pY + yyTermHi + 0.5f * rw * absSin + 1.0f;
                if (prHi < fRowStart - 1.0f || prLo > fRowEnd) {
                    continue;
                }
                for (int32_t pCol = 0; pCol < pwI; pCol++) {
                    const float xxLo = deltaStartW + static_cast<float>(pCol) * binW;
                    const float xxHi = xxLo + binW;
                    // bin 级 y 范围（4 端点解析）：y = yy*cosT - xx*sinT + pY，
                    // 与块行域 [rowStart-1, rowEnd]（含 yl/yh ±1 邻域）不相交则整 bin 跳过
                    const float ya = yyLo * cosT - xxLo * sinT + pY;
                    const float yb = yyHi * cosT - xxLo * sinT + pY;
                    const float yc = yyLo * cosT - xxHi * sinT + pY;
                    const float yd = yyHi * cosT - xxHi * sinT + pY;
                    float yLo = ya < yb ? ya : yb;
                    yLo = yLo < yc ? yLo : yc;
                    yLo = yLo < yd ? yLo : yd;
                    float yHi = ya > yb ? ya : yb;
                    yHi = yHi > yc ? yHi : yc;
                    yHi = yHi > yd ? yHi : yd;
                    if (yHi < fRowStart - 1.0f || yLo > fRowEnd) {
                        continue;
                    }
                    const __gm__ float *gradRow = gradBase + static_cast<int64_t>(pRow) * pwI * cN +
                        static_cast<int64_t>(pCol) * cN;
                    // [寄存器复用] 同 bin 的 gridH*gridW 个采样点共享同一 gradRow：
                    // lane 预读自己的 c 槽（SM_GREG=8 个，覆盖 cN<=256）入寄存器，
                    // 采样点 d 循环复用寄存器；cN>256 的槽回退 GM 读（防御分支）
                    float gReg[SM_GREG];
                    for (int32_t k = 0; k < SM_GREG; k++) {
                        const int64_t dReg = lane + static_cast<int64_t>(k) * SIMT_GRAD_WARP;
                        gReg[k] = dReg < cN ? gradRow[dReg] : 0.0f;
                    }
                    for (int32_t iy = 0; iy < gridH; iy++) {
                        const float yy = yyLo + (iy + 0.5f) * gridSzH;
                        for (int32_t ix = 0; ix < gridW; ix++) {
                            const float xx = xxLo + (ix + 0.5f) * gridSzW;
                            // 反向梯度旋转（转置共轭）
                            float x = yy * sinT + xx * cosT + pX;
                            float y = yy * cosT - xx * sinT + pY;
                            if (y < -1.0f || y > static_cast<float>(hN) || x < -1.0f || x > static_cast<float>(wN)) {
                                continue;
                            }
                            if (y <= 0.0f) {
                                y = 0.0f;
                            }
                            if (x <= 0.0f) {
                                x = 0.0f;
                            }
                            int32_t yl = static_cast<int32_t>(y);
                            int32_t xl = static_cast<int32_t>(x);
                            int32_t yh;
                            int32_t xh;
                            if (yl >= hLim) {
                                yl = hLim;
                                yh = yl;
                                y = static_cast<float>(yl);
                            } else {
                                yh = yl + 1;
                            }
                            if (xl >= wLim) {
                                xl = wLim;
                                xh = xl;
                                x = static_cast<float>(xl);
                            } else {
                                xh = xl + 1;
                            }
                            const float ly = y - static_cast<float>(yl);
                            const float lx = x - static_cast<float>(xl);
                            const float w4 = ly * lx;
                            const float w1 = w4 + 1.0f - ly - lx;
                            const float w2 = lx - w4;
                            const float w3 = ly - w4;
                            // yl/yh 落在块行域 [rowStart, rowEnd) 的角由本块负责（行块唯一 writer）
                            const bool inYL = yl >= static_cast<int32_t>(rowStart) && yl < static_cast<int32_t>(rowEnd);
                            const bool inYH = yh != yl && yh >= static_cast<int32_t>(rowStart) &&
                                yh < static_cast<int32_t>(rowEnd);
                            if (!inYL && !inYH) {
                                continue;
                            }
                            const int64_t colL = static_cast<int64_t>(xl) * cN;
                            const int64_t colH = static_cast<int64_t>(xh) * cN;
                            int32_t k = 0;
                            for (int64_t d = lane; d < cN; d += SIMT_GRAD_WARP, k++) {
                                // 同 bin 采样点共享 grad 值：寄存器复用（cN>256 槽回退 GM 读）
                                float g = k < SM_GREG ? gReg[k] : gradRow[d];
                                g *= invCount;
                                if (inYL) {
                                    gradInGm[batchRowBase + static_cast<int64_t>(yl) * rowStride + colL + d] += g * w1;
                                    gradInGm[batchRowBase + static_cast<int64_t>(yl) * rowStride + colH + d] += g * w2;
                                }
                                if (inYH) {
                                    gradInGm[batchRowBase + static_cast<int64_t>(yh) * rowStride + colL + d] += g * w3;
                                    gradInGm[batchRowBase + static_cast<int64_t>(yh) * rowStride + colH + d] += g * w4;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return;
}
#endif
    const int64_t lane = threadIdx.x % SIMT_GRAD_WARP;
    const int64_t warpId = threadIdx.x / SIMT_GRAD_WARP;
    const int64_t warpsPerCore = SIMT_GRAD_THREAD_NUM / SIMT_GRAD_WARP;
    const int64_t binsPerRoi = phN * pwN;
    const int64_t records = (roiEnd - roiBegin) * binsPerRoi;
    // 采样 grid 域外防御上界（与标量版 [fix-507034] 一致）：合法 grid <= ceil(feature/pooled)
    const int32_t maxGridH = static_cast<int32_t>((hN + phN - 1) / phN);
    const int32_t maxGridW = static_cast<int32_t>((wN + pwN - 1) / pwN);
    const int32_t hLim = static_cast<int32_t>(hN) - 1;
    const int32_t wLim = static_cast<int32_t>(wN) - 1;

    for (int64_t record = warpId; record < records; record += warpsPerCore) {
        const int64_t roiIdx = roiBegin + record / binsPerRoi;
        const int64_t bin = record - (record / binsPerRoi) * binsPerRoi;
        const int32_t pRow = static_cast<int32_t>(bin / pwN);
        const int32_t pCol = static_cast<int32_t>(bin - (bin / pwN) * pwN);

        // rois SoA 列布局（第 k 参数列基址 k*boxSize；batch_idx 实际恒为整数值，
        // 截断与标量版 Cast(CAST_RINT) 在整数域等价）
        float pX = roisGm[boxSize + roiIdx] * scale;
        float pY = roisGm[boxSize * 2 + roiIdx] * scale;
        float rw = roisGm[boxSize * 3 + roiIdx] * scale;
        float rh = roisGm[boxSize * 4 + roiIdx] * scale;
        float theta = roisGm[boxSize * 5 + roiIdx] * (isClockwise ? -1.0f : 1.0f);
        if (isAligned) {
            pX -= 0.5f;
            pY -= 0.5f;
        } else {
            rw = rw > 1.0f ? rw : 1.0f;
            rh = rh > 1.0f ? rh : 1.0f;
        }
        const float sinT = sinf(theta);
        const float cosT = cosf(theta);

        const float binH = rh / static_cast<float>(phN);
        const float binW = rw / static_cast<float>(pwN);
        int32_t gridH = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binH));
        int32_t gridW = sRatio > 0 ? sRatio : static_cast<int32_t>(ceilf(binW));
        if (gridH <= 0 || gridH > maxGridH) {
            gridH = 1;
        }
        if (gridW <= 0 || gridW > maxGridW) {
            gridW = 1;
        }
        const float gridSzH = binH / static_cast<float>(gridH);
        const float gridSzW = binW / static_cast<float>(gridW);
        const float invCount = 1.0f / static_cast<float>(gridW * gridH);
        const float deltaStartH = -0.5f * rh;
        const float deltaStartW = -0.5f * rw;

        const int32_t bIdx = static_cast<int32_t>(roisGm[roiIdx]);
        const __gm__ float *gradBase = gradOutGm + (roiIdx * binsPerRoi + bin) * cN;
        const int64_t rowStride = wN * cN;
        const int64_t batchBase = bIdx * hN * rowStride;

        for (int32_t iy = 0; iy < gridH; iy++) {
            const float yy = deltaStartH + static_cast<float>(pRow) * binH + (iy + 0.5f) * gridSzH;
            for (int32_t ix = 0; ix < gridW; ix++) {
                const float xx = deltaStartW + static_cast<float>(pCol) * binW + (ix + 0.5f) * gridSzW;
                // 反向梯度旋转（转置共轭，注意与前向公式不同）
                float x = yy * sinT + xx * cosT + pX;
                float y = yy * cosT - xx * sinT + pY;
                if (y < -1.0f || y > static_cast<float>(hN) || x < -1.0f || x > static_cast<float>(wN)) {
                    continue;
                }
                if (y <= 0.0f) {
                    y = 0.0f;
                }
                if (x <= 0.0f) {
                    x = 0.0f;
                }
                int32_t yl = static_cast<int32_t>(y);
                int32_t xl = static_cast<int32_t>(x);
                int32_t yh;
                int32_t xh;
                if (yl >= hLim) {
                    yl = hLim;
                    yh = yl;
                    y = static_cast<float>(yl);
                } else {
                    yh = yl + 1;
                }
                if (xl >= wLim) {
                    xl = wLim;
                    xh = xl;
                    x = static_cast<float>(xl);
                } else {
                    xh = xl + 1;
                }
                const float ly = y - static_cast<float>(yl);
                const float lx = x - static_cast<float>(xl);
                const float w4 = ly * lx;
                const float w1 = w4 + 1.0f - ly - lx;
                const float w2 = lx - w4;
                const float w3 = ly - w4;

                const int64_t rowY = batchBase + static_cast<int64_t>(yl) * rowStride;
                const int64_t rowYp = batchBase + static_cast<int64_t>(yh) * rowStride;
                const int64_t off11 = rowY + static_cast<int64_t>(xl) * cN;
                const int64_t off12 = rowY + static_cast<int64_t>(xh) * cN;
                const int64_t off21 = rowYp + static_cast<int64_t>(xl) * cN;
                const int64_t off22 = rowYp + static_cast<int64_t>(xh) * cN;

                for (int64_t d = lane; d < cN; d += SIMT_GRAD_WARP) {
                    const float g = gradBase[d] * invCount;
                    // 无条件 4 角累加（边界退化角权重数学为 0，与标量版 CopyOut 语义一致）
                    (void)asc_atomic_add(gradInGm + off11 + d, g * w1);
                    (void)asc_atomic_add(gradInGm + off12 + d, g * w2);
                    (void)asc_atomic_add(gradInGm + off21 + d, g * w3);
                    (void)asc_atomic_add(gradInGm + off22 + d, g * w4);
                }
            }
        }
    }
}

__aicore__ inline void SimtRoiAlignRotatedGrad(GM_ADDR rois, GM_ADDR grad_output, GM_ADDR grad_input,
    const NpuRoiAlignRotatedGradTilingData *__restrict tiling_data, TBuf<TPosition::VECCALC> &simtParamUb) {
    const uint32_t coreId = GetBlockIdx();
    uint32_t coreRois = tiling_data->coreRoisNums;
    uint32_t startOffset;
    if (coreId < tiling_data->coreRoisTail) {
        coreRois += 1;
        startOffset = coreRois * coreId;
    } else {
        startOffset = coreRois * coreId + tiling_data->coreRoisTail;
    }
    // 标量参数走 UB 参数块（内置 avg_pool SIMT 标准模式），替代 15 个直传标量
    auto simtParam = simtParamUb.Get<int64_t>();
    simtParam.SetValue(0, static_cast<int64_t>(tiling_data->boxSize));
    simtParam.SetValue(1, static_cast<int64_t>(startOffset));
    simtParam.SetValue(2, static_cast<int64_t>(startOffset + coreRois));
    simtParam.SetValue(3, static_cast<int64_t>(tiling_data->channelNum));
    simtParam.SetValue(4, static_cast<int64_t>(tiling_data->height));
    simtParam.SetValue(5, static_cast<int64_t>(tiling_data->width));
    simtParam.SetValue(6, static_cast<int64_t>(tiling_data->pooledHeight));
    simtParam.SetValue(7, static_cast<int64_t>(tiling_data->pooledWidth));
    simtParam.SetValue(8, static_cast<int64_t>(coreId));
    simtParam.SetValue(9, static_cast<int64_t>(GetBlockNum()));
    simtParam.SetValue(10, static_cast<int64_t>(tiling_data->batchSize));
    DataSyncBarrier<MemDsbT::UB>();
    // grad_input 清零契约不变：桥接层 csrc at::zeros 是唯一清零来源，kernel 零 plain 写
    // [v4 实锚] VF 线程数运行时降档：极小 rois 档（<=16）620μs 固定开销与核数无关
    // （降核无效，v4 报告），收敛于 VF launch 链路（1024 线程启动 + UB 参数块 +
    // DataSyncBarrier）——小 rois 档 128 线程启动，若 launch 成本 ∝ 线程数则固定开销
    // 降 8 倍；大 rois 满 1024 线程保持块认领并行度。VF 内 warpsPerCore 按 blockDim.x
    // 运行时计算（已同步修改）
    const int64_t launchThreads = static_cast<int64_t>(tiling_data->boxSize) <= 16
        ? SIMT_GRAD_THREAD_NUM_SMALL : SIMT_GRAD_THREAD_NUM;
    asc_vf_call<SimtRoiAlignRotatedGradVF>(cce::dim3(static_cast<uint32_t>(launchThreads)),
        reinterpret_cast<__gm__ float *>(rois), reinterpret_cast<__gm__ float *>(grad_output),
        reinterpret_cast<__gm__ float *>(grad_input), (__ubuf__ int64_t *)simtParam.GetPhyAddr(),
        tiling_data->spatialScale, static_cast<int32_t>(tiling_data->aligned),
        static_cast<int32_t>(tiling_data->clockwise), static_cast<int32_t>(tiling_data->samplingRatio));
}
#endif // ROI_GRAD_SIMT_ENABLED

class KernelNpuRoiAlignRotatedGrad {
  public:
    __aicore__ inline KernelNpuRoiAlignRotatedGrad() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR rois, GM_ADDR grad_output, GM_ADDR grad_input,
        const NpuRoiAlignRotatedGradTilingData *__restrict tiling_data) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        coreRoisNums = tiling_data->coreRoisNums;
        coreRoisTail = tiling_data->coreRoisTail;
        boxSize = tiling_data->boxSize;
        pooledWidth = tiling_data->pooledWidth;
        pooledHeight = tiling_data->pooledHeight;
        batchSize = tiling_data->batchSize;
        channelNum = tiling_data->channelNum;
        width = tiling_data->width;
        height = tiling_data->height;
        aligned = tiling_data->aligned;
        clockwise = tiling_data->clockwise;
        samplingRatio = tiling_data->samplingRatio;
        spatialScale = tiling_data->spatialScale;

        dataSize = 32 / sizeof(DTYPE_INPUT);
        alignChannelNum = (channelNum + dataSize - 1) / dataSize;
        alignChannelNum = alignChannelNum * dataSize;

        // C 对齐且 bin 网格不大时，按 roi 整块读 grad_output（49 次 1KB 读合并为 1 次），
        // 消除每 bin 的 MTE2 DataCopy 与 3 组事件对；否则回退逐 bin 路径
        fusedGradRead = (channelNum == alignChannelNum) && (pooledHeight * pooledWidth <= 64);

        // [三阶段优化-向量化+RegBase] 坐标预计算启用条件（需在 InitBuffer 前确定）
        // [二分开关] 置 0 回退原版逐采样点路径：用于定位反向精度错误是批量发射
        // 引入还是既有缺陷（test2 走原版路径也 FAIL，指向后者为主）
#ifndef ROI_BIN_BATCH_ENABLED
#define ROI_BIN_BATCH_ENABLED 1
#endif
        useBinBatch = ROI_BIN_BATCH_ENABLED && samplingRatio == 2 && fusedGradRead && channelNum <= 256;
        useCoordVf = ROI_VF_COORD_ENABLED && useBinBatch &&
            static_cast<uint64_t>(pooledHeight) * pooledWidth * 4 <= roirotated::COORD_MAX_S &&
            channelNum <= 256;

        uint32_t coreId = GetBlockIdx();
        if (coreId < coreRoisTail) {
            coreRoisNums += 1;
            startOffset = coreRoisNums * coreId;
        } else {
            startOffset = coreRoisNums * coreId + coreRoisTail;
        }

        eventIdMte2ToV = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        eventIdMte3ToV = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
        eventIdVToMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
        eventIdVToMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
        eventIdMte3ToMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());

        copyParams = {2, static_cast<uint16_t>(channelNum * 2 / dataSize), 0,
            static_cast<uint16_t>((width - 2) * channelNum / dataSize)};

        inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(input),
            static_cast<uint64_t>(batchSize) * channelNum * height * width);
        roisGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ DTYPE_INPUT *>(rois), static_cast<uint64_t>(boxLength) * boxSize);
        gradOutputsGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(grad_output),
            static_cast<uint64_t>(boxSize) * channelNum * pooledHeight * pooledWidth);
        gradInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(grad_input),
            static_cast<uint64_t>(batchSize) * channelNum * height * width);
        InitBuffer();
    }

    __aicore__ inline void Process() {
        GetLocalTensor();
        uint32_t computeBatchSize = constComputeBatchSize;
        uint32_t computeBatchNum = (coreRoisNums + constComputeBatchSize - 1) / constComputeBatchSize;
        // [fix-507035] 已移除 pass1 ClearBBox 清零 + MTE3 排空 + SyncAll：桥接层 csrc 对
        // grad_input 无条件 at::zeros 全量预清零（与 A2/A3 同一清零来源），kernel 内的
        // plain MTE3 清零写与其他核 pass2 的 SetAtomicAdd atomic 写并发到重叠 GM cacheline，
        // 在 cbs=1（roi 数 < 核数，UT 16 roi 摊 ~40 核即命中）时必现 aivec exception
        // 507035。移除后 A5 写路径与 A2/A3 完全一致（仅 atomic 写，无 plain 写）。
        // pass2: scatter 累积（原逻辑）
        for (uint32_t taskBatchIdx = 0; taskBatchIdx < computeBatchNum; taskBatchIdx++) {
            uint32_t offset = startOffset + taskBatchIdx * constComputeBatchSize;
            if (taskBatchIdx == computeBatchNum - 1) {
                computeBatchSize = coreRoisNums - taskBatchIdx * computeBatchSize;
            }
            uint32_t alignComputeBatchNum = (computeBatchSize + dataSize - 1) / dataSize;
            alignComputeBatchNum = alignComputeBatchNum * dataSize;
            CopyIn(offset, computeBatchSize);
            for (uint32_t taskIdx = 0; taskIdx < computeBatchSize; taskIdx++) {
                Compute(taskIdx, offset + taskIdx);
            }
        }
    }

    __aicore__ inline void InitBuffer() {
        pipe.InitBuffer(idxUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(xUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(yUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(hUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(wUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(angleUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(cosUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(sinUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(binSizeHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(binSizeWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(binGridWUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(binGridHUb, constComputeBatchSize * sizeof(int32_t));

        pipe.InitBuffer(binGridSizeWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(binGridSizeHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(deltaStartWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(deltaStartHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(countTmpUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(countUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(tmpUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(gradBinUb, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW1Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW2Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW3Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW4Ub, alignChannelNum * sizeof(DTYPE_INPUT));

        // [三阶段优化-向量化+RegBase] 坐标预计算启用条件：ratio==2（grid 2×2，bin 恰 4 采样点，
        // 支持批量事件对）+ fused 读 + UB 预算内。不满足时回退原逐点标量路径。
        useCoordVf = ROI_VF_COORD_ENABLED && samplingRatio == 2 && fusedGradRead &&
            static_cast<uint64_t>(pooledHeight) * pooledWidth * 4 <= roirotated::COORD_MAX_S &&
            channelNum <= 256;
        pipe.InitBuffer(gradOutUb, (useBinBatch ? 16 : 4) * alignChannelNum * sizeof(DTYPE_INPUT));
        if (useCoordVf) {
            pipe.InitBuffer(coordParamUb, roirotated::COORD_PARAM_NUM * sizeof(float));
            pipe.InitBuffer(coordIParamUb, roirotated::COORD_IPARAM_NUM * sizeof(int32_t));
            pipe.InitBuffer(wOutUb, 4 * roirotated::COORD_MAX_S * sizeof(float));
            pipe.InitBuffer(idxOutUb, 4 * roirotated::COORD_MAX_S * sizeof(int32_t));
        }

        if (fusedGradRead) {
            pipe.InitBuffer(gradRoiUb, pooledHeight * pooledWidth * alignChannelNum * sizeof(DTYPE_INPUT));
        }

        pipe.InitBuffer(tmpChannelUb, alignChannelNum * sizeof(DTYPE_INPUT));
    }

    __aicore__ inline void GetLocalTensor() {
        idxLocal = idxUb.Get<int32_t>();
        xLocal = xUb.Get<DTYPE_INPUT>();
        yLocal = yUb.Get<DTYPE_INPUT>();
        hLocal = hUb.Get<DTYPE_INPUT>();
        wLocal = wUb.Get<DTYPE_INPUT>();
        angleLocal = angleUb.Get<DTYPE_INPUT>();

        cosLocal = cosUb.Get<DTYPE_INPUT>();
        sinLocal = sinUb.Get<DTYPE_INPUT>();

        binSizeHLocal = binSizeHUb.Get<DTYPE_INPUT>();
        binSizeWLocal = binSizeWUb.Get<DTYPE_INPUT>();

        binGridWLocal = binGridWUb.Get<int32_t>();
        binGridHLocal = binGridHUb.Get<int32_t>();

        binGridSizeWLocal = binGridSizeWUb.Get<DTYPE_INPUT>();
        binGridSizeHLocal = binGridSizeHUb.Get<DTYPE_INPUT>();

        deltaStartWLocal = deltaStartWUb.Get<DTYPE_INPUT>();
        deltaStartHLocal = deltaStartHUb.Get<DTYPE_INPUT>();

        countTmpLocal = countTmpUb.Get<int32_t>();
        countLocal = countUb.Get<DTYPE_INPUT>();
        tmpLocal = tmpUb.Get<DTYPE_INPUT>();

        gradBinLocal = gradBinUb.Get<DTYPE_INPUT>();
        gradW1Local = gradW1Ub.Get<DTYPE_INPUT>();
        gradW2Local = gradW2Ub.Get<DTYPE_INPUT>();
        gradW3Local = gradW3Ub.Get<DTYPE_INPUT>();
        gradW4Local = gradW4Ub.Get<DTYPE_INPUT>();

        gradOutLocal = gradOutUb.Get<DTYPE_INPUT>();

        if (fusedGradRead) {
            gradRoiLocal = gradRoiUb.Get<DTYPE_INPUT>();
        }

        if (useCoordVf) {
            coordParamLocal = coordParamUb.Get<float>();
            coordIParamLocal = coordIParamUb.Get<int32_t>();
            wOutLocal = wOutUb.Get<float>();
            idxOutLocal = idxOutUb.Get<int32_t>();
        }

        tmpChannelLocal = tmpChannelUb.Get<DTYPE_INPUT>();
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)0.0, alignChannelNum);
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)1.0, channelNum);
    }

  private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t computeBatchSize) {
        // [fix-oob] SoA 列读改 DataCopyPad：原裸 DataCopy 按 alignN（8 对齐）计数，最后一个核
        // 会越过每列末尾/张量末尾最多 alignN-1 个元素（n%8!=0 时必然越界，平时靠分配器余量
        // 无害，rois 分配落在页边界时触发 MTE2 读越界 -> vector core exception 507035）。
        // DataCopyPad 只读 computeBatchSize*4B 并在 UB 侧补齐，与 forward 的 RoisCopyIn 同款。
        DataCopyParams copyInParams = {1, static_cast<uint16_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0};
        DataCopyPadParams copyInPadParams = {true, 0, 0, 0};
        DataCopyPad(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0], copyInParams, copyInPadParams);
        DataCopyPad(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1], copyInParams, copyInPadParams);
        DataCopyPad(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2], copyInParams, copyInPadParams);
        DataCopyPad(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3], copyInParams, copyInPadParams);
        DataCopyPad(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4], copyInParams, copyInPadParams);
        DataCopyPad(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5], copyInParams, copyInPadParams);

        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

        if (clockwise) {
            Muls(angleLocal, angleLocal, (DTYPE_INPUT)-1.0, computeBatchSize);
        }

        Cast(idxLocal, tmpLocal, AscendC::RoundMode::CAST_RINT, computeBatchSize);
        Muls(xLocal, xLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(yLocal, yLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(hLocal, hLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(wLocal, wLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);

        if (aligned) {
            Adds(xLocal, xLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
            Adds(yLocal, yLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
        } else {
            Maxs(hLocal, hLocal, (DTYPE_INPUT)1.0, computeBatchSize);
            Maxs(wLocal, wLocal, (DTYPE_INPUT)1.0, computeBatchSize);
        }

        Cos(cosLocal, angleLocal, computeBatchSize);
        Sin(sinLocal, angleLocal, computeBatchSize);

        Duplicate(tmpLocal, (DTYPE_INPUT)pooledHeight, computeBatchSize);
        Div(binSizeHLocal, hLocal, tmpLocal, computeBatchSize);
        Duplicate(tmpLocal, (DTYPE_INPUT)pooledWidth, computeBatchSize);
        Div(binSizeWLocal, wLocal, tmpLocal, computeBatchSize);

        if (samplingRatio > 0) {
            Duplicate(binGridHLocal, samplingRatio, computeBatchSize);
            Duplicate(binGridWLocal, samplingRatio, computeBatchSize);
        } else {
            Cast(binGridHLocal, binSizeHLocal, AscendC::RoundMode::CAST_CEIL, computeBatchSize);
            Cast(binGridWLocal, binSizeWLocal, AscendC::RoundMode::CAST_CEIL, computeBatchSize);
        }

        Cast(tmpLocal, binGridHLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
        Div(binGridSizeHLocal, binSizeHLocal, tmpLocal, computeBatchSize);

        Cast(tmpLocal, binGridWLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
        Div(binGridSizeWLocal, binSizeWLocal, tmpLocal, computeBatchSize);

        Muls(deltaStartWLocal, wLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
        Muls(deltaStartHLocal, hLocal, (DTYPE_INPUT)-0.5, computeBatchSize);

        Mul(countTmpLocal, binGridWLocal, binGridHLocal, computeBatchSize);
        Cast(countLocal, countTmpLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
        Maxs(countLocal, countLocal, (DTYPE_INPUT)1.0, computeBatchSize);
    }

    __aicore__ inline void Compute(uint32_t taskIdx, uint64_t offset) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        pIdx = idxLocal.GetValue(taskIdx);
        pX = xLocal.GetValue(taskIdx);
        pY = yLocal.GetValue(taskIdx);
        pCos = cosLocal.GetValue(taskIdx);
        pSin = sinLocal.GetValue(taskIdx);

        pBinSizeW = binSizeWLocal.GetValue(taskIdx);
        pBinSizeH = binSizeHLocal.GetValue(taskIdx);
        pBinGridW = binGridWLocal.GetValue(taskIdx);
        pBinGridH = binGridHLocal.GetValue(taskIdx);
        // [fix] 自适应采样 grid 域外防御（训练挂死复盘：发散 iter 的 roi 宽高 Inf/巨值/NaN，
        // CopyIn Cast(CEIL) fp32→int32 按饱和语义产巨值（Inf→INT_MAX），采样三重循环单 roi
        // 21 亿+迭代 → vector core timeout 507034；plog 实证 NpuRoiAlignRotatedGrad 多核
        // 挂于采样循环体 +0x541c~0x55e8）。合法上界 = ceil(feature 尺寸/pooled 尺寸)——
        // 合法 roi 的 grid ≤ ceil(roi_h/pooled_h) ≤ 此界，正常输入零误杀；域外（NaN 饱和
        // 垃圾/≤0/超界）一律钳 1：单点空采样（binSize 同源非法 → 采样点必出界，bilinear
        // 出界检查零散射），后续除法除零免疫，训练可继续（发散 iter 本由 AMP skip 掉）。
        const int32_t maxGridH = static_cast<int32_t>((height + pooledHeight - 1) / pooledHeight);
        const int32_t maxGridW = static_cast<int32_t>((width + pooledWidth - 1) / pooledWidth);
        if (pBinGridH <= 0 || pBinGridH > maxGridH) {
            pBinGridH = 1;
        }
        if (pBinGridW <= 0 || pBinGridW > maxGridW) {
            pBinGridW = 1;
        }

        pDeltaStartW = deltaStartWLocal.GetValue(taskIdx);
        pDeltaStartH = deltaStartHLocal.GetValue(taskIdx);

        pBinGridSizeH = binGridSizeHLocal.GetValue(taskIdx);
        pBinGridSizeW = binGridSizeWLocal.GetValue(taskIdx);

        pCount = countLocal.GetValue(taskIdx);

        if (fusedGradRead) {
            // roi 级整块读 grad_output（同 roi 的 ph*pw*C 地址连续），替代每 bin MTE2 + 3 组事件对
            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            DataCopy(gradRoiLocal,
                gradOutputsGm[static_cast<uint64_t>(offset) * pooledHeight * pooledWidth * channelNum],
                pooledHeight * pooledWidth * channelNum);
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            Muls(gradRoiLocal, gradRoiLocal, (DTYPE_INPUT)1.0 / (DTYPE_INPUT)pCount,
                pooledHeight * pooledWidth * channelNum);
            PipeBarrier<PIPE_V>();
            if (useBinBatch) {
                // [三阶段优化-向量化+RegBase] per-bin 一次事件对 + 一个 atomic 区间批量
                // 发射 4 采样点的全部 DataCopy（同步类标量指令 ~4x 削减，不依赖 VF）。
                // 可选增强：useCoordVf 时 per-roi 坐标/权重由 VF 预计算（RegBase），
                // 每点 ~30 条标量算术降为 8 次 UB 读；未启用时走标量逐点回退。
                if (useCoordVf) {
                __ubuf__ float *paramAddr = (__ubuf__ float *)coordParamLocal.GetPhyAddr();
                __ubuf__ int32_t *iParamAddr = (__ubuf__ int32_t *)coordIParamLocal.GetPhyAddr();
                __ubuf__ float *wAddr = (__ubuf__ float *)wOutLocal.GetPhyAddr();
                __ubuf__ int32_t *idxAddr = (__ubuf__ int32_t *)idxOutLocal.GetPhyAddr();
                coordParamLocal.SetValue(0, pSin);
                coordParamLocal.SetValue(1, pCos);
                coordParamLocal.SetValue(2, pX);
                coordParamLocal.SetValue(3, pY);
                coordParamLocal.SetValue(4, pDeltaStartH);
                coordParamLocal.SetValue(5, pDeltaStartW);
                coordParamLocal.SetValue(6, pBinSizeH);
                coordParamLocal.SetValue(7, pBinSizeW);
                coordParamLocal.SetValue(8, pBinGridSizeH);
                coordParamLocal.SetValue(9, pBinGridSizeW);
                coordParamLocal.SetValue(10, static_cast<float>(pooledWidth));
                coordParamLocal.SetValue(11, static_cast<float>(pooledHeight));
                coordParamLocal.SetValue(12, static_cast<float>(height));
                coordParamLocal.SetValue(13, static_cast<float>(width));
                coordParamLocal.SetValue(14, static_cast<float>(width - 1));
                coordParamLocal.SetValue(15, static_cast<float>(height - 1));
                coordParamLocal.SetValue(16, 0.0f);
                coordParamLocal.SetValue(17, -1.0f);
                coordParamLocal.SetValue(18, 0.25f);
                coordParamLocal.SetValue(19, 0.5f);
                coordIParamLocal.SetValue(0, width - 1);
                coordIParamLocal.SetValue(1, height - 1);
                coordIParamLocal.SetValue(2, -1);
                coordIParamLocal.SetValue(3, 0);
                SetFlag<HardEvent::S_V>(1);
                WaitFlag<HardEvent::S_V>(1);
                const uint32_t sTotal = static_cast<uint32_t>(pooledHeight) * pooledWidth * 4;
                const uint16_t vl = static_cast<uint16_t>(GetVecLen() / sizeof(float));
                const uint16_t coordLoop = static_cast<uint16_t>((sTotal + vl - 1) / vl);
#if ROI_VF_COORD_ENABLED
                roirotated::VfRoiCoords(paramAddr, iParamAddr, wAddr, idxAddr, sTotal, coordLoop, vl);
#endif
                SetFlag<HardEvent::V_S>(1);
                WaitFlag<HardEvent::V_S>(1);
                }
                const int32_t sStride = static_cast<int32_t>(pooledHeight) * pooledWidth * 4;
                for (index = 0; index < pooledHeight * pooledWidth; index++) {
                    pH = index / pooledWidth;
                    pW = index - pH * pooledWidth;
                    gradBinLocal = gradRoiLocal[index * channelNum];
                    const int32_t sBase = index * 4;
                    bcnt = 0;
                    for (uint32_t s = 0; s < 4; s++) {
                        if (useCoordVf) {
                            int32_t cxl = idxOutLocal.GetValue(sBase + s);
                            if (cxl < 0) {
                                continue;
                            }
                            bxl[bcnt] = cxl;
                            bxh[bcnt] = idxOutLocal.GetValue(sStride + sBase + s);
                            byl[bcnt] = idxOutLocal.GetValue(sStride * 2 + sBase + s);
                            byh[bcnt] = idxOutLocal.GetValue(sStride * 3 + sBase + s);
                            bw1[bcnt] = wOutLocal.GetValue(sBase + s);
                            bw2[bcnt] = wOutLocal.GetValue(sStride + sBase + s);
                            bw3[bcnt] = wOutLocal.GetValue(sStride * 2 + sBase + s);
                            bw4[bcnt] = wOutLocal.GetValue(sStride * 3 + sBase + s);
                        } else {
                            iy = (s >> 1) & 1;
                            ix = s & 1;
                            yy = pDeltaStartH + pH * pBinSizeH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                            xx = pDeltaStartW + pW * pBinSizeW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;
                            x = yy * pSin + xx * pCos + pX;
                            y = yy * pCos - xx * pSin + pY;
                            bilinearInterpolate();
                            if (xl < 0) {
                                continue;
                            }
                            bxl[bcnt] = xl;
                            bxh[bcnt] = xh;
                            byl[bcnt] = yl;
                            byh[bcnt] = yh;
                            bw1[bcnt] = w1;
                            bw2[bcnt] = w2;
                            bw3[bcnt] = w3;
                            bw4[bcnt] = w4;
                        }
                        bOff[bcnt] = (static_cast<uint64_t>(pIdx) * height + byl[bcnt]) * width * channelNum +
                            static_cast<uint64_t>(bxl[bcnt]) * channelNum;
                        bcnt++;
                    }
                    if (bcnt == 0) {
                        continue;
                    }
                    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
                    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
                    for (uint32_t b = 0; b < bcnt; b++) {
                        uint32_t slot = b * 4 * channelNum;
                        Muls(gradOutLocal[slot], gradBinLocal, bw1[b], channelNum);
                        Muls(gradOutLocal[slot + channelNum], gradBinLocal, bw2[b], channelNum);
                        Muls(gradOutLocal[slot + 2 * channelNum], gradBinLocal, bw3[b], channelNum);
                        Muls(gradOutLocal[slot + 3 * channelNum], gradBinLocal, bw4[b], channelNum);
                    }
                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    SetAtomicAdd<DTYPE_INPUT>();
                    for (uint32_t b = 0; b < bcnt; b++) {
                        uint32_t slot = b * 4 * channelNum;
                        int32_t dx = bxh[b] - bxl[b];
                        int32_t dy = byh[b] - byl[b];
                        if (dx > 0 && dy > 0) {
                            DataCopy(gradInputGm[bOff[b]], gradOutLocal[slot], copyParams);
                        } else {
                            DataCopy(gradInputGm[bOff[b]], gradOutLocal[slot], channelNum);
                            if (dx > 0) {
                                DataCopy(gradInputGm[bOff[b] + static_cast<uint64_t>(dx) * channelNum],
                                    gradOutLocal[slot + channelNum], channelNum);
                            }
                            if (dy > 0) {
                                DataCopy(gradInputGm[bOff[b] + static_cast<uint64_t>(dy) * width * channelNum],
                                    gradOutLocal[slot + 2 * channelNum], channelNum);
                            }
                            if (dx > 0 && dy > 0) {
                                DataCopy(gradInputGm[bOff[b] +
                                    static_cast<uint64_t>(dy * width + dx) * channelNum],
                                    gradOutLocal[slot + 3 * channelNum], channelNum);
                            }
                        }
                    }
                    SetAtomicNone();
                }
                return;
            }
            for (index = 0; index < pooledHeight * pooledWidth; index++) {
                pH = index / pooledWidth;
                pW = index - pH * pooledWidth;
                gradBinLocal = gradRoiLocal[index * channelNum];
                for (iy = 0; iy < pBinGridH; iy++) {
                    yy = pDeltaStartH + pH * pBinSizeH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                    for (ix = 0; ix < pBinGridW; ix++) {
                        xx = pDeltaStartW + pW * pBinSizeW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;
                        x = yy * pSin + xx * pCos + pX;
                        y = yy * pCos - xx * pSin + pY;
                        bilinearInterpolate();
                        if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
                            if (channelNum == alignChannelNum && xh > xl && yh > yl) {
                                CopyOutTogether();
                            } else {
                                CopyOut();
                            }
                        }
                    }
                }
            }
            return;
        }

        for (index = 0; index < pooledHeight * pooledWidth; index++) {
            pH = index / pooledWidth;
            pW = index - pH * pooledWidth;
            baseOffset = ((offset * pooledHeight + pH) * pooledWidth + pW) * channelNum;

            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            DataCopy(gradBinLocal, gradOutputsGm[baseOffset], alignChannelNum);

            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            if (alignChannelNum != channelNum) {
                Mul(gradBinLocal, gradBinLocal, tmpChannelLocal, alignChannelNum);
            }
            Muls(gradBinLocal, gradBinLocal, (DTYPE_INPUT)1.0 / (DTYPE_INPUT)pCount, alignChannelNum);

            for (iy = 0; iy < pBinGridH; iy++) {
                yy = pDeltaStartH + pH * pBinSizeH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                for (ix = 0; ix < pBinGridW; ix++) {
                    xx = pDeltaStartW + pW * pBinSizeW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;

                    x = yy * pSin + xx * pCos + pX;
                    y = yy * pCos - xx * pSin + pY;

                    bilinearInterpolate();

                    if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
                        if (channelNum == alignChannelNum && xh > xl && yh > yl) {
                            CopyOutTogether();
                        } else {
                            CopyOut();
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void bilinearInterpolate() {
        if (y < -1 || y > height || x < -1 || x > width) {
            xl = -1;
            return;
        }
        if (y <= 0) {
            y = 0;
        }
        if (x <= 0) {
            x = 0;
        }

        yl = static_cast<int32_t>(y);
        xl = static_cast<int32_t>(x);

        if (yl >= height - 1) {
            yl = yh = height - 1;
            y = DTYPE_INPUT(yl);
        } else {
            yh = yl + 1;
        }

        if (xl >= width - 1) {
            xl = xh = width - 1;
            x = DTYPE_INPUT(xl);
        } else {
            xh = xl + 1;
        }

        ly = y - yl;
        lx = x - xl;

        w4 = ly * lx;
        w1 = w4 + 1 - ly - lx;
        w2 = lx - w4;
        w3 = ly - w4;
    }

    __aicore__ inline void CopyOut() {
        w1Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xl) * channelNum;
        w2Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xh) * channelNum;
        w3Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xl) * channelNum;
        w4Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xh) * channelNum;

        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Muls(gradW1Local, gradBinLocal, w1, alignChannelNum);
        Muls(gradW2Local, gradBinLocal, w2, alignChannelNum);
        Muls(gradW3Local, gradBinLocal, w3, alignChannelNum);
        Muls(gradW4Local, gradBinLocal, w4, alignChannelNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        SetAtomicAdd<DTYPE_INPUT>();

        DataCopy(gradInputGm[w1Offset], gradW1Local, alignChannelNum);
        DataCopy(gradInputGm[w2Offset], gradW2Local, alignChannelNum);
        DataCopy(gradInputGm[w3Offset], gradW3Local, alignChannelNum);
        DataCopy(gradInputGm[w4Offset], gradW4Local, alignChannelNum);

        SetAtomicNone();
    }

    __aicore__ inline void CopyOutTogether() {
        w1Offset = ((pIdx * height + yl) * width + xl) * channelNum;

        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Muls(gradOutLocal, gradBinLocal, w1, channelNum);
        Muls(gradOutLocal[channelNum], gradBinLocal, w2, channelNum);
        Muls(gradOutLocal[channelNum * 2], gradBinLocal, w3, channelNum);
        Muls(gradOutLocal[channelNum * 3], gradBinLocal, w4, channelNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        SetAtomicAdd<DTYPE_INPUT>();

        DataCopy(gradInputGm[w1Offset], gradOutLocal, copyParams);

        SetAtomicNone();
    }

  private:
    TPipe pipe;
    GlobalTensor<DTYPE_INPUT> inputGM, roisGM, gradOutputsGm, gradInputGm;

    // A5(950) UB 分区约束（实测证据：MTE3 src 用 VECCALC/VECIN 均异常，须 VECOUT；
    // MTE2 dst 用 VECIN。V1 组合（下）是实测 -g -O0 下唯一全 PASS 的配置）：
    TBuf<TPosition::VECCALC> idxUb;
    TBuf<TPosition::VECCALC> xUb, yUb, hUb, wUb, angleUb;
    TBuf<TPosition::VECCALC> cosUb, sinUb;
    TBuf<TPosition::VECCALC> binSizeHUb, binSizeWUb;
    TBuf<TPosition::VECCALC> binGridWUb, binGridHUb;
    TBuf<TPosition::VECCALC> binGridSizeWUb, binGridSizeHUb;
    TBuf<TPosition::VECCALC> deltaStartWUb, deltaStartHUb;
    TBuf<TPosition::VECCALC> countTmpUb, countUb;
    TBuf<TPosition::VECCALC> tmpUb;

    TBuf<TPosition::VECIN> gradBinUb;

    TBuf<TPosition::VECOUT> gradW1Ub, gradW2Ub, gradW3Ub, gradW4Ub;
    TBuf<TPosition::VECCALC> tmpChannelUb;
    TBuf<TPosition::VECOUT> gradOutUb;
    TBuf<TPosition::VECIN> gradRoiUb;

    LocalTensor<int32_t> idxLocal;
    LocalTensor<DTYPE_INPUT> xLocal, yLocal, hLocal, wLocal, angleLocal;
    LocalTensor<DTYPE_INPUT> cosLocal, sinLocal;
    LocalTensor<DTYPE_INPUT> binSizeHLocal, binSizeWLocal;
    LocalTensor<int32_t> binGridWLocal, binGridHLocal;
    LocalTensor<DTYPE_INPUT> binGridSizeWLocal, binGridSizeHLocal;
    LocalTensor<DTYPE_INPUT> deltaStartWLocal, deltaStartHLocal;
    LocalTensor<int32_t> countTmpLocal;
    LocalTensor<DTYPE_INPUT> countLocal;
    LocalTensor<DTYPE_INPUT> tmpLocal;

    LocalTensor<DTYPE_INPUT> gradBinLocal;
    LocalTensor<DTYPE_INPUT> gradW1Local, gradW2Local, gradW3Local, gradW4Local;
    LocalTensor<DTYPE_INPUT> tmpChannelLocal;
    LocalTensor<DTYPE_INPUT> gradOutLocal;
    LocalTensor<DTYPE_INPUT> gradRoiLocal;

    uint32_t coreRoisNums;
    uint32_t coreRoisTail;
    uint32_t boxSize;
    uint32_t boxLength = 6;
    uint32_t batchSize;
    uint32_t channelNum;
    uint32_t width, height;
    int32_t pooledWidth;
    int32_t pooledHeight;
    bool aligned;
    bool clockwise;
    int32_t samplingRatio;
    float spatialScale;

    uint32_t dataSize;
    uint32_t alignChannelNum;
    bool fusedGradRead = false;
    bool useCoordVf = false;
    bool useBinBatch = false;

    // [三阶段优化-向量化] per-bin 批量发射的暂存槽（≤4 采样点，栈上，寄存器友好）
    float bw1[4], bw2[4], bw3[4], bw4[4];
    int32_t bxl[4], bxh[4], byl[4], byh[4];
    uint64_t bOff[4];
    uint32_t bcnt;

    TBuf<TPosition::VECCALC> coordParamUb, wOutUb;
    TBuf<TPosition::VECCALC> coordIParamUb, idxOutUb;
    LocalTensor<float> coordParamLocal, wOutLocal;
    LocalTensor<int32_t> coordIParamLocal, idxOutLocal;

    uint32_t startOffset;
    uint64_t baseOffset, w1Offset, w2Offset, w3Offset, w4Offset;
    uint32_t constComputeBatchSize = 256;

    int32_t pIdx;
    int32_t index;
    DTYPE_INPUT pX, pY;
    int32_t pH, pW;
    DTYPE_INPUT pCos, pSin;

    DTYPE_INPUT pBinSizeW, pBinSizeH;
    int32_t pBinGridW, pBinGridH;
    DTYPE_INPUT pDeltaStartW, pDeltaStartH;
    DTYPE_INPUT pBinGridSizeH, pBinGridSizeW;

    DTYPE_INPUT pCount;

    DTYPE_INPUT tmpH, tmpW;
    DTYPE_INPUT tmpPH, tmpPW;

    int32_t ix, iy;
    DTYPE_INPUT xx, yy;
    DTYPE_INPUT x, y;
    int32_t xl, xh;
    int32_t yl, yh;

    DTYPE_INPUT lx, hx;
    DTYPE_INPUT ly, hy;

    DTYPE_INPUT w1, w2, w3, w4;

    event_t eventIdVToMte2, eventIdVToMte3, eventIdMte2ToV, eventIdMte3ToV, eventIdMte3ToMte2;
    AscendC::DataCopyParams copyParams;
};
#else
constexpr uint32_t PARALLEL_MODE_ROI = 0;
constexpr uint32_t PARALLEL_MODE_POOLED_ROW = 1;
constexpr uint32_t PARALLEL_MODE_LARGE_ROI = 2;
constexpr uint32_t PARALLEL_MODE_POOLED_ROW_GROUP = 4;

class KernelNpuRoiAlignRotatedGrad {
  public:
    __aicore__ inline KernelNpuRoiAlignRotatedGrad() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR rois, GM_ADDR grad_output, GM_ADDR grad_input,
        const NpuRoiAlignRotatedGradTilingData *__restrict tiling_data) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        coreRoisNums = tiling_data->coreRoisNums;
        coreRoisTail = tiling_data->coreRoisTail;
        boxSize = tiling_data->boxSize;
        pooledWidth = tiling_data->pooledWidth;
        pooledHeight = tiling_data->pooledHeight;
        batchSize = tiling_data->batchSize;
        channelNum = tiling_data->channelNum;
        width = tiling_data->width;
        height = tiling_data->height;
        aligned = tiling_data->aligned;
        clockwise = tiling_data->clockwise;
        samplingRatio = tiling_data->samplingRatio;
        spatialScale = tiling_data->spatialScale;
        parallelMode = tiling_data->parallelMode;
        rowGroupSize = 2;

        dataSize = 32 / sizeof(DTYPE_INPUT);
        alignChannelNum = (channelNum + dataSize - 1) / dataSize;
        alignChannelNum = alignChannelNum * dataSize;

        uint32_t coreId = GetBlockIdx();
        if (coreId < coreRoisTail) {
            coreRoisNums += 1;
            startOffset = coreRoisNums * coreId;
        } else {
            startOffset = coreRoisNums * coreId + coreRoisTail;
        }

        eventIdMte2ToV = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        eventIdMte3ToV = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
        eventIdVToMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
        eventIdVToMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
        copyParams = {2, static_cast<uint16_t>(channelNum * 2 / dataSize), 0,
            static_cast<uint16_t>((width - 2) * channelNum / dataSize)};
        tailCopyParams = {1, static_cast<uint32_t>(channelNum * sizeof(DTYPE_INPUT)), 0, 0, 0};

        roisGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ DTYPE_INPUT *>(rois), static_cast<uint64_t>(boxLength) * boxSize);
        gradOutputsGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(grad_output),
            static_cast<uint64_t>(boxSize) * channelNum * pooledHeight * pooledWidth);
        gradInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(grad_input),
            static_cast<uint64_t>(batchSize) * channelNum * height * width);
        InitBuffer();
    }

    __aicore__ inline void Process() {
        GetLocalTensor();
        switch (parallelMode) {
        case PARALLEL_MODE_ROI:
            ProcessRoiParallel();
            break;
        case PARALLEL_MODE_POOLED_ROW:
            ProcessPooledRowParallel();
            break;
        case PARALLEL_MODE_LARGE_ROI:
            ProcessLargeRoiParallel();
            break;
        case PARALLEL_MODE_POOLED_ROW_GROUP:
            ProcessPooledRowGroupParallel();
            break;
        default:
            ProcessRoiParallel();
            break;
        }
    }

    __aicore__ inline void ProcessRoiParallel() {
        SetAtomicAdd<DTYPE_INPUT>();
        uint32_t computeBatchNum = (coreRoisNums + constComputeBatchSize - 1) / constComputeBatchSize;
        for (uint32_t taskBatchIdx = 0; taskBatchIdx < computeBatchNum; taskBatchIdx++) {
            uint32_t batchOffset = taskBatchIdx * constComputeBatchSize;
            uint32_t offset = startOffset + batchOffset;
            uint32_t computeBatchSize = coreRoisNums - batchOffset;
            computeBatchSize = computeBatchSize < constComputeBatchSize ? computeBatchSize : constComputeBatchSize;
            uint32_t alignComputeBatchNum = (computeBatchSize + dataSize - 1) / dataSize;
            alignComputeBatchNum = alignComputeBatchNum * dataSize;
            CopyIn(offset, computeBatchSize);
            for (uint32_t taskIdx = 0; taskIdx < computeBatchSize; taskIdx++) {
                Compute(taskIdx, offset + taskIdx);
            }
        }
        SetAtomicNone();
    }

    __aicore__ inline void ProcessLargeRoiParallel() {
        SetAtomicAdd<DTYPE_INPUT>();
        uint32_t computeBatchNum = (coreRoisNums + constComputeBatchSize - 1) / constComputeBatchSize;
        for (uint32_t taskBatchIdx = 0; taskBatchIdx < computeBatchNum; taskBatchIdx++) {
            uint32_t batchOffset = taskBatchIdx * constComputeBatchSize;
            uint32_t offset = startOffset + batchOffset;
            uint32_t computeBatchSize = coreRoisNums - batchOffset;
            computeBatchSize = computeBatchSize < constComputeBatchSize ? computeBatchSize : constComputeBatchSize;
            uint32_t alignComputeBatchNum = (computeBatchSize + dataSize - 1) / dataSize;
            alignComputeBatchNum = alignComputeBatchNum * dataSize;
            CopyIn(offset, computeBatchSize);
            if (samplingRatio == 2 && pooledHeight == 1 && pooledWidth == 1) {
                for (uint32_t taskIdx = 0; taskIdx < computeBatchSize; taskIdx++) {
                    ComputeLargeRP1Ratio2(taskIdx, offset + taskIdx);
                }
            } else if (samplingRatio == 2) {
                for (uint32_t taskIdx = 0; taskIdx < computeBatchSize; taskIdx++) {
                    ComputeLargeRRatio2(taskIdx, offset + taskIdx);
                }
            } else {
                for (uint32_t taskIdx = 0; taskIdx < computeBatchSize; taskIdx++) {
                    Compute(taskIdx, offset + taskIdx);
                }
            }
        }
        SetAtomicNone();
    }

    __aicore__ inline void ProcessPooledRowParallel() {
        SetAtomicAdd<DTYPE_INPUT>();
        ProcessRowSplitGrouped();
        SetAtomicNone();
    }

    __aicore__ inline void ProcessPooledRowGroupParallel() {
        SetAtomicAdd<DTYPE_INPUT>();
        for (uint32_t taskIdx = 0; taskIdx < coreRoisNums; taskIdx++) {
            ComputeRowGroupSplit(startOffset + taskIdx);
        }
        SetAtomicNone();
    }

    __aicore__ inline void InitBuffer() {
        pipe.InitBuffer(idxUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(xUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(yUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(hUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(wUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(angleUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(cosUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(sinUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(binSizeHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(binSizeWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(binGridWUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(binGridHUb, constComputeBatchSize * sizeof(int32_t));

        pipe.InitBuffer(binGridSizeWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(binGridSizeHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(deltaStartWUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(deltaStartHUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(countTmpUb, constComputeBatchSize * sizeof(int32_t));
        pipe.InitBuffer(countUb, constComputeBatchSize * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(tmpUb, constComputeBatchSize * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(gradBinUb, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW1Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW2Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW3Ub, alignChannelNum * sizeof(DTYPE_INPUT));
        pipe.InitBuffer(gradW4Ub, alignChannelNum * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(gradOutUb, 4 * alignChannelNum * sizeof(DTYPE_INPUT));

        pipe.InitBuffer(tmpChannelUb, alignChannelNum * sizeof(DTYPE_INPUT));
    }

    __aicore__ inline void GetLocalTensor() {
        idxLocal = idxUb.Get<int32_t>();
        xLocal = xUb.Get<DTYPE_INPUT>();
        yLocal = yUb.Get<DTYPE_INPUT>();
        hLocal = hUb.Get<DTYPE_INPUT>();
        wLocal = wUb.Get<DTYPE_INPUT>();
        angleLocal = angleUb.Get<DTYPE_INPUT>();

        cosLocal = cosUb.Get<DTYPE_INPUT>();
        sinLocal = sinUb.Get<DTYPE_INPUT>();

        binSizeHLocal = binSizeHUb.Get<DTYPE_INPUT>();
        binSizeWLocal = binSizeWUb.Get<DTYPE_INPUT>();

        binGridWLocal = binGridWUb.Get<int32_t>();
        binGridHLocal = binGridHUb.Get<int32_t>();

        binGridSizeWLocal = binGridSizeWUb.Get<DTYPE_INPUT>();
        binGridSizeHLocal = binGridSizeHUb.Get<DTYPE_INPUT>();

        deltaStartWLocal = deltaStartWUb.Get<DTYPE_INPUT>();
        deltaStartHLocal = deltaStartHUb.Get<DTYPE_INPUT>();

        countTmpLocal = countTmpUb.Get<int32_t>();
        countLocal = countUb.Get<DTYPE_INPUT>();
        tmpLocal = tmpUb.Get<DTYPE_INPUT>();

        gradBinLocal = gradBinUb.Get<DTYPE_INPUT>();
        gradW1Local = gradW1Ub.Get<DTYPE_INPUT>();
        gradW2Local = gradW2Ub.Get<DTYPE_INPUT>();
        gradW3Local = gradW3Ub.Get<DTYPE_INPUT>();
        gradW4Local = gradW4Ub.Get<DTYPE_INPUT>();

        gradOutLocal = gradOutUb.Get<DTYPE_INPUT>();

        tmpChannelLocal = tmpChannelUb.Get<DTYPE_INPUT>();
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)0.0, alignChannelNum);
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)1.0, channelNum);
    }

  private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t computeBatchSize) {
        // [fix-oob] 同 A5 类：SoA 列读改 DataCopyPad，消除 alignN 对齐计数造成的列尾越界读
        DataCopyParams copyInParams = {1, static_cast<uint16_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0};
        DataCopyPadParams copyInPadParams = {true, 0, 0, 0};
        DataCopyPad(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0], copyInParams, copyInPadParams);
        DataCopyPad(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1], copyInParams, copyInPadParams);
        DataCopyPad(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2], copyInParams, copyInPadParams);
        DataCopyPad(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3], copyInParams, copyInPadParams);
        DataCopyPad(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4], copyInParams, copyInPadParams);
        DataCopyPad(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5], copyInParams, copyInPadParams);

        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

        if (clockwise) {
            Muls(angleLocal, angleLocal, (DTYPE_INPUT)-1.0, computeBatchSize);
        }

        Cast(idxLocal, tmpLocal, AscendC::RoundMode::CAST_RINT, computeBatchSize);
        Muls(xLocal, xLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(yLocal, yLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(hLocal, hLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);
        Muls(wLocal, wLocal, (DTYPE_INPUT)spatialScale, computeBatchSize);

        if (aligned) {
            Adds(xLocal, xLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
            Adds(yLocal, yLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
        } else {
            Maxs(hLocal, hLocal, (DTYPE_INPUT)1.0, computeBatchSize);
            Maxs(wLocal, wLocal, (DTYPE_INPUT)1.0, computeBatchSize);
        }

        Cos(cosLocal, angleLocal, computeBatchSize);
        Sin(sinLocal, angleLocal, computeBatchSize);

        Duplicate(tmpLocal, (DTYPE_INPUT)pooledHeight, computeBatchSize);
        Div(binSizeHLocal, hLocal, tmpLocal, computeBatchSize);
        Duplicate(tmpLocal, (DTYPE_INPUT)pooledWidth, computeBatchSize);
        Div(binSizeWLocal, wLocal, tmpLocal, computeBatchSize);

        if (samplingRatio > 0) {
            Duplicate(binGridHLocal, samplingRatio, computeBatchSize);
            Duplicate(binGridWLocal, samplingRatio, computeBatchSize);
            Muls(binGridSizeHLocal, binSizeHLocal, (DTYPE_INPUT)1.0 / (DTYPE_INPUT)samplingRatio, computeBatchSize);
            Muls(binGridSizeWLocal, binSizeWLocal, (DTYPE_INPUT)1.0 / (DTYPE_INPUT)samplingRatio, computeBatchSize);
            Duplicate(countLocal, (DTYPE_INPUT)(samplingRatio * samplingRatio), computeBatchSize);
        } else {
            Cast(binGridHLocal, binSizeHLocal, AscendC::RoundMode::CAST_CEIL, computeBatchSize);
            Cast(binGridWLocal, binSizeWLocal, AscendC::RoundMode::CAST_CEIL, computeBatchSize);

            Cast(tmpLocal, binGridHLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
            Div(binGridSizeHLocal, binSizeHLocal, tmpLocal, computeBatchSize);

            Cast(tmpLocal, binGridWLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
            Div(binGridSizeWLocal, binSizeWLocal, tmpLocal, computeBatchSize);

            Mul(countTmpLocal, binGridWLocal, binGridHLocal, computeBatchSize);
            Cast(countLocal, countTmpLocal, AscendC::RoundMode::CAST_NONE, computeBatchSize);
            Maxs(countLocal, countLocal, (DTYPE_INPUT)1.0, computeBatchSize);
        }

        Muls(deltaStartWLocal, wLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
        Muls(deltaStartHLocal, hLocal, (DTYPE_INPUT)-0.5, computeBatchSize);
    }

    __aicore__ inline void ProcessRowSplitGrouped() {
        uint32_t taskIdx = 0;
        uint32_t globalTaskIdx = startOffset;
        while (taskIdx < coreRoisNums) {
            uint32_t roiIdx = globalTaskIdx / static_cast<uint32_t>(pooledHeight);
            int32_t rowIdx = static_cast<int32_t>(globalTaskIdx - roiIdx * static_cast<uint32_t>(pooledHeight));
            LoadRoiScalar(roiIdx);
            while (taskIdx < coreRoisNums && rowIdx < pooledHeight) {
                ComputeLoadedRow(roiIdx, rowIdx);
                rowIdx++;
                taskIdx++;
                globalTaskIdx++;
            }
        }
    }

    __aicore__ inline void LoadRoiScalar(uint32_t roiIdx) {
        pIdx = static_cast<int32_t>(roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 0));
        pX = roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 1) * (DTYPE_INPUT)spatialScale;
        pY = roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 2) * (DTYPE_INPUT)spatialScale;
        pBinSizeW = roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 3) * (DTYPE_INPUT)spatialScale;
        pBinSizeH = roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 4) * (DTYPE_INPUT)spatialScale;
        angleLocal.SetValue(0, roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 5));
        if (clockwise) {
            Muls(angleLocal, angleLocal, (DTYPE_INPUT)-1.0, 1);
        }
        if (aligned) {
            pX = pX + (DTYPE_INPUT)-0.5;
            pY = pY + (DTYPE_INPUT)-0.5;
        } else {
            pBinSizeH = pBinSizeH > (DTYPE_INPUT)1.0 ? pBinSizeH : (DTYPE_INPUT)1.0;
            pBinSizeW = pBinSizeW > (DTYPE_INPUT)1.0 ? pBinSizeW : (DTYPE_INPUT)1.0;
        }
        Cos(cosLocal, angleLocal, 1);
        Sin(sinLocal, angleLocal, 1);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        pCos = cosLocal.GetValue(0);
        pSin = sinLocal.GetValue(0);

        pBinSizeH = pBinSizeH / (DTYPE_INPUT)pooledHeight;
        pBinSizeW = pBinSizeW / (DTYPE_INPUT)pooledWidth;
        if (samplingRatio > 0) {
            pBinGridH = samplingRatio;
            pBinGridW = samplingRatio;
            pBinGridSizeH = pBinSizeH * ((DTYPE_INPUT)1.0 / (DTYPE_INPUT)samplingRatio);
            pBinGridSizeW = pBinSizeW * ((DTYPE_INPUT)1.0 / (DTYPE_INPUT)samplingRatio);
            pCount = (DTYPE_INPUT)(samplingRatio * samplingRatio);
        } else {
            pBinGridH = static_cast<int32_t>(pBinSizeH);
            if ((DTYPE_INPUT)pBinGridH < pBinSizeH) {
                pBinGridH += 1;
            }
            pBinGridW = static_cast<int32_t>(pBinSizeW);
            if ((DTYPE_INPUT)pBinGridW < pBinSizeW) {
                pBinGridW += 1;
            }
            pBinGridH = pBinGridH > 0 ? pBinGridH : 1;
            pBinGridW = pBinGridW > 0 ? pBinGridW : 1;
            // [fix] 同款域外防御（挂死复盘见 Compute 注释）：pBinSizeH Inf → (int32_t) 饱和
            // INT_MAX，仅 >0 下限钳不住上限 → 单 roi 21 亿采样迭代挂核。域外钳 1：
            // 单点空采样零散射（pBinGridSizeH/W 除法除零免疫）。
            const int32_t maxGridH2 = static_cast<int32_t>((height + pooledHeight - 1) / pooledHeight);
            const int32_t maxGridW2 = static_cast<int32_t>((width + pooledWidth - 1) / pooledWidth);
            if (pBinGridH > maxGridH2) {
                pBinGridH = 1;
            }
            if (pBinGridW > maxGridW2) {
                pBinGridW = 1;
            }
            pBinGridSizeH = pBinSizeH / (DTYPE_INPUT)pBinGridH;
            pBinGridSizeW = pBinSizeW / (DTYPE_INPUT)pBinGridW;
            pCount = (DTYPE_INPUT)(pBinGridH * pBinGridW);
        }
        pInvCount = (DTYPE_INPUT)1.0 / pCount;
        pDeltaStartW = pBinSizeW * (DTYPE_INPUT)pooledWidth * (DTYPE_INPUT)-0.5;
        pDeltaStartH = pBinSizeH * (DTYPE_INPUT)pooledHeight * (DTYPE_INPUT)-0.5;
    }

    __aicore__ inline void ComputeLoadedRow(uint32_t roiIdx, int32_t rowIdx) {
        pH = rowIdx;
        tmpH = pDeltaStartH + pH * pBinSizeH;
        bool enableBinCull = samplingRatio == 2 && channelNum == alignChannelNum;
        DTYPE_INPUT extentX = 0;
        DTYPE_INPUT extentY = 0;
        DTYPE_INPUT centerX = 0;
        DTYPE_INPUT centerY = 0;
        DTYPE_INPUT stepWX = 0;
        DTYPE_INPUT stepWY = 0;
        if (enableBinCull) {
            DTYPE_INPUT halfGridH = pBinGridSizeH * (DTYPE_INPUT)0.5;
            DTYPE_INPUT halfGridW = pBinGridSizeW * (DTYPE_INPUT)0.5;
            DTYPE_INPUT sinHalfH = pSin * halfGridH;
            DTYPE_INPUT cosHalfH = pCos * halfGridH;
            DTYPE_INPUT sinHalfW = pSin * halfGridW;
            DTYPE_INPUT cosHalfW = pCos * halfGridW;
            extentX =
                (sinHalfH >= 0 ? sinHalfH : -sinHalfH) + (cosHalfW >= 0 ? cosHalfW : -cosHalfW) + (DTYPE_INPUT)0.001;
            extentY =
                (cosHalfH >= 0 ? cosHalfH : -cosHalfH) + (sinHalfW >= 0 ? sinHalfW : -sinHalfW) + (DTYPE_INPUT)0.001;
            DTYPE_INPUT centerLocalH = tmpH + pBinSizeH * (DTYPE_INPUT)0.5;
            DTYPE_INPUT centerLocalW = pDeltaStartW + pBinSizeW * (DTYPE_INPUT)0.5;
            centerX = centerLocalH * pSin + centerLocalW * pCos + pX;
            centerY = centerLocalH * pCos - centerLocalW * pSin + pY;
            stepWX = pBinSizeW * pCos;
            stepWY = -pBinSizeW * pSin;
        }
        for (pW = 0; pW < pooledWidth; pW++) {
            baseOffset = ((static_cast<uint64_t>(roiIdx) * pooledHeight + pH) * pooledWidth + pW) * channelNum;
            tmpW = pDeltaStartW + pW * pBinSizeW;
            if (enableBinCull &&
                (centerX + extentX < (DTYPE_INPUT)-1.0 || centerX - extentX > width ||
                    centerY + extentY < (DTYPE_INPUT)-1.0 || centerY - extentY > height)) {
                centerX += stepWX;
                centerY += stepWY;
                continue;
            }

            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            DataCopy(gradBinLocal, gradOutputsGm[baseOffset], alignChannelNum);

            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            if (alignChannelNum != channelNum) {
                Mul(gradBinLocal, gradBinLocal, tmpChannelLocal, alignChannelNum);
            }
            for (iy = 0; iy < pBinGridH; iy++) {
                yy = tmpH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                for (ix = 0; ix < pBinGridW; ix++) {
                    xx = tmpW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;

                    x = yy * pSin + xx * pCos + pX;
                    y = yy * pCos - xx * pSin + pY;

                    bilinearInterpolate();

                    if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
                        if (channelNum == alignChannelNum && xh > xl && yh > yl && lx != 0 && ly != 0) {
                            CopyOutTogether();
                        } else {
                            CopyOut();
                        }
                    }
                }
            }
            if (enableBinCull) {
                centerX += stepWX;
                centerY += stepWY;
            }
        }
    }

    __aicore__ inline void ComputeRowGroupSplit(uint32_t globalTaskIdx) {
        uint32_t rowGroupNum = static_cast<uint32_t>((pooledHeight + rowGroupSize - 1) / rowGroupSize);
        uint32_t roiIdx = globalTaskIdx / rowGroupNum;
        int32_t startPH = static_cast<int32_t>((globalTaskIdx - roiIdx * rowGroupNum) * rowGroupSize);
        int32_t endPH = startPH + rowGroupSize;
        endPH = endPH > pooledHeight ? pooledHeight : endPH;
        LoadRoiScalar(roiIdx);
        for (int32_t rowIdx = startPH; rowIdx < endPH; rowIdx++) {
            ComputeLoadedRow(roiIdx, rowIdx);
        }
    }

    __aicore__ inline void Compute(uint32_t taskIdx, uint64_t offset) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        pIdx = idxLocal.GetValue(taskIdx);
        pX = xLocal.GetValue(taskIdx);
        pY = yLocal.GetValue(taskIdx);
        pCos = cosLocal.GetValue(taskIdx);
        pSin = sinLocal.GetValue(taskIdx);

        pBinSizeW = binSizeWLocal.GetValue(taskIdx);
        pBinSizeH = binSizeHLocal.GetValue(taskIdx);
        pBinGridW = binGridWLocal.GetValue(taskIdx);
        pBinGridH = binGridHLocal.GetValue(taskIdx);
        // [fix] 自适应采样 grid 域外防御（训练挂死复盘：发散 iter 的 roi 宽高 Inf/巨值/NaN，
        // CopyIn Cast(CEIL) fp32→int32 按饱和语义产巨值（Inf→INT_MAX），采样三重循环单 roi
        // 21 亿+迭代 → vector core timeout 507034；plog 实证 NpuRoiAlignRotatedGrad 多核
        // 挂于采样循环体 +0x541c~0x55e8）。合法上界 = ceil(feature 尺寸/pooled 尺寸)——
        // 合法 roi 的 grid ≤ ceil(roi_h/pooled_h) ≤ 此界，正常输入零误杀；域外（NaN 饱和
        // 垃圾/≤0/超界）一律钳 1：单点空采样（binSize 同源非法 → 采样点必出界，bilinear
        // 出界检查零散射），后续除法除零免疫，训练可继续（发散 iter 本由 AMP skip 掉）。
        const int32_t maxGridH = static_cast<int32_t>((height + pooledHeight - 1) / pooledHeight);
        const int32_t maxGridW = static_cast<int32_t>((width + pooledWidth - 1) / pooledWidth);
        if (pBinGridH <= 0 || pBinGridH > maxGridH) {
            pBinGridH = 1;
        }
        if (pBinGridW <= 0 || pBinGridW > maxGridW) {
            pBinGridW = 1;
        }

        pDeltaStartW = deltaStartWLocal.GetValue(taskIdx);
        pDeltaStartH = deltaStartHLocal.GetValue(taskIdx);

        pBinGridSizeH = binGridSizeHLocal.GetValue(taskIdx);
        pBinGridSizeW = binGridSizeWLocal.GetValue(taskIdx);

        pCount = countLocal.GetValue(taskIdx);
        pInvCount = (DTYPE_INPUT)1.0 / pCount;

        for (pH = 0; pH < pooledHeight; pH++) {
            tmpH = pDeltaStartH + pH * pBinSizeH;
            for (pW = 0; pW < pooledWidth; pW++) {
                baseOffset = ((offset * pooledHeight + pH) * pooledWidth + pW) * channelNum;
                tmpW = pDeltaStartW + pW * pBinSizeW;

                SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                DataCopy(gradBinLocal, gradOutputsGm[baseOffset], alignChannelNum);

                SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                if (alignChannelNum != channelNum) {
                    Mul(gradBinLocal, gradBinLocal, tmpChannelLocal, alignChannelNum);
                }
                for (iy = 0; iy < pBinGridH; iy++) {
                    yy = tmpH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                    for (ix = 0; ix < pBinGridW; ix++) {
                        xx = tmpW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;

                        x = yy * pSin + xx * pCos + pX;
                        y = yy * pCos - xx * pSin + pY;

                        bilinearInterpolate();

                        if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
                            if (channelNum == alignChannelNum && xh > xl && yh > yl && lx != 0 && ly != 0) {
                                CopyOutTogether();
                            } else {
                                CopyOut();
                            }
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void ComputeSampleAndWrite() {
        x = yy * pSin + xx * pCos + pX;
        y = yy * pCos - xx * pSin + pY;
        bilinearInterpolate();
        if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
            if (channelNum == alignChannelNum && xh > xl && yh > yl && lx != 0 && ly != 0) {
                CopyOutTogether();
            } else {
                CopyOut();
            }
        }
    }

    __aicore__ inline void ComputeLargeRP1Ratio2(uint32_t taskIdx, uint64_t offset) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        pIdx = idxLocal.GetValue(taskIdx);
        pX = xLocal.GetValue(taskIdx);
        pY = yLocal.GetValue(taskIdx);
        pCos = cosLocal.GetValue(taskIdx);
        pSin = sinLocal.GetValue(taskIdx);
        pDeltaStartW = deltaStartWLocal.GetValue(taskIdx);
        pDeltaStartH = deltaStartHLocal.GetValue(taskIdx);
        pBinGridSizeH = binGridSizeHLocal.GetValue(taskIdx);
        pBinGridSizeW = binGridSizeWLocal.GetValue(taskIdx);
        pInvCount = (DTYPE_INPUT)0.25;
        baseOffset = offset * channelNum;

        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        DataCopy(gradBinLocal, gradOutputsGm[baseOffset], alignChannelNum);
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        if (alignChannelNum != channelNum) {
            Mul(gradBinLocal, gradBinLocal, tmpChannelLocal, alignChannelNum);
        }

        yy = pDeltaStartH + (DTYPE_INPUT)0.5 * pBinGridSizeH;
        xx = pDeltaStartW + (DTYPE_INPUT)0.5 * pBinGridSizeW;
        ComputeSampleAndWrite();
        xx = pDeltaStartW + (DTYPE_INPUT)1.5 * pBinGridSizeW;
        ComputeSampleAndWrite();
        yy = pDeltaStartH + (DTYPE_INPUT)1.5 * pBinGridSizeH;
        xx = pDeltaStartW + (DTYPE_INPUT)0.5 * pBinGridSizeW;
        ComputeSampleAndWrite();
        xx = pDeltaStartW + (DTYPE_INPUT)1.5 * pBinGridSizeW;
        ComputeSampleAndWrite();
    }

    __aicore__ inline void ComputeLargeRRatio2(uint32_t taskIdx, uint64_t offset) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        pIdx = idxLocal.GetValue(taskIdx);
        pX = xLocal.GetValue(taskIdx);
        pY = yLocal.GetValue(taskIdx);
        pCos = cosLocal.GetValue(taskIdx);
        pSin = sinLocal.GetValue(taskIdx);
        pBinSizeW = binSizeWLocal.GetValue(taskIdx);
        pBinSizeH = binSizeHLocal.GetValue(taskIdx);
        pDeltaStartW = deltaStartWLocal.GetValue(taskIdx);
        pDeltaStartH = deltaStartHLocal.GetValue(taskIdx);
        pBinGridSizeH = binGridSizeHLocal.GetValue(taskIdx);
        pBinGridSizeW = binGridSizeWLocal.GetValue(taskIdx);
        pInvCount = (DTYPE_INPUT)0.25;

        DTYPE_INPUT halfGridH = pBinGridSizeH * (DTYPE_INPUT)0.5;
        DTYPE_INPUT halfGridW = pBinGridSizeW * (DTYPE_INPUT)0.5;
        DTYPE_INPUT sinHalfH = pSin * halfGridH;
        DTYPE_INPUT cosHalfH = pCos * halfGridH;
        DTYPE_INPUT sinHalfW = pSin * halfGridW;
        DTYPE_INPUT cosHalfW = pCos * halfGridW;
        DTYPE_INPUT extentX =
            (sinHalfH >= 0 ? sinHalfH : -sinHalfH) + (cosHalfW >= 0 ? cosHalfW : -cosHalfW) + (DTYPE_INPUT)0.001;
        DTYPE_INPUT extentY =
            (cosHalfH >= 0 ? cosHalfH : -cosHalfH) + (sinHalfW >= 0 ? sinHalfW : -sinHalfW) + (DTYPE_INPUT)0.001;
        DTYPE_INPUT centerLocalH = pDeltaStartH + pBinSizeH * (DTYPE_INPUT)0.5;
        DTYPE_INPUT centerLocalW = pDeltaStartW + pBinSizeW * (DTYPE_INPUT)0.5;
        DTYPE_INPUT rowCenterX = centerLocalH * pSin + centerLocalW * pCos + pX;
        DTYPE_INPUT rowCenterY = centerLocalH * pCos - centerLocalW * pSin + pY;
        DTYPE_INPUT stepWX = pBinSizeW * pCos;
        DTYPE_INPUT stepWY = -pBinSizeW * pSin;
        DTYPE_INPUT stepHX = pBinSizeH * pSin;
        DTYPE_INPUT stepHY = pBinSizeH * pCos;
        uint64_t rowBaseOffset = offset * static_cast<uint64_t>(pooledHeight) * pooledWidth * channelNum;
        uint64_t pooledRowStride = static_cast<uint64_t>(pooledWidth) * channelNum;

        for (pH = 0; pH < pooledHeight; pH++) {
            tmpH = pDeltaStartH + pH * pBinSizeH;
            DTYPE_INPUT centerX = rowCenterX;
            DTYPE_INPUT centerY = rowCenterY;
            baseOffset = rowBaseOffset;
            for (pW = 0; pW < pooledWidth; pW++) {
                if (centerX + extentX >= (DTYPE_INPUT)-1.0 && centerX - extentX <= width &&
                    centerY + extentY >= (DTYPE_INPUT)-1.0 && centerY - extentY <= height) {
                    tmpW = pDeltaStartW + pW * pBinSizeW;
                    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
                    DataCopy(gradBinLocal, gradOutputsGm[baseOffset], alignChannelNum);
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    if (alignChannelNum != channelNum) {
                        Mul(gradBinLocal, gradBinLocal, tmpChannelLocal, alignChannelNum);
                    }

                    for (iy = 0; iy < 2; iy++) {
                        yy = tmpH + (iy + DTYPE_INPUT(0.5)) * pBinGridSizeH;
                        for (ix = 0; ix < 2; ix++) {
                            xx = tmpW + (ix + DTYPE_INPUT(0.5)) * pBinGridSizeW;
                            x = yy * pSin + xx * pCos + pX;
                            y = yy * pCos - xx * pSin + pY;
                            bilinearInterpolate();
                            if (xl >= 0 && xh >= 0 && yl >= 0 && yh >= 0) {
                                if (channelNum == alignChannelNum && xh > xl && yh > yl && lx != 0 && ly != 0) {
                                    CopyOutTogether();
                                } else {
                                    CopyOut();
                                }
                            }
                        }
                    }
                }
                baseOffset += channelNum;
                centerX += stepWX;
                centerY += stepWY;
            }
            rowBaseOffset += pooledRowStride;
            rowCenterX += stepHX;
            rowCenterY += stepHY;
        }
    }

    __aicore__ inline void bilinearInterpolate() {
        if (y < -1 || y > height || x < -1 || x > width) {
            xl = -1;
            return;
        }
        if (y <= 0) {
            y = 0;
        }
        if (x <= 0) {
            x = 0;
        }

        yl = static_cast<int32_t>(y);
        xl = static_cast<int32_t>(x);

        if (yl >= height - 1) {
            yl = yh = height - 1;
            y = DTYPE_INPUT(yl);
        } else {
            yh = yl + 1;
        }

        if (xl >= width - 1) {
            xl = xh = width - 1;
            x = DTYPE_INPUT(xl);
        } else {
            xh = xl + 1;
        }

        ly = y - yl;
        lx = x - xl;

        w4 = ly * lx;
        w1 = w4 + 1 - ly - lx;
        w2 = lx - w4;
        w3 = ly - w4;
    }

    __aicore__ inline void CopyOut() {
        if (channelNum != alignChannelNum) {
            bool reachesTensorEnd = pIdx == static_cast<int32_t>(batchSize) - 1 &&
                xh == static_cast<int32_t>(width) - 1 && yh == static_cast<int32_t>(height) - 1;
            if (alignChannelNum - channelNum >= 3 || reachesTensorEnd) {
                CopyOutUnaligned();
                return;
            }
        }
        w1Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xl) * channelNum;
        if (lx == 0) {
            SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
            if (ly != 0) {
                w3Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xl) * channelNum;
                Muls(gradW3Local, gradBinLocal, w3 * pInvCount, alignChannelNum);
            }
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopy(gradInputGm[w1Offset], gradW1Local, alignChannelNum);
            if (ly != 0) {
                DataCopy(gradInputGm[w3Offset], gradW3Local, alignChannelNum);
            }
            return;
        }
        if (ly == 0) {
            w2Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xh) * channelNum;
            SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
            Muls(gradW2Local, gradBinLocal, w2 * pInvCount, alignChannelNum);
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopy(gradInputGm[w1Offset], gradW1Local, alignChannelNum);
            DataCopy(gradInputGm[w2Offset], gradW2Local, alignChannelNum);
            return;
        }
        w2Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xh) * channelNum;
        w3Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xl) * channelNum;
        w4Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xh) * channelNum;

        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
        Muls(gradW2Local, gradBinLocal, w2 * pInvCount, alignChannelNum);
        Muls(gradW3Local, gradBinLocal, w3 * pInvCount, alignChannelNum);
        Muls(gradW4Local, gradBinLocal, w4 * pInvCount, alignChannelNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopy(gradInputGm[w1Offset], gradW1Local, alignChannelNum);
        DataCopy(gradInputGm[w2Offset], gradW2Local, alignChannelNum);
        DataCopy(gradInputGm[w3Offset], gradW3Local, alignChannelNum);
        DataCopy(gradInputGm[w4Offset], gradW4Local, alignChannelNum);
    }

    __aicore__ inline void CopyOutUnaligned() {
        w1Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xl) * channelNum;
        if (lx == 0) {
            SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
            if (ly != 0) {
                w3Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xl) * channelNum;
                Muls(gradW3Local, gradBinLocal, w3 * pInvCount, alignChannelNum);
            }
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(gradInputGm[w1Offset], gradW1Local, tailCopyParams);
            if (ly != 0) {
                DataCopyPad(gradInputGm[w3Offset], gradW3Local, tailCopyParams);
            }
            return;
        }
        if (ly == 0) {
            w2Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xh) * channelNum;
            SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
            Muls(gradW2Local, gradBinLocal, w2 * pInvCount, alignChannelNum);
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(gradInputGm[w1Offset], gradW1Local, tailCopyParams);
            DataCopyPad(gradInputGm[w2Offset], gradW2Local, tailCopyParams);
            return;
        }
        w2Offset = ((static_cast<uint64_t>(pIdx) * height + yl) * width + xh) * channelNum;
        w3Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xl) * channelNum;
        w4Offset = ((static_cast<uint64_t>(pIdx) * height + yh) * width + xh) * channelNum;

        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Muls(gradW1Local, gradBinLocal, w1 * pInvCount, alignChannelNum);
        Muls(gradW2Local, gradBinLocal, w2 * pInvCount, alignChannelNum);
        Muls(gradW3Local, gradBinLocal, w3 * pInvCount, alignChannelNum);
        Muls(gradW4Local, gradBinLocal, w4 * pInvCount, alignChannelNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyPad(gradInputGm[w1Offset], gradW1Local, tailCopyParams);
        DataCopyPad(gradInputGm[w2Offset], gradW2Local, tailCopyParams);
        DataCopyPad(gradInputGm[w3Offset], gradW3Local, tailCopyParams);
        DataCopyPad(gradInputGm[w4Offset], gradW4Local, tailCopyParams);
    }

    __aicore__ inline void CopyOutTogether() {
        w1Offset = ((pIdx * height + yl) * width + xl) * channelNum;

        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Muls(gradOutLocal, gradBinLocal, w1 * pInvCount, channelNum);
        Muls(gradOutLocal[channelNum], gradBinLocal, w2 * pInvCount, channelNum);
        Muls(gradOutLocal[channelNum * 2], gradBinLocal, w3 * pInvCount, channelNum);
        Muls(gradOutLocal[channelNum * 3], gradBinLocal, w4 * pInvCount, channelNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopy(gradInputGm[w1Offset], gradOutLocal, copyParams);
    }

  private:
    TPipe pipe;
    GlobalTensor<DTYPE_INPUT> roisGM, gradOutputsGm, gradInputGm;

    TBuf<TPosition::VECCALC> idxUb, xUb, yUb, hUb, wUb, angleUb;
    TBuf<TPosition::VECCALC> cosUb, sinUb;
    TBuf<TPosition::VECCALC> binSizeHUb, binSizeWUb;
    TBuf<TPosition::VECCALC> binGridWUb, binGridHUb;
    TBuf<TPosition::VECCALC> binGridSizeWUb, binGridSizeHUb;
    TBuf<TPosition::VECCALC> deltaStartWUb, deltaStartHUb;
    TBuf<TPosition::VECCALC> countTmpUb, countUb;
    TBuf<TPosition::VECCALC> tmpUb;

    TBuf<TPosition::VECCALC> gradBinUb;
    TBuf<TPosition::VECCALC> gradW1Ub, gradW2Ub, gradW3Ub, gradW4Ub;
    TBuf<TPosition::VECCALC> tmpChannelUb;
    TBuf<TPosition::VECCALC> gradOutUb;

    LocalTensor<int32_t> idxLocal;
    LocalTensor<DTYPE_INPUT> xLocal, yLocal, hLocal, wLocal, angleLocal;
    LocalTensor<DTYPE_INPUT> cosLocal, sinLocal;
    LocalTensor<DTYPE_INPUT> binSizeHLocal, binSizeWLocal;
    LocalTensor<int32_t> binGridWLocal, binGridHLocal;
    LocalTensor<DTYPE_INPUT> binGridSizeWLocal, binGridSizeHLocal;
    LocalTensor<DTYPE_INPUT> deltaStartWLocal, deltaStartHLocal;
    LocalTensor<int32_t> countTmpLocal;
    LocalTensor<DTYPE_INPUT> countLocal;
    LocalTensor<DTYPE_INPUT> tmpLocal;

    LocalTensor<DTYPE_INPUT> gradBinLocal;
    LocalTensor<DTYPE_INPUT> gradW1Local, gradW2Local, gradW3Local, gradW4Local;
    LocalTensor<DTYPE_INPUT> tmpChannelLocal;
    LocalTensor<DTYPE_INPUT> gradOutLocal;

    uint32_t coreRoisNums;
    uint32_t coreRoisTail;
    uint32_t boxSize;
    uint32_t boxLength = 6;
    uint32_t batchSize;
    uint32_t channelNum;
    uint32_t width, height;
    int32_t pooledWidth;
    int32_t pooledHeight;
    bool aligned;
    bool clockwise;
    int32_t samplingRatio;
    float spatialScale;
    uint32_t parallelMode;

    uint32_t dataSize;
    uint32_t alignChannelNum;
    uint32_t rowGroupSize;

    uint32_t startOffset;
    uint64_t baseOffset, w1Offset, w2Offset, w3Offset, w4Offset;
    uint32_t constComputeBatchSize = 256;

    int32_t pIdx;
    DTYPE_INPUT pX, pY;
    int32_t pH, pW;
    DTYPE_INPUT pCos, pSin;

    DTYPE_INPUT pBinSizeW, pBinSizeH;
    int32_t pBinGridW, pBinGridH;
    DTYPE_INPUT pDeltaStartW, pDeltaStartH;
    DTYPE_INPUT pBinGridSizeH, pBinGridSizeW;

    DTYPE_INPUT pCount;
    DTYPE_INPUT pInvCount;

    DTYPE_INPUT tmpH, tmpW;

    int32_t ix, iy;
    DTYPE_INPUT xx, yy;
    DTYPE_INPUT x, y;
    int32_t xl, xh;
    int32_t yl, yh;

    DTYPE_INPUT lx;
    DTYPE_INPUT ly;

    DTYPE_INPUT w1, w2, w3, w4;

    event_t eventIdVToMte2, eventIdVToMte3, eventIdMte2ToV, eventIdMte3ToV;
    AscendC::DataCopyParams copyParams;
    AscendC::DataCopyExtParams tailCopyParams;
};
#endif

extern "C" __global__ __aicore__ void npu_roi_align_rotated_grad(
    GM_ADDR input, GM_ADDR rois, GM_ADDR grad_output, GM_ADDR grad_input, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SetSysWorkspace(workspace);
    GET_TILING_DATA(tilingData, tiling);
    const NpuRoiAlignRotatedGradTilingData *__restrict tilingDevice = &tilingData;
#if __CCE_AICORE__ == 310
#if ROI_GRAD_SIMT_ENABLED
    // [结构性修复-507035] A5 反向走 SIMT 线程级原子加，绕开 MTE3 atomic scatter 竞态；
    // ROI_GRAD_SIMT_ENABLED=0 时回退下方 MTE3 实现（对照/降级用）。
    // TPipe/参数块为 entry 局部（与内置 scatter_add/avg_pool entry 同款）：存活至
    // kernel 结束，保证 VF 异步执行期间 UB 参数块不被析构复用
    TPipe simtPipe;
    TBuf<TPosition::VECCALC> simtParamUb;
    simtPipe.InitBuffer(simtParamUb, SIMT_GRAD_PARAM_NUM * sizeof(int64_t));
    SimtRoiAlignRotatedGrad(rois, grad_output, grad_input, tilingDevice, simtParamUb);
    return;
#endif
#endif
    KernelNpuRoiAlignRotatedGrad op;
    op.Init(input, rois, grad_output, grad_input, tilingDevice);
    op.Process();
}
