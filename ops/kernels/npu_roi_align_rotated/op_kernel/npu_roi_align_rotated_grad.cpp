/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 */
/*
 * 本文件 A2/A3(ascend910b/ascend910_93) 与 A5(ascend950) 构建共用：
 * kernel 侧以 __CCE_AICORE__ == 310 区分 A5 代码（CANN 编译 ascend950 时自动定义），
 * host 侧对应宏为 __DRIVING_HOST_AICORE__ == 310（op_host/npu_roi_align_rotated_grad.cpp）。
 * 两套实现的任务切分协议不同，与 host tiling 分支一一配对：
 * A5：按 boxSize 均分任务（host 侧 blockDim 按 boxSize 缩减）+ fusedGradRead 整块读；
 *     grad_input 清零统一由 wrapper at::zeros 兜底（kernel 内 ClearBBox+SyncAll 双清零方案
 *     已删除：与 wrapper 重复清零，且 SyncAll 为 kernel 内唯一多核强同步死锁面）；
 * A2/A3：4 种 parallelMode 任务切分（ROI/POOLED_ROW/LARGE_ROI/POOLED_ROW_GROUP）。
 */
#include "kernel_operator.h"

using namespace AscendC;

#if __CCE_AICORE__ == 310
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
            static_cast<uint64_t>(boxLength) * channelNum * pooledHeight * pooledWidth);
        gradInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_INPUT *>(grad_input),
            static_cast<uint64_t>(batchSize) * channelNum * height * width);
        InitBuffer();
    }

    __aicore__ inline void Process() {
        GetLocalTensor();
        uint32_t computeBatchSize = constComputeBatchSize;
        uint32_t computeBatchNum = (coreRoisNums + constComputeBatchSize - 1) / constComputeBatchSize;
        // [fix] 删除 pass1 ClearBBox 清零 + SyncAll：grad_input 清零由 wrapper at::zeros 统一兜底
        // （A2/A3 kernel 本就无清零阶段，两平台清零来源单一化）；同时消除 kernel 内唯一多核
        // 强同步点（SyncAll 死锁面）与双重清零。
        // pass2: scatter 累积（SetAtomicAdd 要求 grad_input 预清零，由 wrapper 保证）
        for (uint32_t taskBatchIdx = 0; taskBatchIdx < computeBatchNum; taskBatchIdx++) {
            uint32_t offset = startOffset + taskBatchIdx * constComputeBatchSize;
            if (taskBatchIdx == computeBatchNum - 1) {
                computeBatchSize = coreRoisNums - taskBatchIdx * computeBatchSize;
            }
            uint32_t alignComputeBatchNum = (computeBatchSize + dataSize - 1) / dataSize;
            alignComputeBatchNum = alignComputeBatchNum * dataSize;
            CopyIn(offset, alignComputeBatchNum);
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

        pipe.InitBuffer(gradOutUb, 4 * alignChannelNum * sizeof(DTYPE_INPUT));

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

        tmpChannelLocal = tmpChannelUb.Get<DTYPE_INPUT>();
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)0.0, alignChannelNum);
        Duplicate(tmpChannelLocal, (DTYPE_INPUT)1.0, channelNum);
    }

  private:
    // [fix] rois batch_idx 域外防御：散射写偏移由 batchIdx 计算地址，域外（<0 或 >= batchSize，
    // 含 NaN/大值 cast 出的垃圾 int）会造成 GM 越界 AtomicAdd 写，踩坏同 stream 内存池中后续
    // 算子的数据/workspace（表现为此后任意算子楔死，如 NonzeroV2 vector core timeout）。
    // 钳到合法域，梯度累加至边界 batch（与原 ClearBBox pass 的钳制语义一致）。
    // 前置：batchSize >= 1（host 侧已对 batchSize==0 && boxSize>0 的非法输入返回 GRAPH_FAILED）。
    __aicore__ inline int32_t ClampBatchIdx(int32_t batchIdx) const {
        if (batchIdx < 0) {
            return 0;
        }
        if (batchIdx >= static_cast<int32_t>(batchSize)) {
            return static_cast<int32_t>(batchSize) - 1;
        }
        return batchIdx;
    }

    // [fix] 标量链健壮性校验（多核精度 FAIL 根因兜底）：实测存在"异常执行"读取 CopyIn
    // 写入区之外的 UB 残留（各标量来自不同 buffer 的独立垃圾：pIdx=1.0 恒定、坐标有限
    // 垃圾、pCount=NaN → 1/pCount=NaN → gradBin×NaN 全 NaN），经 AtomicAdd 落入
    // grad_input 非法区域（batch 块开头，与输入数据无关，单核不复现）。三层拦截：
    // ① pIdx 与 GM 直读交叉验证：batchIdx 由 CopyIn 经 UB 中转，异常执行的 UB 残留
    //    与 rois 真值不符即整 roi 零散射；
    // ② 标量链一致性：deltaStart = -0.5 × binSize × pooled 是 CopyIn/LoadRoiScalar 的
    //    构造关系，独立垃圾组合不满足（合法数据浮点误差 ~1ULP 远小于容差，零误杀）；
    // ③ 有限性/范围校验：NaN 参与任何比较恒为 false，写法上用"合取取反"，任一标量
    //    为 NaN/Inf 即拦截；pCount ∈ [1, 1e9) 保证 1/pCount 除零免疫；合法 roi 宽高可
    //    为 0，binSize/gridSize 只校验有限性不做正性要求。
    __aicore__ inline bool ScalarChainSane(uint64_t offset) {
        if (pIdx != ClampBatchIdx(static_cast<int32_t>(roisGM.GetValue(offset)))) {
            return false;
        }
        DTYPE_INPUT expectW = pBinSizeW * (DTYPE_INPUT)pooledWidth * (DTYPE_INPUT)(-0.5);
        DTYPE_INPUT expectH = pBinSizeH * (DTYPE_INPUT)pooledHeight * (DTYPE_INPUT)(-0.5);
        DTYPE_INPUT tolW = (expectW >= 0 ? expectW : -expectW) + DTYPE_INPUT(1);
        DTYPE_INPUT tolH = (expectH >= 0 ? expectH : -expectH) + DTYPE_INPUT(1);
        return (pCount >= DTYPE_INPUT(1) && pCount < DTYPE_INPUT(1e9)) &&
            (pBinSizeH > DTYPE_INPUT(-1e9) && pBinSizeH < DTYPE_INPUT(1e9)) &&
            (pBinSizeW > DTYPE_INPUT(-1e9) && pBinSizeW < DTYPE_INPUT(1e9)) &&
            (pBinGridSizeH > DTYPE_INPUT(-1e9) && pBinGridSizeH < DTYPE_INPUT(1e9)) &&
            (pBinGridSizeW > DTYPE_INPUT(-1e9) && pBinGridSizeW < DTYPE_INPUT(1e9)) &&
            (pCos >= DTYPE_INPUT(-1.001) && pCos <= DTYPE_INPUT(1.001)) &&
            (pSin >= DTYPE_INPUT(-1.001) && pSin <= DTYPE_INPUT(1.001)) &&
            (pDeltaStartH > DTYPE_INPUT(-1e9) && pDeltaStartH < DTYPE_INPUT(1e9)) &&
            (pDeltaStartW > DTYPE_INPUT(-1e9) && pDeltaStartW < DTYPE_INPUT(1e9)) &&
            (pDeltaStartH >= expectH - DTYPE_INPUT(1e-3) * tolH &&
             pDeltaStartH <= expectH + DTYPE_INPUT(1e-3) * tolH) &&
            (pDeltaStartW >= expectW - DTYPE_INPUT(1e-3) * tolW &&
             pDeltaStartW <= expectW + DTYPE_INPUT(1e-3) * tolW);
    }

    __aicore__ inline void CopyIn(uint64_t offset, uint32_t computeBatchSize) {
        // [fix] 读数钳制：调用方传入的是 8 对齐补齐数（ceil8(cbs)），尾批可能越过 rois 列尾
        // 造成 MTE2 读越界。钳到列内剩余元素数（offset < boxSize 恒成立，host 均分协议保证
        // offset + cbs <= boxSize，故消费区 cbs 行完整覆盖）；钳后非 8 对齐时改走 DataCopyPad。
        uint32_t remain = boxSize - static_cast<uint32_t>(offset);
        if (computeBatchSize > remain) {
            computeBatchSize = remain;
        }
        if (computeBatchSize % dataSize != 0) {
            DataCopyPadExtParams<DTYPE_INPUT> padExt{false, 0, 0, static_cast<DTYPE_INPUT>(0)};
            DataCopyPad(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
        } else {
            DataCopy(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0], computeBatchSize);
            DataCopy(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1], computeBatchSize);
            DataCopy(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2], computeBatchSize);
            DataCopy(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3], computeBatchSize);
            DataCopy(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4], computeBatchSize);
            DataCopy(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5], computeBatchSize);
        }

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
        pIdx = ClampBatchIdx(idxLocal.GetValue(taskIdx)); // [fix] batch_idx 域外钳制（散射写越界面）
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

        // [fix] 标量链健壮性防御（A5 多核精度 FAIL 根因兜底，机制详见 ScalarChainSane 注释）
        if (!ScalarChainSane(offset)) {
            return;
        }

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
        // [fix] NaN 安全出界检查：NaN 参与任何比较恒为 false，原写法 (y < -1 || y > height
        // || x < -1 || x > width) 对 NaN 坐标不拦截，(int)NaN 截断为 0 得 yl=xl=0，
        // yh=xh=1 恰好通过 xl/xh/yl/yh >= 0 守护，把 NaN 梯度散射进 grad_input 的
        // batch 块开头（A5 实测：多核时固定污染 b=min(1,B-1) 起点 128 元素，表现为
        // 反向 assertRtolEqual FAIL）。改为"合取取反"形式，坐标含 NaN 一律拦截。
        // 同时出界时将 4 个索引全部置 -1（原只置 xl，其余保留旧值，依赖调用方
        // 守护 xl>=0 短路，防御纵深不足）。
        if (!(y >= DTYPE_INPUT(-1) && y <= DTYPE_INPUT(height) &&
              x >= DTYPE_INPUT(-1) && x <= DTYPE_INPUT(width))) {
            xl = -1;
            xh = -1;
            yl = -1;
            yh = -1;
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
    TBuf<TPosition::VECCALC> gradRoiUb;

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
    bool fusedGradRead = false;

    uint32_t dataSize;
    uint32_t alignChannelNum;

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
            CopyIn(offset, alignComputeBatchNum);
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
            CopyIn(offset, alignComputeBatchNum);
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
    // [fix] rois batch_idx 域外防御（与 A5 类 ClampBatchIdx 同语义）：散射写偏移由 batchIdx
    // 计算地址，域外（<0 或 >= batchSize，含 NaN/大值 cast 出的垃圾 int）会造成 GM 越界
    // AtomicAdd 写。钳到合法域，梯度累加至边界 batch。前置：batchSize >= 1（host 侧已对
    // batchSize==0 && boxSize>0 的非法输入返回 GRAPH_FAILED）。
    __aicore__ inline int32_t ClampBatchIdx(int32_t batchIdx) const {
        if (batchIdx < 0) {
            return 0;
        }
        if (batchIdx >= static_cast<int32_t>(batchSize)) {
            return static_cast<int32_t>(batchSize) - 1;
        }
        return batchIdx;
    }

    // [fix] 标量链健壮性校验（与 A5 类同款，机制详见 A5 类 ScalarChainSane 注释）：
    // ① pIdx 与 GM 直读交叉验证；② deltaStart = -0.5 × binSize × pooled 构造关系
    // 一致性；③ 标量有限性/范围校验（NaN 比较恒 false，合取取反拦截）。
    __aicore__ inline bool ScalarChainSane(uint64_t offset) {
        if (pIdx != ClampBatchIdx(static_cast<int32_t>(roisGM.GetValue(offset)))) {
            return false;
        }
        DTYPE_INPUT expectW = pBinSizeW * (DTYPE_INPUT)pooledWidth * (DTYPE_INPUT)(-0.5);
        DTYPE_INPUT expectH = pBinSizeH * (DTYPE_INPUT)pooledHeight * (DTYPE_INPUT)(-0.5);
        DTYPE_INPUT tolW = (expectW >= 0 ? expectW : -expectW) + DTYPE_INPUT(1);
        DTYPE_INPUT tolH = (expectH >= 0 ? expectH : -expectH) + DTYPE_INPUT(1);
        return (pCount >= DTYPE_INPUT(1) && pCount < DTYPE_INPUT(1e9)) &&
            (pBinSizeH > DTYPE_INPUT(-1e9) && pBinSizeH < DTYPE_INPUT(1e9)) &&
            (pBinSizeW > DTYPE_INPUT(-1e9) && pBinSizeW < DTYPE_INPUT(1e9)) &&
            (pBinGridSizeH > DTYPE_INPUT(-1e9) && pBinGridSizeH < DTYPE_INPUT(1e9)) &&
            (pBinGridSizeW > DTYPE_INPUT(-1e9) && pBinGridSizeW < DTYPE_INPUT(1e9)) &&
            (pCos >= DTYPE_INPUT(-1.001) && pCos <= DTYPE_INPUT(1.001)) &&
            (pSin >= DTYPE_INPUT(-1.001) && pSin <= DTYPE_INPUT(1.001)) &&
            (pDeltaStartH > DTYPE_INPUT(-1e9) && pDeltaStartH < DTYPE_INPUT(1e9)) &&
            (pDeltaStartW > DTYPE_INPUT(-1e9) && pDeltaStartW < DTYPE_INPUT(1e9)) &&
            (pDeltaStartH >= expectH - DTYPE_INPUT(1e-3) * tolH &&
             pDeltaStartH <= expectH + DTYPE_INPUT(1e-3) * tolH) &&
            (pDeltaStartW >= expectW - DTYPE_INPUT(1e-3) * tolW &&
             pDeltaStartW <= expectW + DTYPE_INPUT(1e-3) * tolW);
    }

    __aicore__ inline void CopyIn(uint64_t offset, uint32_t computeBatchSize) {
        // [fix] 读数钳制：调用方传入的是 8 对齐补齐数（ceil8(cbs)），尾批可能越过 rois 列尾
        // 造成 MTE2 读越界。钳到列内剩余元素数（ROI/LARGE_ROI 模式 host 切分保证
        // offset + cbs <= boxSize，消费区 cbs 行完整覆盖；POOLED_ROW 系模式不消费本函数）；
        // 钳后非 8 对齐时改走 DataCopyPad。
        uint32_t remain = boxSize - static_cast<uint32_t>(offset);
        if (computeBatchSize > remain) {
            computeBatchSize = remain;
        }
        if (computeBatchSize % dataSize != 0) {
            DataCopyPadExtParams<DTYPE_INPUT> padExt{false, 0, 0, static_cast<DTYPE_INPUT>(0)};
            DataCopyPad(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
            DataCopyPad(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5],
                DataCopyExtParams{1, static_cast<uint32_t>(computeBatchSize * sizeof(DTYPE_INPUT)), 0, 0, 0}, padExt);
        } else {
            DataCopy(tmpLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 0], computeBatchSize);
            DataCopy(xLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 1], computeBatchSize);
            DataCopy(yLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 2], computeBatchSize);
            DataCopy(wLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 3], computeBatchSize);
            DataCopy(hLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 4], computeBatchSize);
            DataCopy(angleLocal, roisGM[offset + static_cast<uint64_t>(boxSize) * 5], computeBatchSize);
        }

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
        pIdx = ClampBatchIdx(static_cast<int32_t>(roisGM.GetValue(roiIdx + static_cast<uint64_t>(boxSize) * 0))); // [fix] batch_idx 域外钳制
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
        // [fix] 标量链健壮性防御（与 Compute 同款思路，注释见 A5 类 Compute）：GM 直读的
        // roi 数据本身可能异常（NaN/Inf 宽高/角度）。任一标量非有限或 count 非法时置
        // 零采样网格（for 循环 0 次 → 整 roi 零散射），pCount/pInvCount 保持合法防除零。
        // NaN 参与任何比较恒为 false，写法上用"合取取反"。
        if (!(pCount >= DTYPE_INPUT(1) && pCount < DTYPE_INPUT(1e9)) ||
            !(pBinSizeH > DTYPE_INPUT(-1e9) && pBinSizeH < DTYPE_INPUT(1e9)) ||
            !(pBinSizeW > DTYPE_INPUT(-1e9) && pBinSizeW < DTYPE_INPUT(1e9)) ||
            !(pBinGridSizeH > DTYPE_INPUT(-1e9) && pBinGridSizeH < DTYPE_INPUT(1e9)) ||
            !(pBinGridSizeW > DTYPE_INPUT(-1e9) && pBinGridSizeW < DTYPE_INPUT(1e9)) ||
            !(pCos >= DTYPE_INPUT(-1.001) && pCos <= DTYPE_INPUT(1.001)) ||
            !(pSin >= DTYPE_INPUT(-1.001) && pSin <= DTYPE_INPUT(1.001)) ||
            !(pDeltaStartH > DTYPE_INPUT(-1e9) && pDeltaStartH < DTYPE_INPUT(1e9)) ||
            !(pDeltaStartW > DTYPE_INPUT(-1e9) && pDeltaStartW < DTYPE_INPUT(1e9))) {
            pBinGridH = 0;
            pBinGridW = 0;
            pCount = 1;
            pInvCount = 1;
        }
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
        pIdx = ClampBatchIdx(idxLocal.GetValue(taskIdx)); // [fix] batch_idx 域外钳制（散射写越界面）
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
        // [fix] 标量链健壮性防御（与 A5 类 Compute 同款，机制详见 ScalarChainSane 注释）
        if (!ScalarChainSane(offset)) {
            return;
        }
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
        pIdx = ClampBatchIdx(idxLocal.GetValue(taskIdx)); // [fix] batch_idx 域外钳制（散射写越界面）
        pX = xLocal.GetValue(taskIdx);
        pY = yLocal.GetValue(taskIdx);
        pCos = cosLocal.GetValue(taskIdx);
        pSin = sinLocal.GetValue(taskIdx);
        pDeltaStartW = deltaStartWLocal.GetValue(taskIdx);
        pDeltaStartH = deltaStartHLocal.GetValue(taskIdx);
        pBinGridSizeH = binGridSizeHLocal.GetValue(taskIdx);
        pBinGridSizeW = binGridSizeWLocal.GetValue(taskIdx);
        // [fix] 标量链健壮性防御（与 Compute 同款，机制详见 ScalarChainSane 注释）
        if (!ScalarChainSane(offset)) {
            return;
        }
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
        pIdx = ClampBatchIdx(idxLocal.GetValue(taskIdx)); // [fix] batch_idx 域外钳制（散射写越界面）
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
        // [fix] 标量链健壮性防御（与 Compute 同款，机制详见 ScalarChainSane 注释）
        if (!ScalarChainSane(offset)) {
            return;
        }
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
        // [fix] NaN 安全出界检查（与 A5 类同源缺陷、同款修复，注释见 A5 类）：
        // 原写法对 NaN 坐标不拦截，(int)NaN=0 通过守护产生越界散射。
        if (!(y >= DTYPE_INPUT(-1) && y <= DTYPE_INPUT(height) &&
              x >= DTYPE_INPUT(-1) && x <= DTYPE_INPUT(width))) {
            xl = -1;
            xh = -1;
            yl = -1;
            yh = -1;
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
    KernelNpuRoiAlignRotatedGrad op;
    op.Init(input, rois, grad_output, grad_input, tilingDevice);
    op.Process();
}
