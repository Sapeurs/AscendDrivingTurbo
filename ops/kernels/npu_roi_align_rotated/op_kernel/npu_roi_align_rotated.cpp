/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 */
/*
 * A5(Ascend950，__CCE_AICORE__ == 310 分支) 性能优化版 V2（2026-11-13）
 * V1：对齐 A2/A3 主线已验证结构（删伪队列/屏障墙，恢复 fast path），保留 A5 V_S 同步。
 *     实测 16314us -> 11684us；新瓶颈 = MTE2 69.5%（每采样点一次 2KB 碎片 DMA，任务开销主导）。
 * V2 新增合并搬运路径（merged_path）：
 *     sin_theta==0（angle=0/π，性能负载主路径）且 channels 对齐且 grid_w<=6 时，
 *     同一 iy 的所有采样点 y 坐标相同 -> 每 iy 一次 DataCopy 搬 2 行 x span 列
 *     （span = max(x_ceil)-min(x_floor)+1，上限 8），MTE2 任务数减半、单次粒度 2KB -> ~8KB；
 *     加权累加改用 UB 内偏移切片，数学与逐点路径严格等价（含边界 clamp/出界跳过）。
 *     span>8 或 grid_w>6 或 sin_theta!=0 时自动退回逐点路径（通用输入不受影响）。
 * V3 新增 MergedBinInterpolate2Y：sampling 对齐且 grid_h==2（含 sampling_ratio==2 主负载）时
 *     将 iy=0/1 两行合并为一次 DataCopy（rows<=4 行 x span<=8 列，rows>4 退 V2 per-iy），
 *     MTE2 任务数再减半（9408 -> 4704 次/核）。
 * V4 软件流水：merged 2Y 路径的 bin 循环重构为两级流水——iter k 先为 bin(k+1) 计算参数并
 *     发起 DataCopy，再等 bin(k) 数据做加权累加/写出；MTE2 搬运与计算重叠（V4b 实测 7603us）。
 * V4c 精度修复：V4b 中 TQue<VECIN> 的 EnQue/DeQue 在流水模式（同队列 2 个 in-flight copy）
 *     下同步配对失效（A5 AIV 的 GetBuff/ReleaseBuff mutex 机制），DeQue 提前返回未写入
 *     buffer -> 个别 bin 输出 0。改为 TBuf 双缓冲 fmBuf[2] + 手工事件对：
 *     IssueCopy2Y: WaitFlag(V_MTE2) -> DataCopy -> SetFlag(MTE2_V)
 *     Accumulate2Y: WaitFlag(MTE2_V) -> 累加 -> SetFlag(V_MTE2)
 *     事件经 TPipe::AllocEventID 分配（A5 QUE_MAX_EVENT=8，AIV 框架队列不占事件池）。
 *     inQueueInput 队列恢复 input_buffer_size*16，仅供非流水路径使用。
 * 精度验证：10 shape CPU-golden 对拍（V4b 流水路径 FAIL，V4c 需复测）。
 * 本文件 A2/A3(ascend910b/ascend910_93) 与 A5(ascend950) 构建共用：
 * kernel 侧以 __CCE_AICORE__ == 310 区分 A5 代码（CANN 编译 ascend950 时自动定义），
 * host 侧对应宏为 __DRIVING_HOST_AICORE__ == 310（op_host/npu_roi_align_rotated.cpp）。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "lib/matmul_intf.h"
#include <cmath>

using namespace AscendC;
using namespace std;
constexpr uint32_t BUFFER_NUM = 2;
const int32_t aligned_byte_num = 8;
const int32_t rois_info_num = 6;
#if __CCE_AICORE__ == 310
// A5(ascend950) 合并搬运路径参数上限
constexpr int32_t MERGED_SPAN_LIMIT = 8;
constexpr int32_t MERGED_GRID_W_LIMIT = 6;
constexpr int32_t MERGED_ROWS_LIMIT = 4;
#endif

class NpuRoiAlignRotated {
  public:
    __aicore__ inline NpuRoiAlignRotated() {}
    __aicore__ inline void Init(
        GM_ADDR input, GM_ADDR rois, GM_ADDR output, const NpuRoiAlignRotatedTilingData *tiling_data) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        tileNum = tiling_data->tileNum;
        blockDim = tiling_data->blockDim;
        ub_total_size = tiling_data->ub_total_size;
        batch_size = tiling_data->batch_size;
        channels = tiling_data->channels;
        channels_aligned = tiling_data->channels_aligned;
        input_h = tiling_data->input_h;
        input_w = tiling_data->input_w;
        rois_num_aligned = tiling_data->rois_num_aligned;
        tail_num = tiling_data->tail_num;
        spatial_scale = tiling_data->spatial_scale;
        sampling_ratio = tiling_data->sampling_ratio;
        pooled_height = tiling_data->pooled_height;
        pooled_width = tiling_data->pooled_width;
        aligned = tiling_data->aligned;
        clockwise = tiling_data->clockwise;
        rois_num_per_Lcore = tiling_data->rois_num_per_Lcore;
        rois_num_per_Score = tiling_data->rois_num_per_Score;
        Lcore_num = tiling_data->Lcore_num;
        Score_num = tiling_data->Score_num;
        input_buffer_size = tiling_data->input_buffer_size;
        blockIndex = GetBlockIdx();

        if (aligned == true) {
            offset_scalar = -0.5;
        } else {
            offset_scalar = static_cast<float>(0);
        }

        total_rois_num = rois_num_aligned - tail_num;
        output_shape = pooled_height * pooled_width;

        if (blockIndex < Lcore_num) {
            rois_num_per_core = rois_num_per_Lcore;
        } else {
            rois_num_per_core = rois_num_per_Score;
        }

        uint32_t ub_size_for_loop = (static_cast<uint32_t>(ub_total_size)) / 8;
        uint32_t roi_size = rois_info_num * sizeof(float);
        rois_num_per_loop_limit = ((ub_size_for_loop / roi_size) / aligned_byte_num) * aligned_byte_num;
        if (rois_num_per_loop_limit == 0) {
            loopCount = 0;
            rois_num_per_loop = 0;
        } else if (rois_num_per_core <= rois_num_per_loop_limit) {
            loopCount = 1;
            rois_num_per_loop = rois_num_per_core;
        } else {
            loopCount = (rois_num_per_core - rois_num_per_loop_limit) / rois_num_per_loop_limit + 1;
            rois_num_per_loop = rois_num_per_loop_limit;
        }

        uint32_t rois_buffer_size =
            ((rois_num_per_loop + aligned_byte_num - 1) / aligned_byte_num) * aligned_byte_num * sizeof(float);

        ASSERT(tileNum != 0 && "tile num can not be zero!");

        inputGM.SetGlobalBuffer(
            (__gm__ DTYPE_INPUT *)input, static_cast<uint64_t>(batch_size) * channels * input_h * input_w);
        roisGM.SetGlobalBuffer((__gm__ DTYPE_ROIS *)rois, static_cast<uint64_t>(rois_num_aligned) * rois_info_num);
        outputGM.SetGlobalBuffer((__gm__ DTYPE_OUTPUT *)output,
            static_cast<uint64_t>(total_rois_num) * channels * pooled_height * pooled_width);

        pipe.InitBuffer(RoisQueueBatchIdx, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoisQueueCenterX, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoisQueueCenterY, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoisQueueWidth, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoisQueueHeight, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoisQueueTheta, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(PwBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(PhBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(BinSizeHBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(BinSizeWBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(BinGridSizeHBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(BinGridSizeWBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(GridHBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(GridWBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(SinThetaBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(CosThetaBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoiStartHBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(RoiStartWBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(CountTensorBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(GridMulBuffer, BUFFER_NUM, rois_buffer_size);
        pipe.InitBuffer(OutputValueBuffer, BUFFER_NUM, input_buffer_size);
        pipe.InitBuffer(CountChannelBuffer, BUFFER_NUM, input_buffer_size);
        pipe.InitBuffer(WeightBuffer, BUFFER_NUM, input_buffer_size);
        pipe.InitBuffer(ValueBuffer, input_buffer_size);
        pipe.InitBuffer(TmpValueBuffer, BUFFER_NUM, input_buffer_size);
        pipe.InitBuffer(AtomicAddBuffer, BUFFER_NUM, input_buffer_size);
        if (channels == channels_aligned) {
#if __CCE_AICORE__ == 310
            // A5：inQueueInput ×16 仅供非流水路径；流水路径用 fmBuf[2] 双缓冲 + 手工事件对（V4c）
            pipe.InitBuffer(inQueueInput, BUFFER_NUM, input_buffer_size * 16);
            pipe.InitBuffer(fmBuf[0], input_buffer_size * 32);
            pipe.InitBuffer(fmBuf[1], input_buffer_size * 32);
            mEv[0] = pipe.AllocEventID<HardEvent::MTE2_V>();
            mEv[1] = pipe.AllocEventID<HardEvent::MTE2_V>();
            vEv[0] = pipe.AllocEventID<HardEvent::V_MTE2>();
            vEv[1] = pipe.AllocEventID<HardEvent::V_MTE2>();
            SetFlag<HardEvent::V_MTE2>(vEv[0]);
            SetFlag<HardEvent::V_MTE2>(vEv[1]);
#else
            pipe.InitBuffer(inQueueInput, BUFFER_NUM, input_buffer_size * 4);
#endif
        } else {
            pipe.InitBuffer(inQueueInput, BUFFER_NUM, input_buffer_size);
        }
    }

    __aicore__ inline void Process() {
        if (rois_num_per_core > 0) {
            OutputValue = OutputValueBuffer.AllocTensor<float>();
            CountChannel = CountChannelBuffer.AllocTensor<float>();
            WeightTensor = WeightBuffer.AllocTensor<float>();
            ValueTensor = ValueBuffer.Get<float>();
            TmpValueTensor = TmpValueBuffer.AllocTensor<float>();

            BinSizeH = BinSizeHBuffer.AllocTensor<float>();
            BinSizeW = BinSizeWBuffer.AllocTensor<float>();
            RoiBinGridH = BinGridSizeHBuffer.AllocTensor<float>();
            RoiBinGridW = BinGridSizeWBuffer.AllocTensor<float>();
            GridHTensor = GridHBuffer.AllocTensor<float>();
            GridWTensor = GridWBuffer.AllocTensor<float>();
            RoiSinTheta = SinThetaBuffer.AllocTensor<float>();
            RoiCosTheta = CosThetaBuffer.AllocTensor<float>();
            RoiStartH = RoiStartHBuffer.AllocTensor<float>();
            RoiStartW = RoiStartWBuffer.AllocTensor<float>();
            CountTensor = CountTensorBuffer.AllocTensor<float>();
            GridMulTensor = GridMulBuffer.AllocTensor<float>();

            Pw = PwBuffer.AllocTensor<float>();
            Ph = PhBuffer.AllocTensor<float>();
            AtomicAddTensor = AtomicAddBuffer.AllocTensor<float>();
            PipeBarrier<PIPE_V>();

            Duplicate(Pw, static_cast<float>(pooled_width), rois_num_per_loop);
            Duplicate(Ph, static_cast<float>(pooled_height), rois_num_per_loop);
            Duplicate(AtomicAddTensor, static_cast<float>(1), channels_aligned);
            for (int32_t idx = channels; idx < channels_aligned; idx++) {
                AtomicAddTensor.SetValue(idx, static_cast<float>(0));
            }
            for (uint32_t i = 0; i < loopCount; i++) {
                RoisCopyIn(i, rois_num_per_loop);
                Compute(i, rois_num_per_loop);
            }

            OutputValueBuffer.FreeTensor<float>(OutputValue);
            CountChannelBuffer.FreeTensor<float>(CountChannel);
            WeightBuffer.FreeTensor<float>(WeightTensor);
            TmpValueBuffer.FreeTensor<float>(TmpValueTensor);

            PwBuffer.FreeTensor<float>(Pw);
            PhBuffer.FreeTensor<float>(Ph);
            AtomicAddBuffer.FreeTensor<float>(AtomicAddTensor);

            BinSizeHBuffer.FreeTensor<float>(BinSizeH);
            BinSizeWBuffer.FreeTensor<float>(BinSizeW);
            BinGridSizeHBuffer.FreeTensor<float>(RoiBinGridH);
            BinGridSizeWBuffer.FreeTensor<float>(RoiBinGridW);
            GridHBuffer.FreeTensor<float>(GridHTensor);
            GridWBuffer.FreeTensor<float>(GridWTensor);
            SinThetaBuffer.FreeTensor<float>(RoiSinTheta);
            CosThetaBuffer.FreeTensor<float>(RoiCosTheta);
            RoiStartHBuffer.FreeTensor<float>(RoiStartH);
            RoiStartWBuffer.FreeTensor<float>(RoiStartW);
            CountTensorBuffer.FreeTensor<float>(CountTensor);
            GridMulBuffer.FreeTensor<float>(GridMulTensor);
            PipeBarrier<PIPE_ALL>();
        }
    }

  private:
    __aicore__ inline void RoisCopyIn(uint32_t progress, int32_t rois_num) {
        LocalTensor<DTYPE_ROIS> RoisBatchIdx = RoisQueueBatchIdx.AllocTensor<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisCenterX = RoisQueueCenterX.AllocTensor<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisCenterY = RoisQueueCenterY.AllocTensor<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisWidth = RoisQueueWidth.AllocTensor<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisHeight = RoisQueueHeight.AllocTensor<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisTheta = RoisQueueTheta.AllocTensor<DTYPE_ROIS>();
        PipeBarrier<PIPE_ALL>();

        DataCopyParams copy_params = {
            static_cast<uint16_t>(1), static_cast<uint16_t>(rois_num * sizeof(DTYPE_ROIS)), 0, 0};
        DataCopyPadParams pad_params = {true, 0, 0, 0};

        if (blockIndex < Lcore_num) {
            uint64_t pre_idx = blockIndex * rois_num_per_core + progress * rois_num_per_loop;
            uint64_t cast_total_rois_num = static_cast<uint64_t>(total_rois_num);
            DataCopyPad(RoisBatchIdx, roisGM[pre_idx], copy_params, pad_params);
            DataCopyPad(RoisCenterX, roisGM[pre_idx + cast_total_rois_num], copy_params, pad_params);
            DataCopyPad(RoisCenterY, roisGM[pre_idx + cast_total_rois_num * 2], copy_params, pad_params);
            DataCopyPad(RoisWidth, roisGM[pre_idx + cast_total_rois_num * 3], copy_params, pad_params);
            DataCopyPad(RoisHeight, roisGM[pre_idx + cast_total_rois_num * 4], copy_params, pad_params);
            DataCopyPad(RoisTheta, roisGM[pre_idx + cast_total_rois_num * 5], copy_params, pad_params);
            PipeBarrier<PIPE_ALL>();
        } else {
            uint64_t pre_idx = static_cast<uint64_t>(Lcore_num) * rois_num_per_Lcore +
                (blockIndex - Lcore_num) * rois_num_per_core + progress * rois_num_per_loop;
            uint64_t cast_total_rois_num = static_cast<uint64_t>(total_rois_num);
            DataCopyPad(RoisBatchIdx, roisGM[pre_idx], copy_params, pad_params);
            DataCopyPad(RoisCenterX, roisGM[pre_idx + cast_total_rois_num], copy_params, pad_params);
            DataCopyPad(RoisCenterY, roisGM[pre_idx + cast_total_rois_num * 2], copy_params, pad_params);
            DataCopyPad(RoisWidth, roisGM[pre_idx + cast_total_rois_num * 3], copy_params, pad_params);
            DataCopyPad(RoisHeight, roisGM[pre_idx + cast_total_rois_num * 4], copy_params, pad_params);
            DataCopyPad(RoisTheta, roisGM[pre_idx + cast_total_rois_num * 5], copy_params, pad_params);
            PipeBarrier<PIPE_ALL>();
        }

        RoisQueueBatchIdx.EnQue<DTYPE_ROIS>(RoisBatchIdx);
        RoisQueueCenterX.EnQue<DTYPE_ROIS>(RoisCenterX);
        RoisQueueCenterY.EnQue<DTYPE_ROIS>(RoisCenterY);
        RoisQueueWidth.EnQue<DTYPE_ROIS>(RoisWidth);
        RoisQueueHeight.EnQue<DTYPE_ROIS>(RoisHeight);
        RoisQueueTheta.EnQue<DTYPE_ROIS>(RoisTheta);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Compute(uint32_t progress, int32_t rois_num) {
        LocalTensor<DTYPE_ROIS> RoisBatchIdx = RoisQueueBatchIdx.DeQue<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisCenterX = RoisQueueCenterX.DeQue<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisCenterY = RoisQueueCenterY.DeQue<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisWidth = RoisQueueWidth.DeQue<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisHeight = RoisQueueHeight.DeQue<DTYPE_ROIS>();
        LocalTensor<DTYPE_ROIS> RoisTheta = RoisQueueTheta.DeQue<DTYPE_ROIS>();

        Muls(RoisCenterX, RoisCenterX, spatial_scale, rois_num);
        Muls(RoisCenterY, RoisCenterY, spatial_scale, rois_num);
        Muls(RoisWidth, RoisWidth, spatial_scale, rois_num);
        Muls(RoisHeight, RoisHeight, spatial_scale, rois_num);
        PipeBarrier<PIPE_V>();

        Adds(RoisCenterX, RoisCenterX, offset_scalar, rois_num);
        Adds(RoisCenterY, RoisCenterY, offset_scalar, rois_num);

        if (!aligned) {
            Maxs(RoisWidth, RoisWidth, (float)1.0, rois_num);
            Maxs(RoisHeight, RoisHeight, (float)1.0, rois_num);
        }

        if (clockwise) {
            Muls(RoisTheta, RoisTheta, (float)(-1.0), rois_num);
        }
        PipeBarrier<PIPE_V>();

        Muls(RoiStartH, RoisHeight, (float)(-0.5), rois_num);
        Muls(RoiStartW, RoisWidth, (float)(-0.5), rois_num);
        Div(BinSizeH, RoisHeight, Ph, rois_num);
        Div(BinSizeW, RoisWidth, Pw, rois_num);
        Sin(RoiSinTheta, RoisTheta);
        Cos(RoiCosTheta, RoisTheta);
        PipeBarrier<PIPE_V>();

        if (sampling_ratio == 2) {
            Muls(GridHTensor, BinSizeH, static_cast<float>(0.5), rois_num);
            Muls(GridWTensor, BinSizeW, static_cast<float>(0.5), rois_num);
            PipeBarrier<PIPE_V>();
        } else if (sampling_ratio > 0) {
            RoiBinGridH.SetSize(rois_num);
            Duplicate(RoiBinGridH, static_cast<float>(sampling_ratio), rois_num);
            Duplicate(RoiBinGridW, static_cast<float>(sampling_ratio), rois_num);
            PipeBarrier<PIPE_V>();
            Div(GridHTensor, BinSizeH, RoiBinGridH, rois_num);
            Div(GridWTensor, BinSizeW, RoiBinGridW, rois_num);
            Mul(GridMulTensor, RoiBinGridW, RoiBinGridH, rois_num);
            Maxs(CountTensor, GridMulTensor, (float)1., rois_num);
            PipeBarrier<PIPE_V>();
        } else {
            Ceil(RoiBinGridH, BinSizeH, rois_num);
            Ceil(RoiBinGridW, BinSizeW, rois_num);
            PipeBarrier<PIPE_V>();
            Div(GridHTensor, BinSizeH, RoiBinGridH, rois_num);
            Div(GridWTensor, BinSizeW, RoiBinGridW, rois_num);
            Mul(GridMulTensor, RoiBinGridW, RoiBinGridH, rois_num);
            Maxs(CountTensor, GridMulTensor, (float)1., rois_num);
            PipeBarrier<PIPE_V>();
        }

        int32_t output_index = ComputeOutputIndex(progress);

        for (uint32_t j = 0; j < rois_num; j++) {
            float batch_idx = RoisBatchIdx.GetValue(j);
            batch_idx = static_cast<int32_t>(batch_idx);

            if (output_index < (total_rois_num * pooled_height * pooled_width)) {
                ComputeItem(output_index, j, batch_idx, RoisCenterX.GetValue(j), RoisCenterY.GetValue(j));
            }
            output_index += output_shape;
        }

        RoisQueueBatchIdx.FreeTensor<float>(RoisBatchIdx);
        RoisQueueCenterX.FreeTensor<float>(RoisCenterX);
        RoisQueueCenterY.FreeTensor<float>(RoisCenterY);
        RoisQueueWidth.FreeTensor<float>(RoisWidth);
        RoisQueueHeight.FreeTensor<float>(RoisHeight);
        RoisQueueTheta.FreeTensor<float>(RoisTheta);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline int32_t ComputeOutputIndex(uint32_t progress) {
        int32_t output_index;
        if (blockIndex < Lcore_num) {
            output_index =
                pooled_height * pooled_width * (blockIndex * rois_num_per_core + progress * rois_num_per_loop);
        } else {
            output_index = pooled_height * pooled_width *
                (Lcore_num * rois_num_per_Lcore + (blockIndex - Lcore_num) * rois_num_per_core +
                    progress * rois_num_per_loop);
        }
        return output_index;
    }

#if __CCE_AICORE__ == 310
    struct RoiBinParams {
        bool copyable;
        bool multirow;
        bool pointwise;
        bool empty;
        bool yok[2];
        int32_t grid_w_cnt;
        float yv[2], ly[2], hy[2];
        int32_t yf[2], yc[2];
        int32_t y_start;
        int32_t rows;
        int32_t min_f;
        int32_t span;
        int32_t datacopy_idx;
        float x_raw[MERGED_SPAN_LIMIT];
        float lx[MERGED_SPAN_LIMIT], hx[MERGED_SPAN_LIMIT];
        int32_t xf[MERGED_SPAN_LIMIT], xc[MERGED_SPAN_LIMIT];
    };

    __aicore__ inline RoiBinParams CalcBinParams2Y(int32_t batch_idx, int32_t ph, int32_t pw,
        int32_t grid_w_cnt, float roi_start_h, float roi_start_w, float bin_size_h, float bin_size_w, float grid_h,
        float grid_w, float sin_theta, float cos_theta, float roi_center_h, float roi_center_w) {
        RoiBinParams p;
        p.copyable = false;
        p.multirow = false;
        p.pointwise = false;
        p.empty = false;
        p.grid_w_cnt = grid_w_cnt;
        p.y_start = 0;
        p.rows = 0;
        p.min_f = 0;
        p.span = 0;
        p.datacopy_idx = 0;
        float yy[2];
        yy[0] = roi_start_h + ph * bin_size_h + 0.5f * grid_h;
        yy[1] = roi_start_h + ph * bin_size_h + 1.5f * grid_h;
        for (int k = 0; k < 2; k++) {
            float y = yy[k] * cos_theta + roi_center_h;
            if (y < (float)-1.0 || y > (float)input_h) {
                p.yok[k] = false;
                p.yf[k] = -1;
                p.yc[k] = -1;
                continue;
            }
            p.yok[k] = true;
            if (y <= static_cast<float>(0)) {
                y = static_cast<float>(0);
            }
            int32_t y_floor = static_cast<int32_t>(y);
            int32_t y_ceil = y_floor + 1;
            if (y_floor >= input_h - 1) {
                y_ceil = input_h - 1;
                y_floor = y_ceil;
                y = static_cast<float>(y_ceil);
            }
            p.yv[k] = y;
            p.ly[k] = y - static_cast<float>(y_floor);
            p.hy[k] = static_cast<float>(1) - p.ly[k];
            p.yf[k] = y_floor;
            p.yc[k] = y_ceil;
        }
        if (!p.yok[0] && !p.yok[1]) {
            p.empty = true;
            return p;
        }
        p.min_f = input_w;
        int32_t max_c = -1;
        for (int ix = 0; ix < grid_w_cnt; ix++) {
            const float xx = roi_start_w + pw * bin_size_w + (ix + .5f) * grid_w;
            const float x_raw = yy[0] * sin_theta + xx * cos_theta + roi_center_w;
            p.x_raw[ix] = x_raw;
            p.xf[ix] = -1;
            if (x_raw < (float)-1.0 || x_raw > (float)input_w) {
                continue;
            }
            float x = x_raw;
            if (x <= static_cast<float>(0)) {
                x = static_cast<float>(0);
            }
            int32_t x_floor = static_cast<int32_t>(x);
            int32_t x_ceil = x_floor + 1;
            if (x_floor >= (input_w - 1)) {
                x_ceil = input_w - 1;
                x_floor = x_ceil;
                x = static_cast<float>(x_ceil);
            }
            p.lx[ix] = x - static_cast<float>(x_floor);
            p.hx[ix] = static_cast<float>(1) - p.lx[ix];
            p.xf[ix] = x_floor;
            p.xc[ix] = x_ceil;
            if (x_floor < p.min_f) {
                p.min_f = x_floor;
            }
            if (x_ceil > max_c) {
                max_c = x_ceil;
            }
        }
        if (max_c < p.min_f) {
            p.empty = true;
            return p;
        }
        p.span = max_c - p.min_f + 1;
        if (p.span > MERGED_SPAN_LIMIT) {
            p.pointwise = true;
            return p;
        }
        p.y_start = (p.yok[0] && p.yok[1]) ? (p.yf[0] < p.yf[1] ? p.yf[0] : p.yf[1])
                                           : (p.yok[0] ? p.yf[0] : p.yf[1]);
        int32_t y_end = (p.yok[0] && p.yok[1]) ? (p.yc[0] > p.yc[1] ? p.yc[0] : p.yc[1])
                                               : (p.yok[0] ? p.yc[0] : p.yc[1]);
        p.rows = y_end - p.y_start + 1;
        if (p.rows > MERGED_ROWS_LIMIT) {
            p.multirow = true;
            return p;
        }
        p.copyable = true;
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        p.datacopy_idx = channels * (input_w * p.y_start + p.min_f) + pre_idx;
        return p;
    }

    __aicore__ inline void IssueCopy2Y(int32_t slot, const RoiBinParams &p) {
        WaitFlag<HardEvent::V_MTE2>(vEv[slot]);
        LocalTensor<float> FeatureMap = fmBuf[slot].Get<float>();
        DataCopyParams copy_params = {(uint16_t)p.rows, (uint16_t)(p.span * channels / aligned_byte_num),
            (uint16_t)((static_cast<uint16_t>(input_w) - static_cast<uint16_t>(p.span)) * channels / aligned_byte_num),
            (uint16_t)0};
        DataCopy(FeatureMap, inputGM[static_cast<uint64_t>(p.datacopy_idx)], copy_params);
        SetFlag<HardEvent::MTE2_V>(mEv[slot]);
    }

    __aicore__ inline void Accumulate2Y(int32_t slot, const RoiBinParams &p) {
        WaitFlag<HardEvent::MTE2_V>(mEv[slot]);
        LocalTensor<float> FeatureMap = fmBuf[slot].Get<float>();
        const int32_t row_stride = p.span * channels;
        for (int k = 0; k < 2; k++) {
            if (!p.yok[k]) {
                continue;
            }
            const int32_t r0 = (p.yf[k] - p.y_start) * row_stride;
            const int32_t r1 = (p.yc[k] - p.y_start) * row_stride;
            for (int ix = 0; ix < p.grid_w_cnt; ix++) {
                if (p.xf[ix] < 0) {
                    continue;
                }
                const int32_t o0 = (p.xf[ix] - p.min_f) * channels;
                const int32_t o1 = (p.xc[ix] - p.min_f) * channels;
                const float w1 = p.hy[k] * p.hx[ix];
                const float w2 = p.hy[k] * p.lx[ix];
                const float w3 = p.ly[k] * p.hx[ix];
                const float w4 = p.ly[k] * p.lx[ix];

                Muls(TmpValueTensor, FeatureMap[r0 + o0], w1, channels);
                Muls(ValueTensor, FeatureMap[r0 + o1], w2, channels);
                PipeBarrier<PIPE_V>();
                Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
                PipeBarrier<PIPE_V>();
                Muls(TmpValueTensor, FeatureMap[r1 + o0], w3, channels);
                PipeBarrier<PIPE_V>();
                Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
                PipeBarrier<PIPE_V>();
                Muls(TmpValueTensor, FeatureMap[r1 + o1], w4, channels);
                PipeBarrier<PIPE_V>();
                Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
                PipeBarrier<PIPE_V>();

                Add(OutputValue, OutputValue, ValueTensor, channels);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE2>(vEv[slot]);
    }

    __aicore__ inline void PointwiseBin2Y(const RoiBinParams &p, int32_t batch_idx, int32_t index) {
        for (int k = 0; k < 2; k++) {
            if (!p.yok[k]) {
                continue;
            }
            for (int ix = 0; ix < p.grid_w_cnt; ix++) {
                bilinear_interpolate(batch_idx, p.x_raw[ix], p.yv[k], index);
                Add(OutputValue, OutputValue, ValueTensor, channels);
                PipeBarrier<PIPE_V>();
            }
        }
    }
#endif

    __aicore__ inline void ComputeItem(
        int32_t output_index, uint32_t roi_idx, int32_t batch_idx, float roi_center_w, float roi_center_h) {
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        int32_t roi_bin_grid_h = sampling_ratio == 2 ? 2 : static_cast<int32_t>(RoiBinGridH.GetValue(roi_idx));
        int32_t roi_bin_grid_w = sampling_ratio == 2 ? 2 : static_cast<int32_t>(RoiBinGridW.GetValue(roi_idx));
        // [fix] 自适应采样 grid 域外防御（与 grad 同源缺口，训练挂死复盘：发散 iter 的
        // roi 宽高 Inf/巨值/NaN，预计算 Ceil 后 fp32→int32 饱和产巨值（Inf→INT_MAX），
        // 采样循环单 roi 21 亿+迭代 → vector core timeout 507034；A5 分支更有
        // (uint32_t) 强转放大——负值垃圾直接变 21 亿）。合法上界 =
        // ceil(feature 尺寸/pooled 尺寸)（合法 roi 恒不超，正常输入零误杀）；域外
        // 一律钳 1：单点空采样（非法 binSize → 采样点出界被 bilinear 域检查拦截，
        // fwd 输出 0），训练可继续（发散 iter 本由 AMP skip 掉）。
        const int32_t maxGridH = static_cast<int32_t>((input_h + pooled_height - 1) / pooled_height);
        const int32_t maxGridW = static_cast<int32_t>((input_w + pooled_width - 1) / pooled_width);
        if (roi_bin_grid_h <= 0 || roi_bin_grid_h > maxGridH) {
            roi_bin_grid_h = 1;
        }
        if (roi_bin_grid_w <= 0 || roi_bin_grid_w > maxGridW) {
            roi_bin_grid_w = 1;
        }
        float bin_size_h = BinSizeH.GetValue(roi_idx);
        float bin_size_w = BinSizeW.GetValue(roi_idx);
        float grid_h = GridHTensor.GetValue(roi_idx);
        float grid_w = GridWTensor.GetValue(roi_idx);
        float roi_start_h = RoiStartH.GetValue(roi_idx);
        float roi_start_w = RoiStartW.GetValue(roi_idx);
        float sin_theta = RoiSinTheta.GetValue(roi_idx);
        float cos_theta = RoiCosTheta.GetValue(roi_idx);
        if (sampling_ratio != 2) {
            float count = CountTensor.GetValue(roi_idx);
            Duplicate(CountChannel, count, channels_aligned);
        }

#if __CCE_AICORE__ == 310
        // A5：merged_path 命中且 grid_h==2 时走 2Y 软件流水（V4c），否则退回逐行/逐点路径
        bool merged_path =
            (sin_theta == 0.0f) && (channels == channels_aligned) && (roi_bin_grid_w <= MERGED_GRID_W_LIMIT);

        if (merged_path && roi_bin_grid_h == 2) {
            RoiBinParams ps[2];
            int32_t cur = 0;
            ps[0] = CalcBinParams2Y(batch_idx, 0, 0, roi_bin_grid_w, roi_start_h, roi_start_w,
                bin_size_h, bin_size_w, grid_h, grid_w, sin_theta, cos_theta, roi_center_h, roi_center_w);
            if (ps[0].copyable) {
                IssueCopy2Y(0, ps[0]);
            }
            for (int32_t bi = 0; bi < output_shape; bi++) {
                if (bi + 1 < output_shape) {
                    int32_t nxt = 1 - cur;
                    int32_t nph = (bi + 1) / pooled_width;
                    int32_t npw = (bi + 1) - nph * pooled_width;
                    ps[nxt] = CalcBinParams2Y(batch_idx, nph, npw, roi_bin_grid_w, roi_start_h, roi_start_w,
                        bin_size_h, bin_size_w, grid_h, grid_w, sin_theta, cos_theta, roi_center_h, roi_center_w);
                    if (ps[nxt].copyable) {
                        IssueCopy2Y(nxt, ps[nxt]);
                    }
                }
                const RoiBinParams &pcur = ps[cur];
                int32_t index = output_index + bi;
                Duplicate(OutputValue, (float)0., channels_aligned);
                if (pcur.copyable) {
                    Accumulate2Y(cur, pcur);
                } else if (pcur.pointwise) {
                    PointwiseBin2Y(pcur, batch_idx, index);
                } else if (pcur.multirow) {
                    int32_t cph = bi / pooled_width;
                    int32_t cpw = bi - cph * pooled_width;
                    for (int k = 0; k < 2; k++) {
                        if (pcur.yok[k]) {
                            MergedBinRowInterpolate(batch_idx, k, cph, cpw, roi_bin_grid_w, roi_start_h, roi_start_w,
                                bin_size_h, bin_size_w, grid_h, grid_w, sin_theta, cos_theta, roi_center_h,
                                roi_center_w, index);
                        }
                    }
                }
                if (sampling_ratio == 2) {
                    Muls(OutputValue, OutputValue, static_cast<float>(0.25), channels);
                } else {
                    Div(OutputValue, OutputValue, CountChannel, channels);
                }
                PipeBarrier<PIPE_V>();
                OutputValueBuffer.EnQue<float>(OutputValue);
                SingleRoiCopyOut(index);
                cur = 1 - cur;
            }
        } else {
#endif
        for (int32_t index = output_index; index < (output_index + pooled_height * pooled_width); index++) {
            Duplicate(OutputValue, (float)0., channels_aligned);

            int32_t pw = index / pooled_width;
            int32_t ph = index / pooled_width / pooled_height;
            pw = index - pw * pooled_width;
            ph = (index / pooled_width) - ph * pooled_height;

#if __CCE_AICORE__ == 310
            if (merged_path) {
                for (uint32_t iy = 0; iy < (uint32_t)roi_bin_grid_h; iy++) {
                    MergedBinRowInterpolate(batch_idx, iy, ph, pw, roi_bin_grid_w, roi_start_h, roi_start_w,
                        bin_size_h, bin_size_w, grid_h, grid_w, sin_theta, cos_theta, roi_center_h, roi_center_w,
                        index);
                }
            } else
#endif
            {
                for (uint32_t iy = 0; iy < roi_bin_grid_h; iy++) {
                    const float yy = roi_start_h + ph * bin_size_h + (iy + .5f) * grid_h;
                    for (int ix = 0; ix < roi_bin_grid_w; ix++) {
                        const float xx = roi_start_w + pw * bin_size_w + (ix + .5f) * grid_w;

                        float y = yy * cos_theta - xx * sin_theta + roi_center_h;
                        float x = yy * sin_theta + xx * cos_theta + roi_center_w;

                        bilinear_interpolate(batch_idx, x, y, index);

                        Add(OutputValue, OutputValue, ValueTensor, channels);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            if (sampling_ratio == 2) {
                Muls(OutputValue, OutputValue, static_cast<float>(0.25), channels);
            } else {
                Div(OutputValue, OutputValue, CountChannel, channels);
            }
            PipeBarrier<PIPE_V>();

            if (channels != channels_aligned) {
                Mul(OutputValue, OutputValue, AtomicAddTensor, channels_aligned);
                PipeBarrier<PIPE_V>();

                OutputValueBuffer.EnQue<float>(OutputValue);
                PipeBarrier<PIPE_ALL>();

                SetAtomicAdd<float>();
                SingleRoiCopyOut(index);
                SetAtomicNone();
            } else {
                OutputValueBuffer.EnQue<float>(OutputValue);
                PipeBarrier<PIPE_ALL>();
                SingleRoiCopyOut(index);
            }
        }
#if __CCE_AICORE__ == 310
        }
#endif
    }

#if __CCE_AICORE__ == 310
    __aicore__ inline void MergedBinRowInterpolate(int32_t batch_idx, uint32_t iy, int32_t ph, int32_t pw,
        int32_t grid_w_cnt, float roi_start_h, float roi_start_w, float bin_size_h, float bin_size_w, float grid_h,
        float grid_w, float sin_theta, float cos_theta, float roi_center_h, float roi_center_w, int32_t index) {
        const float yy = roi_start_h + ph * bin_size_h + (iy + .5f) * grid_h;
        float y = yy * cos_theta + roi_center_h;

        if (y < (float)-1.0 || y > (float)input_h) {
            return;
        }
        if (y <= static_cast<float>(0)) {
            y = static_cast<float>(0);
        }
        int32_t y_floor = static_cast<int32_t>(y);
        int32_t y_ceil = y_floor + 1;
        if (y_floor >= input_h - 1) {
            y_ceil = input_h - 1;
            y_floor = y_ceil;
            y = static_cast<float>(y_ceil);
        }
        float ly = y - static_cast<float>(y_floor);
        float hy = static_cast<float>(1) - ly;

        float x_raw_arr[MERGED_SPAN_LIMIT];
        float lx_arr[MERGED_SPAN_LIMIT], hx_arr[MERGED_SPAN_LIMIT];
        int32_t xf_arr[MERGED_SPAN_LIMIT], xc_arr[MERGED_SPAN_LIMIT];
        int32_t min_f = input_w;
        int32_t max_c = -1;
        for (int ix = 0; ix < grid_w_cnt; ix++) {
            const float xx = roi_start_w + pw * bin_size_w + (ix + .5f) * grid_w;
            const float x_raw = yy * sin_theta + xx * cos_theta + roi_center_w;
            x_raw_arr[ix] = x_raw;
            xf_arr[ix] = -1;
            if (x_raw < (float)-1.0 || x_raw > (float)input_w) {
                continue;
            }
            float x = x_raw;
            if (x <= static_cast<float>(0)) {
                x = static_cast<float>(0);
            }
            int32_t x_floor = static_cast<int32_t>(x);
            int32_t x_ceil = x_floor + 1;
            if (x_floor >= (input_w - 1)) {
                x_ceil = input_w - 1;
                x_floor = x_ceil;
                x = static_cast<float>(x_ceil);
            }
            lx_arr[ix] = x - static_cast<float>(x_floor);
            hx_arr[ix] = static_cast<float>(1) - lx_arr[ix];
            xf_arr[ix] = x_floor;
            xc_arr[ix] = x_ceil;
            if (x_floor < min_f) {
                min_f = x_floor;
            }
            if (x_ceil > max_c) {
                max_c = x_ceil;
            }
        }
        if (max_c < min_f) {
            return;
        }
        int32_t span = max_c - min_f + 1;
        if (span > MERGED_SPAN_LIMIT) {
            for (int ix = 0; ix < grid_w_cnt; ix++) {
                bilinear_interpolate(batch_idx, x_raw_arr[ix], y, index);
                Add(OutputValue, OutputValue, ValueTensor, channels);
                PipeBarrier<PIPE_V>();
            }
            return;
        }

        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        int32_t datacopy_idx = channels * (input_w * y_floor + min_f) + pre_idx;
        DataCopyParams copy_params = {(uint16_t)2, (uint16_t)(span * channels / aligned_byte_num),
            (uint16_t)((static_cast<uint16_t>(input_w) - static_cast<uint16_t>(span)) * channels / aligned_byte_num),
            (uint16_t)0};
        DataCopy(FeatureMap, inputGM[static_cast<uint64_t>(datacopy_idx)], copy_params);
        inQueueInput.EnQue<float>(FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();

        const int32_t row1 = span * channels;
        for (int ix = 0; ix < grid_w_cnt; ix++) {
            if (xf_arr[ix] < 0) {
                continue;
            }
            const int32_t o0 = (xf_arr[ix] - min_f) * channels;
            const int32_t o1 = (xc_arr[ix] - min_f) * channels;
            const float w1 = hy * hx_arr[ix];
            const float w2 = hy * lx_arr[ix];
            const float w3 = ly * hx_arr[ix];
            const float w4 = ly * lx_arr[ix];

            Muls(TmpValueTensor, FeatureMap[o0], w1, channels);
            Muls(ValueTensor, FeatureMap[o1], w2, channels);
            PipeBarrier<PIPE_V>();
            Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
            PipeBarrier<PIPE_V>();
            Muls(TmpValueTensor, FeatureMap[row1 + o0], w3, channels);
            PipeBarrier<PIPE_V>();
            Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
            PipeBarrier<PIPE_V>();
            Muls(TmpValueTensor, FeatureMap[row1 + o1], w4, channels);
            PipeBarrier<PIPE_V>();
            Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
            PipeBarrier<PIPE_V>();

            Add(OutputValue, OutputValue, ValueTensor, channels);
            PipeBarrier<PIPE_V>();
        }
        inQueueInput.FreeTensor<float>(FeatureMap);
    }
#endif

    __aicore__ inline void bilinear_interpolate(int32_t batch_idx, float x, float y, int32_t index) {
        // [fix] NaN 安全出界检查（与 grad kernel 同源缺陷，注释见 grad A5 类）：
        // NaN 参与比较恒 false，原写法对 NaN 坐标不拦截，(int)NaN=0 会把
        // (0,0) 附近特征值当作采样结果累入输出。
        if (!(y >= (float)-1.0 && y <= (float)input_h && x >= (float)-1.0 && x <= (float)input_w)) {
            Duplicate(ValueTensor, (float)0., channels_aligned);
            PipeBarrier<PIPE_V>();
        } else {
            if (y <= static_cast<float>(0)) {
                y = static_cast<float>(0);
            }
            if (x <= static_cast<float>(0)) {
                x = static_cast<float>(0);
            }
            int32_t x_floor = static_cast<int32_t>(x);
            int32_t y_floor = static_cast<int32_t>(y);
            int32_t x_ceil = x_floor + 1;
            int32_t y_ceil = y_floor + 1;

            if (x_floor >= (input_w - 1)) {
                x_ceil = input_w - 1;
                x_floor = x_ceil;
                x = static_cast<float>(x_ceil);
            }
            if (y_floor >= input_h - 1) {
                y_ceil = input_h - 1;
                y_floor = y_ceil;
                y = static_cast<float>(y_ceil);
            }

            float lx = x - static_cast<float>(x_floor);
            float ly = y - static_cast<float>(y_floor);
            float hx = static_cast<float>(1) - lx;
            float hy = static_cast<float>(1) - ly;

            if (channels == channels_aligned) {
                if (lx == static_cast<float>(0) && ly == static_cast<float>(0)) {
                    SinglePointInterpolate(batch_idx, x_floor, y_floor);
                } else if (lx == static_cast<float>(0)) {
                    VerticalBilinearInterpolate(batch_idx, hy, ly, x_floor, y_floor);
                } else if (ly == static_cast<float>(0)) {
                    HorizontalBilinearInterpolate(batch_idx, hx, lx, x_floor, y_floor);
                } else {
                    AlignedBilinearInterpolate(batch_idx, hx, hy, lx, ly, x_floor, y_floor, x_ceil, y_ceil);
                }
            } else {
                NonAlignedBilinearInterpolate(batch_idx, hx, hy, lx, ly, x_floor, y_floor, x_ceil, y_ceil);
            }
        }
    }

    __aicore__ void SinglePointInterpolate(int32_t batch_idx, int32_t x, int32_t y) {
        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        int32_t datacopy_idx = channels * (input_w * y + x) + pre_idx;
        NonAlignedSingleFeatureCopyIn(datacopy_idx, channels, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();
        Muls(ValueTensor, FeatureMap, static_cast<float>(1), channels);
        PipeBarrier<PIPE_V>();
        inQueueInput.FreeTensor<float>(FeatureMap);
    }

    __aicore__ void HorizontalBilinearInterpolate(
        int32_t batch_idx, float left_weight, float right_weight, int32_t x_floor, int32_t y) {
        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        int32_t datacopy_idx = channels * (input_w * y + x_floor) + pre_idx;
        DataCopy(FeatureMap, inputGM[static_cast<uint64_t>(datacopy_idx)], channels * 2);
        inQueueInput.EnQue<float>(FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();

        Muls(TmpValueTensor, FeatureMap, left_weight, channels);
        Muls(ValueTensor, FeatureMap[channels], right_weight, channels);
        PipeBarrier<PIPE_V>();
        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_V>();
        inQueueInput.FreeTensor<float>(FeatureMap);
    }

    __aicore__ void VerticalBilinearInterpolate(
        int32_t batch_idx, float top_weight, float bottom_weight, int32_t x, int32_t y_floor) {
        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        int32_t datacopy_idx = channels * (input_w * y_floor + x) + pre_idx;
        DataCopyParams data_copy_params = {(uint16_t)2, (uint16_t)(static_cast<uint16_t>(channels) / aligned_byte_num),
            (uint16_t)((static_cast<uint16_t>(channels) * (static_cast<uint16_t>(input_w) - 1)) / aligned_byte_num),
            (uint16_t)0};
        DataCopy(FeatureMap, inputGM[static_cast<uint64_t>(datacopy_idx)], data_copy_params);
        inQueueInput.EnQue<float>(FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();

        Muls(ValueTensor, FeatureMap, top_weight, channels);
        Muls(TmpValueTensor, FeatureMap[channels], bottom_weight, channels);
        PipeBarrier<PIPE_V>();
        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_V>();
        inQueueInput.FreeTensor<float>(FeatureMap);
    }

    __aicore__ void AlignedBilinearInterpolate(int32_t batch_idx, float hx, float hy, float lx, float ly,
        int32_t x_floor, int32_t y_floor, int32_t x_ceil, int32_t y_ceil) {
        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        int32_t datacopy_idx = channels * (input_w * y_floor + x_floor) + pre_idx;
        AlignedSingleFeatureCopyIn(datacopy_idx, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();

        float weight_p1 = hy * hx;
        float weight_p2 = hy * lx;
        float weight_p3 = ly * hx;
        float weight_p4 = ly * lx;

        Muls(TmpValueTensor, FeatureMap, weight_p1, channels);
        Muls(ValueTensor, FeatureMap[channels], weight_p2, channels);
        PipeBarrier<PIPE_V>();

        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_V>();

        Muls(TmpValueTensor, FeatureMap[channels * 2], weight_p3, channels);
        PipeBarrier<PIPE_V>();

        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_V>();

        Muls(TmpValueTensor, FeatureMap[channels * 3], weight_p4, channels);
        PipeBarrier<PIPE_V>();

        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_V>();
        inQueueInput.FreeTensor<float>(FeatureMap);
    }

    __aicore__ void NonAlignedBilinearInterpolate(int32_t batch_idx, float hx, float hy, float lx, float ly,
        int32_t x_floor, int32_t y_floor, int32_t x_ceil, int32_t y_ceil) {
        LocalTensor<float> FeatureMap = inQueueInput.AllocTensor<float>();
        int32_t pre_idx = channels * (batch_idx * input_h * input_w);
        float weight = hy * hx;
        int32_t datacopy_idx = channels * (input_w * y_floor + x_floor) + pre_idx;
        NonAlignedSingleFeatureCopyIn(datacopy_idx, channels, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();
        Muls(TmpValueTensor, FeatureMap, weight, channels);
        PipeBarrier<PIPE_ALL>();

        weight = hy * lx;
        datacopy_idx = channels * (input_w * y_floor + x_ceil) + pre_idx;
        NonAlignedSingleFeatureCopyIn(datacopy_idx, channels, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();
        Muls(ValueTensor, FeatureMap, weight, channels);
        PipeBarrier<PIPE_ALL>();

        weight = ly * hx;
        datacopy_idx = channels * (input_w * y_ceil + x_floor) + pre_idx;
        NonAlignedSingleFeatureCopyIn(datacopy_idx, channels, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();
        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_ALL>();
        Muls(TmpValueTensor, FeatureMap, weight, channels);
        PipeBarrier<PIPE_ALL>();

        weight = ly * lx;
        datacopy_idx = channels * (input_w * y_ceil + x_ceil) + pre_idx;
        NonAlignedSingleFeatureCopyIn(datacopy_idx, channels, FeatureMap);
        FeatureMap = inQueueInput.DeQue<float>();
        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_ALL>();
        Muls(TmpValueTensor, FeatureMap, weight, channels);
        PipeBarrier<PIPE_ALL>();
        Add(ValueTensor, ValueTensor, TmpValueTensor, channels);
        PipeBarrier<PIPE_ALL>();
        inQueueInput.FreeTensor<float>(FeatureMap);
    }

    __aicore__ void AlignedSingleFeatureCopyIn(int32_t datacopy_idx, LocalTensor<float> FeatureMap) {
        DataCopyParams DataCopyParam = {(uint16_t)2, (uint16_t)(static_cast<uint16_t>(channels) * 2 / aligned_byte_num),
            (uint16_t)((static_cast<uint16_t>(channels) * (static_cast<uint16_t>(input_w) - 2)) / aligned_byte_num),
            (uint16_t)0};

        DataCopy(FeatureMap, inputGM[static_cast<uint64_t>(datacopy_idx)], DataCopyParam);
        inQueueInput.EnQue<float>(FeatureMap);
    }

    __aicore__ void NonAlignedSingleFeatureCopyIn(
        int32_t datacopy_idx, int32_t datacopy_len, LocalTensor<float> FeatureMap) {
        DataCopyParams copy_params = {
            static_cast<uint16_t>(1), static_cast<uint16_t>(datacopy_len * sizeof(float)), 0, 0};
        DataCopyPadParams pad_params = {true, 0, static_cast<uint8_t>(channels_aligned - datacopy_len), 0};
        DataCopyPad(FeatureMap, inputGM[static_cast<uint64_t>(datacopy_idx)], copy_params, pad_params);
        inQueueInput.EnQue<float>(FeatureMap);
    }

    __aicore__ inline void SingleRoiCopyOut(int32_t index) {
        OutputValue = OutputValueBuffer.DeQue<float>();
#if __CCE_AICORE__ == 310
        // A5：仅 MTE3 屏障（V4c 流水下 PIPE_ALL 屏障会引入跨管线过度同步）
        PipeBarrier<PIPE_MTE3>();
#else
        PipeBarrier<PIPE_ALL>();
#endif
        DataCopy(outputGM[static_cast<uint64_t>(index) * channels], OutputValue, channels_aligned);
#if __CCE_AICORE__ == 310
        PipeBarrier<PIPE_MTE3>();
#else
        PipeBarrier<PIPE_ALL>();
#endif
    }

  private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> RoisQueueBatchIdx, RoisQueueCenterX, RoisQueueCenterY, RoisQueueHeight,
        RoisQueueWidth, RoisQueueTheta;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECOUT, BUFFER_NUM> CountChannelBuffer, OutputValueBuffer;
    TQue<QuePosition::VECCALC, BUFFER_NUM> PwBuffer, PhBuffer, WeightBuffer, TmpValueBuffer, AtomicAddBuffer;
    TQue<QuePosition::VECCALC, BUFFER_NUM> BinSizeHBuffer, BinSizeWBuffer, BinGridSizeHBuffer, BinGridSizeWBuffer,
        GridHBuffer, GridWBuffer, GridSizeHBuffer, SinThetaBuffer, CosThetaBuffer, RoiStartHBuffer, RoiStartWBuffer,
        CountTensorBuffer, GridMulBuffer;
    TBuf<TPosition::VECCALC> ValueBuffer;
#if __CCE_AICORE__ == 310
    TBuf<TPosition::VECCALC> fmBuf[2];
    TEventID mEv[2], vEv[2];
#endif

    GlobalTensor<DTYPE_INPUT> inputGM;
    GlobalTensor<DTYPE_ROIS> roisGM;
    GlobalTensor<DTYPE_OUTPUT> outputGM;

    LocalTensor<float> Ph, Pw, BinSizeH, BinSizeW, RoiBinGridH, RoiBinGridW, GridHTensor, GridWTensor, RoiSinTheta,
        RoiCosTheta, RoiStartH, RoiStartW, CountTensor, GridMulTensor;
    LocalTensor<float> RoiOutput, OutputValue, CountChannel;
    LocalTensor<float> WeightTensor, ValueTensor, TmpValueTensor, AtomicAddTensor;

    bool aligned, clockwise;
    uint32_t blockDim, tileNum, batch_size, channels, channels_aligned, input_h, input_w, rois_num_aligned, tail_num,
        total_rois_num;
    uint32_t rois_num_per_core, rois_num_per_loop, rois_num_per_loop_limit, loopCount;
    uint32_t rois_num_per_Lcore, rois_num_per_Score, Lcore_num, Score_num, input_buffer_size;
    int32_t sampling_ratio, pooled_height, pooled_width, output_shape;
    float spatial_scale, offset_scalar;
    uint64_t ub_total_size, blockIndex;
};

extern "C" __global__ __aicore__ void npu_roi_align_rotated(
    GM_ADDR input, GM_ADDR rois, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    NpuRoiAlignRotated op;
    op.Init(input, rois, output, &tiling_data);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
