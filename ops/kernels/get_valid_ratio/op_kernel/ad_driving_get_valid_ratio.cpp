/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
    // UB 输出缓冲：一次 MTE3 搬写最多承载的 float 数（8 的倍数，32B 对齐）
    constexpr uint32_t OUT_CHUNK_FLOATS = 8192;
    // mask 中 1.0(True) 表示 padded/invalid
    constexpr float kInvalidValue = 1.0f;
}

class GetValidRatioKernel {
public:
    __aicore__ inline GetValidRatioKernel() = default;

    __aicore__ inline void Init(GM_ADDR mask, GM_ADDR validRatio,
        const GetValidRatioTilingData &tiling, TPipe *pipe)
    {
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask));
        ratioGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(validRatio));
        batchSize_ = tiling.batchSize;
        height_ = tiling.height;
        width_ = tiling.width;

        pipe_ = pipe;
        pipe_->InitBuffer(outBuf_, OUT_CHUNK_FLOATS * sizeof(float));
        outLocal_ = outBuf_.Get<float>();
    }

    __aicore__ inline void Process()
    {
        const float ratioW = static_cast<float>(width_);
        const float ratioH = static_cast<float>(height_);

        uint32_t filled = 0;
        uint64_t outOffset = 0;

        // 单 block 顺序处理所有 batch：每次把若干行结果攒进 UB，
        // 再统一经 MTE3 向量搬写（DataCopyPad + WaitFlag）落 GM，
        // 保证输出每一行都能确定性写盘（不使用多核 scalar SetValue）。
        for (uint32_t b = 0; b < batchSize_; ++b) {
            const uint64_t planeBase = static_cast<uint64_t>(b) * height_ * width_;

            // valid_ratio_w: 1.0 - mask[b, 0, :]，首行连续
            float cntW = 0.0f;
            for (uint32_t w = 0; w < width_; ++w) {
                cntW += kInvalidValue - maskGm_.GetValue(planeBase + w);
            }
            // valid_ratio_h: 1.0 - mask[b, :, 0]，首列按 W 跳步
            float cntH = 0.0f;
            for (uint32_t h = 0; h < height_; ++h) {
                cntH += kInvalidValue -
                    maskGm_.GetValue(planeBase + static_cast<uint64_t>(h) * width_);
            }

            if (filled + 2 > OUT_CHUNK_FLOATS) {
                DataCopyPad(ratioGm_[outOffset], outLocal_,
                            {1, static_cast<uint16_t>(filled * sizeof(float)), 0, 0});
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                outOffset += filled;
                filled = 0;
            }
            outLocal_.SetValue(filled, cntW / ratioW);
            outLocal_.SetValue(filled + 1, cntH / ratioH);
            filled += 2;
        }
        if (filled > 0) {
            DataCopyPad(ratioGm_[outOffset], outLocal_,
                        {1, static_cast<uint16_t>(filled * sizeof(float)), 0, 0});
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }

private:
    GlobalTensor<float> maskGm_;
    GlobalTensor<float> ratioGm_;

    TPipe *pipe_;
    TBuf<TPosition::VECCALC> outBuf_;
    LocalTensor<float> outLocal_;

    uint32_t batchSize_;
    uint32_t height_;
    uint32_t width_;
};

extern "C" __global__ __aicore__ void ad_driving_get_valid_ratio(
    GM_ADDR mask, GM_ADDR valid_ratio, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    GetValidRatioKernel op;
    op.Init(mask, valid_ratio, tiling_data, &pipe);
    op.Process();
}
