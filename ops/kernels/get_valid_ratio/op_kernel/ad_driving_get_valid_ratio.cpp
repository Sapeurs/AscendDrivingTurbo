/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * GetValidRatio：BEVFusion padding-mask 有效比例算子。
 *   mask        : (B, H, W) float32, 0.0 = valid, 1.0 = invalid/padded
 *   valid_ratio : (B, 2)     float32, [valid_ratio_w, valid_ratio_h]
 *
 * 优化说明（profiling 驱动，对标 aiv_scalar ~99% / Block Num=1 的瓶颈）：
 *   ① 多核按 batch 切分：GetBlockIdx 分区，各核写 (B,2) 中互不相交的连续段
 *      （结果先攒本核 UB 后经 DataCopyPad/MTE3 整块落盘，区间不相交 → 无竞争、确定性）；
 *   ② 首行归约向量化：DataCopyPad 整行载入 UB → Muls/Adds 求 (1-mask)
 *      → ReduceSum(count=W) 整行求和，消除每 batch W 次标量 GM 读；
 *   ③ 首列归约向量化：先 2D DataCopyPad 一次载入每行前 8 列（blockLen=32B、
 *      srcStride=(W-8)*4，[H,8] 连续驻留 UB）→ GatherMask mod-8 位图抽出第 0 列
 *      连续 [H] → Muls/Adds + ReduceSum(count=H) 整列求和。
 *      ⛔ 不走「blockLen=4B 的 2D 跨步列载入」：本栈 Ascend910_9382/CANN 9.0.0 系
 *      子-32B block 的 2D srcStride 不生效（每 lane 收 block0），见 delta2bbox.cpp
 *      LoadRows4 / query_and_group.cpp R2-F1 取证（faults.md F1）。因此列提取必须
 *      用 ≥32B blockLen 的整行段载入 + V 管线 GatherMask 解交织（仓内上板先例
 *      delta2bbox mod-4 / query_and_group mod-3 / dot_prod_with_idx_grad）。
 *   ④ 小 W（<8，无法整 32B block 载入前 8 列）或小 H（<8）回退标量列归约。
 *
 * 数值逐位一致：mask 为 0/1 float，(1-mask) ∈ {0,1}，求和为精确整数浮点，
 * 向量树归约与标量顺序求和结果完全相同（W,H << 2^24 无舍入）；除以 W/H 为
 * 相同 IEEE-754 fp32 除法，与 PyTorch 参考 `get_valid_ratio_ref` 逐位一致。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
    // mask 中 1.0(True) 表示 padded/invalid
    constexpr float kInvalidValue = 1.0f;
    // ReduceSum 目标缓冲（fp32，32B 对齐，结果在 dst[0]）
    constexpr uint32_t REDUCE_DST_FLOATS = 8;
    // ReduceSum 中间缓冲（count <= 4*64 时未用，但接口要求有效且 910b 路径需 >= 2 float）
    constexpr uint32_t REDUCE_TMP_FLOATS = 64;
    // 首列向量化：每行载入的前几列（32B 对齐的 blockLen 下限 = 8 float）
    constexpr uint32_t COL_BLOCK_FLOATS = 8;
    // GatherMask mod-8 位图：0x01010101 = bit {0,8,16,24} 置位，每 64-float 读窗
    // 恰选 8 个（第 0 列），dst 每窗推进 8 float = 32B 恒对齐（OD-120 规避）。
    constexpr uint32_t COL_MASK_PATTERN = 0x01010101u;
    // GatherMask 位图槽数（2 word 满窗位图 + 余量，32B 对齐）
    constexpr uint32_t COL_MASK_WORDS = 8;
    // DataCopyExtParams.blockCount 为 uint16_t，2D 列载入的 blockCount=H 上限
    constexpr uint32_t MAX_COL_ROWS = 4095;
}

class GetValidRatioKernel {
public:
    __aicore__ inline GetValidRatioKernel() = default;

    __aicore__ inline void Init(GM_ADDR mask, GM_ADDR validRatio,
        const GetValidRatioTilingData &tiling, TPipe *pipe)
    {
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask));
        ratioGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(validRatio));
        height_ = tiling.height;
        width_ = tiling.width;
        usedCoreNum_ = tiling.usedCoreNum;
        blockBatch_ = tiling.blockBatch;
        lastBatch_ = tiling.lastBatch;

        pipe_ = pipe;

        // batch 分区：每个核负责 [batchStart_, batchEnd_) 连续段，区间互不相交。
        const uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            batchStart_ = 0;
            batchEnd_ = 0;
            return;
        }
        if (coreIdx < usedCoreNum_ - 1) {
            batchStart_ = coreIdx * blockBatch_;
            batchEnd_ = batchStart_ + blockBatch_;
        } else {
            batchStart_ = (usedCoreNum_ - 1) * blockBatch_;
            batchEnd_ = batchStart_ + lastBatch_;
        }

        // 首行 UB 缓冲：按 64 float（256B，fp32 单次全向量宽度）向上对齐，
        // 保证 ReduceSum 内部 LoadAlign 不会越界读 UB。
        rowFloats_ = (width_ + 63u) / 64u * 64u;
        if (rowFloats_ < 64u) {
            rowFloats_ = 64u;
        }
        // 向量计算长度：Muls/Adds 需 32B（8 float）对齐。
        wpad_ = (width_ + 7u) / 8u * 8u;
        // 输出 UB 缓冲：本核负责 (batchEnd_-batchStart_) 行 × 2 float，按 8 float（32B）向上
        // 对齐，避免 DataCopyPad 的 MTE3 按 32B 整块读源时越界读 UB。
        outFloats_ = (batchEnd_ - batchStart_) * 2;
        outFloats_ = (outFloats_ + 7u) / 8u * 8u;
        if (outFloats_ < 8u) {
            outFloats_ = 8u;
        }

        // 首列向量化条件：W>=8（每行可整 32B block 载入前 8 列，避免跨行/越界读）且
        // H>=8（ReduceSum count 下限 + 满窗 GatherMask 恒 8 选中）且 H<=4095（blockCount 上限）。
        colVec_ = (width_ >= COL_BLOCK_FLOATS) && (height_ >= COL_BLOCK_FLOATS) &&
                  (height_ <= MAX_COL_ROWS);
        // 列 tile 行数向上对齐到 8：保证 GatherMask 每 64-float 读窗恒满窗（8 选中，32B 对齐），
        // 且 hpad_*8 为 64 的倍数 → 无尾窗。Muls/Adds 以 count=hpad_（32B 对齐）计算。
        hpad_ = (height_ + 7u) / 8u * 8u;
        // 列汇聚缓冲（colLocal_）按 64 float 对齐：ReduceSum/Muls/Adds 内部 256B(64-float) 对齐
        // 装载会读满 align64(count)，count=H 掩码排除 [H, colPad64_) 的未初始化尾（同首行 rowFloats_
        // 的 64-float 对齐语义，见 batchnorm_relu BNR_TILE_ALIGN=64「ReduceSum/向量对齐」）。
        colPad64_ = (height_ + 63u) / 64u * 64u;

        pipe_->InitBuffer(rowBuf_, rowFloats_ * sizeof(float));
        pipe_->InitBuffer(reduceTmpBuf_, REDUCE_TMP_FLOATS * sizeof(float));
        pipe_->InitBuffer(reduceDstBuf_, REDUCE_DST_FLOATS * sizeof(float));
        pipe_->InitBuffer(outBuf_, outFloats_ * sizeof(float));
        rowLocal_ = rowBuf_.Get<float>();
        reduceTmp_ = reduceTmpBuf_.Get<float>();
        reduceDst_ = reduceDstBuf_.Get<float>();
        outLocal_ = outBuf_.Get<float>();

        if (colVec_) {
            // 列源 tile [hpad_, 8]（hpad_*8 为 64 的倍数，GatherMask 64-float 读窗恰好覆盖，
            // 无越界读）；+8 float 安全余量。列汇聚 dst [colPad64_]（64-float 对齐，供 ReduceSum
            // 整载）与 GatherMask 位图各独立缓冲。
            pipe_->InitBuffer(colSrcBuf_, (hpad_ * COL_BLOCK_FLOATS + 8) * sizeof(float));
            pipe_->InitBuffer(colBuf_, colPad64_ * sizeof(float));
            pipe_->InitBuffer(colMaskBuf_, COL_MASK_WORDS * sizeof(uint32_t));
            colSrc_ = colSrcBuf_.Get<float>();
            colLocal_ = colBuf_.Get<float>();

            // 核级一次构造 GatherMask mod-8 位图（2 word 均为 0x01010101）；
            // S(SetValue)→V(GatherMask 读 pattern) 可见性靠尾部 PipeBarrier 收尾
            // （先例 delta2bbox.cpp Init / query_and_group.cpp BuildGatherMasks）。
            LocalTensor<uint32_t> colMask = colMaskBuf_.Get<uint32_t>();
            colMask.SetValue(0, COL_MASK_PATTERN);
            colMask.SetValue(1, COL_MASK_PATTERN);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process()
    {
        if (batchEnd_ <= batchStart_) {
            return;
        }
        // [A3兼容] A3(dav_c220) 禁止 uint32->float 直接强转，须先经 int32。
        const float ratioW = static_cast<float>(static_cast<int32_t>(width_));
        const float ratioH = static_cast<float>(static_cast<int32_t>(height_));

        uint32_t filled = 0;
        for (uint32_t b = batchStart_; b < batchEnd_; ++b) {
            const uint64_t planeBase = static_cast<uint64_t>(b) * height_ * width_;

            // valid_ratio_w = sum_w (1 - mask[b,0,w]) / W —— 首行向量化归约。
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(width_ * sizeof(float));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            copyParams.rsv = 0;
            DataCopyPadExtParams<float> padParams;
            padParams.isPad = true;
            padParams.leftPadding = 0;
            padParams.rightPadding = 0;
            padParams.paddingValue = 0.0f;
            DataCopyPad(rowLocal_, maskGm_[planeBase], copyParams, padParams);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            // rowLocal_[0,W) = 1 - mask；[W, wpad) 为填充 0 变换出的 1，由 ReduceSum 掩码排除。
            Muls(rowLocal_, rowLocal_, -1.0f, wpad_);
            Adds(rowLocal_, rowLocal_, 1.0f, wpad_);
            ReduceSum<float>(reduceDst_, rowLocal_, reduceTmp_,
                             static_cast<int32_t>(width_));
            // V→S 同步：350 计数式内部已同步，但 910b 尾块组合路径无尾随 V→S 同步，
            // 显式加一次保证 dst[0] 可被标量读、且 V 管线已排空（下一轮 MTE2 可安全覆写 rowLocal_）。
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            const float cntW = reduceDst_.GetValue(0);

            // valid_ratio_h = sum_h (1 - mask[b,h,0]) / H —— 首列向量化归约。
            float cntH = 0.0f;
            if (colVec_) {
                cntH = ReduceFirstColumn(planeBase);
            } else {
                // 小 W/H 回退：跨行 stride=W 的标量归约（H<8 或 W<8，迭代极短）。
                for (uint32_t h = 0; h < height_; ++h) {
                    cntH += kInvalidValue -
                        maskGm_.GetValue(planeBase + static_cast<uint64_t>(h) * width_);
                }
            }

            // 结果先攒入本核 UB 输出缓冲（S 标量写 UB，安全），最后统一 MTE3 落盘。
            outLocal_.SetValue(filled, cntW / ratioW);
            outLocal_.SetValue(filled + 1, cntH / ratioH);
            filled += 2;
        }
        // S(SetValue 写 outLocal_) -> MTE3(DataCopyPad 读 outLocal_)：定向同步后整块落盘。
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(ratioGm_[static_cast<uint64_t>(batchStart_) * 2], outLocal_,
                    DataCopyExtParams{1, static_cast<uint32_t>(filled * sizeof(float)), 0, 0, 0});
    }

private:
    // 首列归约：2D 载入每行前 8 列 → GatherMask mod-8 抽第 0 列 → (1-mask) → 整列求和。
    __aicore__ inline float ReduceFirstColumn(uint64_t planeBase)
    {
        // 2D DataCopyPad：blockCount=H、blockLen=32B（8 float）、srcStride=(W-8)*4、
        // dstStride=0 → [H,8] 连续驻留 colSrc_。blockLen>=32B，非子-32B 跨步（F1 不触发）。
        DataCopyExtParams colParams;
        colParams.blockCount = static_cast<uint16_t>(height_);
        colParams.blockLen = COL_BLOCK_FLOATS * sizeof(float);
        colParams.srcStride = (width_ - COL_BLOCK_FLOATS) * sizeof(float);
        colParams.dstStride = 0;
        colParams.rsv = 0;
        DataCopyPadExtParams<float> colPad;
        colPad.isPad = false;
        colPad.leftPadding = 0;
        colPad.rightPadding = 0;
        colPad.paddingValue = 0.0f;
        DataCopyPad(colSrc_, maskGm_[planeBase], colParams, colPad);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        // GatherMask mod-8：每 64-float 读窗（8 行）选 8 个（第 0 列）→ 连续 [hpad_]。
        // 单 rep GatherMaskParams(1,1,8,0)（delta2bbox / query_and_group 上板实证形态），
        // dst 逐窗推进 8 float = 32B 恒对齐；hpad_*8 为 64 的倍数 → 全满窗，无尾窗。
        const uint32_t colTotal = hpad_ * COL_BLOCK_FLOATS;
        LocalTensor<uint32_t> colMask = colMaskBuf_.Get<uint32_t>();
        uint64_t rsvdCnt = 0;
        uint32_t dstOff = 0;
        for (uint32_t w = 0; w * 64 < colTotal; w++) {
            GatherMask(colLocal_[dstOff], colSrc_[w * 64], colMask[0],
                       false, 0, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
            dstOff += static_cast<uint32_t>(rsvdCnt);
        }

        // colLocal_[0,H) = (1-mask)；[H,hpad_) 为 padding 行垃圾（由 ReduceSum count=H 排除，
        // 不参与求和）。Muls/Adds 全 V 管线，程序序保证 gather→muls→adds→reduce RAW。
        Muls(colLocal_, colLocal_, -1.0f, hpad_);
        Adds(colLocal_, colLocal_, 1.0f, hpad_);
        ReduceSum<float>(reduceDst_, colLocal_, reduceTmp_,
                         static_cast<int32_t>(height_));
        // V→S 同步：保证 dst[0] 可被标量读，且 V 已排空（下一轮 MTE2 可安全覆写 colSrc_）。
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        return reduceDst_.GetValue(0);
    }

    GlobalTensor<float> maskGm_;
    GlobalTensor<float> ratioGm_;

    TPipe *pipe_;
    TBuf<TPosition::VECCALC> rowBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> reduceDstBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> colSrcBuf_;
    TBuf<TPosition::VECCALC> colBuf_;
    TBuf<TPosition::VECCALC> colMaskBuf_;
    LocalTensor<float> rowLocal_;
    LocalTensor<float> reduceTmp_;
    LocalTensor<float> reduceDst_;
    LocalTensor<float> outLocal_;
    LocalTensor<float> colSrc_;
    LocalTensor<float> colLocal_;

    uint32_t height_;
    uint32_t width_;
    uint32_t usedCoreNum_;
    uint32_t blockBatch_;
    uint32_t lastBatch_;
    uint32_t rowFloats_;
    uint32_t wpad_;
    uint32_t outFloats_;
    uint32_t hpad_;
    uint32_t colPad64_;
    uint32_t batchStart_;
    uint32_t batchEnd_;
    bool colVec_;
};

extern "C" __global__ __aicore__ void ad_driving_get_valid_ratio(
    GM_ADDR mask, GM_ADDR valid_ratio, GM_ADDR workspace, GM_ADDR tiling)
{
    // [A3兼容] 910B(dav_c220) 必须声明 AIV_ONLY，否则多核 block 会落到 AIC(cube) 核，
    // 向量归约/搬移不生效，对应 batch 行输出保持 0（现场 5/7 行为零的根因）。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    GetValidRatioKernel op;
    op.Init(mask, valid_ratio, tiling_data, &pipe);
    op.Process();
}
