/*

Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
*/

#ifndef BOXES_OVERLAP_BEV_V1_BASE_H
#define BOXES_OVERLAP_BEV_V1_BASE_H

#include <type_traits>
#include "kernel_operator.h"
using namespace AscendC;

struct BoxData {
    LocalTensor<float> x;
    LocalTensor<float> y;
    LocalTensor<float> w;
    LocalTensor<float> h;
    LocalTensor<float> r;
    LocalTensor<float> xCorners;
    LocalTensor<float> yCorners;
    LocalTensor<float> sin;
    LocalTensor<float> cos;
};

struct PointsInBoxData {
    LocalTensor<float> mask;
    LocalTensor<float> x;
    LocalTensor<float> y;
    LocalTensor<float> w;
    LocalTensor<float> h;
    LocalTensor<float> xPointsRotated;
    LocalTensor<float> yPointsRotated;
    LocalTensor<float> sin;
    LocalTensor<float> cos;
};

struct PointPair {
    LocalTensor<float> x1;
    LocalTensor<float> y1;
    LocalTensor<float> x2;
    LocalTensor<float> y2;
};

constexpr uint32_t INT32_BYTE_SIZE = 4;
constexpr uint32_t TASK_SIZE = 7;
constexpr uint32_t PATTERN8_0 = 16843009;
constexpr uint32_t PATTERN8_1 = 33686018;
constexpr uint32_t PATTERN8_3 = 134744072;
constexpr uint32_t PATTERN8_4 = 269488144;
constexpr uint32_t PATTERN8_6 = 1077952576;

constexpr float EPS = 1e-8;

constexpr uint8_t PATTERN4_0 = 3;
constexpr uint8_t PATTERN4_1 = 4;
constexpr uint8_t PATTERN4_2 = 5;
constexpr uint8_t PATTERN4_3 = 6;

constexpr int32_t MODE_FLAG_OVERLAP = 0;
constexpr int32_t MODE_FLAG_IOU = 1;

constexpr uint32_t BOX_BUFFER_MULTI = 8;
constexpr uint32_t CORNERS_BUFFER_MULTI = 2;
constexpr uint32_t TMP_BUFFER_SIZE = 156;
constexpr uint32_t PATTERN_COUNT = 5;
constexpr uint32_t PATTERN_SIZE = 64;
constexpr uint32_t PATTERN_SIZE2 = 128;
constexpr uint32_t PATTERN_SIZE3 = 192;
constexpr uint32_t PATTERN_SIZE4 = 256;
constexpr uint32_t CORNERS_DIM = 4;
constexpr uint32_t GATHER_BUFFER_SIZE = 64;
constexpr uint32_t OFFSET_BUFFER_SIZE = 16;
constexpr uint32_t BOX_CORNERS_OFFSET = 4;
constexpr uint32_t Y_CORNERS_OFFSET = 32;
constexpr uint32_t Y_CORNERS2_OFFSET = 36;
constexpr uint32_t BOX_PARSED_OFFSET = 20;
constexpr uint32_t SIN_COS_OFFSET = 40;
constexpr uint32_t COS1_OFFSET = 44;
constexpr uint32_t SIN2_OFFSET = 48;
constexpr uint32_t COS2_OFFSET = 52;
constexpr uint32_t TMP_LOCAL1_OFFSET = 56;
constexpr uint32_t TMP_LOCAL2_OFFSET = 60;
constexpr uint32_t TMP_LOCAL3_OFFSET = 64;
constexpr uint32_t TMP_LOCAL4_OFFSET = 68;
constexpr uint32_t TMP_LOCAL5_OFFSET = 72;
constexpr uint32_t TMP_LOCAL6_OFFSET = 76;
constexpr uint32_t GATHER_OFFSET3_OFFSET = 32;
constexpr uint32_t GATHER_OFFSET4_OFFSET = 48;
constexpr uint32_t POINTS_DIM = 4;
constexpr uint32_t CORNERS_MASK_OFFSET = 4;
constexpr uint32_t INTERSECTION_MASK_OFFSET = 8;
constexpr uint32_t Y_INTERSECTION_OFFSET = 40;
constexpr uint32_t Y_VERTICES_OFFSET = 32;
constexpr uint32_t REPEAT_DIM = 8;
constexpr uint32_t COPY_SIZE = 64;
constexpr uint32_t SCATTER_OFFSET2_MULTI = 4;
constexpr uint32_t SCATTER_OFFSET2_ADD = 12;
constexpr uint32_t SCATTER_J_START = 8;
constexpr uint32_t SCATTER_J_COUNT = 16;
constexpr uint32_t OFFSET_MULTI = 4;
constexpr uint32_t OFFSET_ADD = 4;
constexpr uint32_t OFFSET_INCREMENT = 32;
constexpr uint32_t VERTICES_REDUCE_COUNT = 24;
constexpr uint32_t INDICES_PER_BOX = 16;
constexpr uint32_t AREA_COMPUTE_COUNT = 32;
constexpr uint32_t AREA_REDUCE_COUNT = 12;
constexpr float AREA_SCALE = 0.5f;
constexpr uint32_t CORNERS_PER_BOX = 2;
constexpr uint32_t POINTS_PER_BOX = 4;
constexpr float HALF_SCALE = 0.5f;
constexpr uint32_t MUL_FACTOR_4 = 4;
constexpr uint32_t MUL_FACTOR_8 = 8;
constexpr uint32_t MUL_FACTOR_12 = 12;
constexpr uint32_t MUL_FACTOR_16 = 16;
constexpr uint32_t MUL_FACTOR_20 = 20;
constexpr uint32_t MUL_FACTOR_24 = 24;
constexpr uint32_t MUL_FACTOR_28 = 28;
constexpr uint32_t MUL_FACTOR_32 = 32;
constexpr uint32_t MUL_FACTOR_36 = 36;
constexpr uint32_t MUL_FACTOR_40 = 40;
constexpr uint32_t MUL_FACTOR_44 = 44;
constexpr uint32_t MUL_FACTOR_48 = 48;
constexpr uint32_t MUL_FACTOR_52 = 52;
constexpr uint32_t MUL_FACTOR_56 = 56;
constexpr uint32_t MUL_FACTOR_60 = 60;
constexpr uint32_t MUL_FACTOR_64 = 64;
constexpr uint32_t MUL_FACTOR_68 = 68;
constexpr uint32_t MUL_FACTOR_72 = 72;
constexpr uint32_t MUL_FACTOR_76 = 76;
constexpr uint32_t MUL_FACTOR_80 = 80;
constexpr uint32_t MUL_FACTOR_84 = 84;
constexpr uint32_t MUL_FACTOR_88 = 88;

constexpr uint32_t CORNER_IDX_0 = 0;
constexpr uint32_t CORNER_IDX_1 = 1;
constexpr uint32_t CORNER_IDX_2 = 2;
constexpr uint32_t CORNER_IDX_3 = 3;
constexpr uint32_t CORNER_IDX_4 = 4;
constexpr uint32_t CORNER_IDX_5 = 5;
constexpr uint32_t CORNER_IDX_6 = 6;
constexpr uint32_t CORNER_IDX_7 = 7;
constexpr uint32_t BROADCAST_DIM = 2;
constexpr float CORNER_VAL_POS_HALF = 0.5f;
constexpr float CORNER_VAL_NEG_HALF = -0.5f;

template <typename Derived>
class KernelBoxesOverlapBevV1Base {
public:
    __aicore__ inline KernelBoxesOverlapBevV1Base() {}

    __aicore__ inline void Init(
        TPipe* pipe, GM_ADDR boxes_a, GM_ADDR boxes_b, GM_ADDR res, const AdBoxesOverlapBevV1TilingData* tiling)
    {
        pipe_ = pipe;
        blkIdx = GetBlockIdx();
        InitTiling(tiling);
        InitGlobal(boxes_a, boxes_b, res);
        InitUB();
        InitConstLocal();
        InitEvent();
    }

    __aicore__ inline void InitTiling(const AdBoxesOverlapBevV1TilingData* tiling)
    {
        m = tiling->M;
        n = tiling->N;
        totalCoreCount_ = tiling->totalCoreCount;
        tileCountN = tiling->tileCountN;
        tileCountM = tiling->tileCountM;
        tileN = tiling->tileN;
        modeFlag_ = tiling->modeFlag;
        margin_ = tiling->margin;

        tileNAligned_ = Ceil(tileN, TASK_SIZE_ALIGNED) * TASK_SIZE_ALIGNED;
        tileTaskCount = 1 * tileN;
        tileTaskCountAligned = Ceil(tileTaskCount, TASK_SIZE_ALIGNED) * TASK_SIZE_ALIGNED;
        fourTileTaskCount_ = FACTOR_4 * tileTaskCount;
        fourTileTaskCountAligned_ = Ceil(fourTileTaskCount_, TASK_SIZE_ALIGNED) * TASK_SIZE_ALIGNED;
    }

    __aicore__ inline void InitGlobal(GM_ADDR boxes_a, GM_ADDR boxes_b, GM_ADDR res)
    {
        this->box1Gm_.SetGlobalBuffer((__gm__ float*)boxes_a);
        this->box2Gm_.SetGlobalBuffer((__gm__ float*)boxes_b);
        this->outputGm_.SetGlobalBuffer((__gm__ float*)res);
    }

    __aicore__ inline void InitEvent()
    {
        eventMTE2V_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        eventVMTE3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_->InitBuffer(box1Buf_, BOX_BUFFER_MULTI * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(box2Buf_, BOX_BUFFER_MULTI * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(numValidBuf_, tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(
            cornersBuf_, CORNERS_BUFFER_MULTI * VERTICES_ALIGNED * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(maskBuf_, VERTICES_ALIGNED * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(boxAreaBuf_, CORNERS_BUFFER_MULTI * tileTaskCountAligned * FLOAT_BYTE_SIZE);

        pipe_->InitBuffer(tmpBuf_, TMP_BUFFER_SIZE * tileTaskCountAligned * FLOAT_BYTE_SIZE);

        pipe_->InitBuffer(sortIdxBuf_, VERTICES_ALIGNED * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(patternBuf_, PATTERN_COUNT * PATTERN_SIZE * INT32_BYTE_SIZE);
        pipe_->InitBuffer(
            constCornersBuf_, CORNERS_BUFFER_MULTI * CORNERS_DIM * tileTaskCountAligned * FLOAT_BYTE_SIZE);
        pipe_->InitBuffer(gatherBuf_, GATHER_BUFFER_SIZE * tileTaskCountAligned * INT32_BYTE_SIZE);
        pipe_->InitBuffer(offsetBuf_, OFFSET_BUFFER_SIZE * tileTaskCountAligned * INT32_BYTE_SIZE);

        pipe_->InitBuffer(outputBuf_, tileTaskCountAligned * FLOAT_BYTE_SIZE);
        box1Local_ = box1Buf_.Get<float>();
        box2Local_ = box2Buf_.Get<float>();
        patternLocal_ = patternBuf_.Get<uint32_t>();
        xCorners1Local_ = cornersBuf_.Get<float>();
    }

    __aicore__ inline void InitBasicTensors()
    {
        xCorners2Local_ = xCorners1Local_[BOX_CORNERS_OFFSET * tileTaskCountAligned];
        yCorners1Local_ = xCorners1Local_[Y_CORNERS_OFFSET * tileTaskCountAligned];
        yCorners2Local_ = xCorners1Local_[Y_CORNERS2_OFFSET * tileTaskCountAligned];
        xConstCornersLocal_ = constCornersBuf_.Get<float>();
        yConstCornersLocal_ = xConstCornersLocal_[BOX_CORNERS_OFFSET * tileTaskCountAligned];
        numValidLocal_ = numValidBuf_.Get<int32_t>();
        sortIdxLocal_ = sortIdxBuf_.Get<int32_t>();
        offsetLocal_ = offsetBuf_.Get<uint32_t>();
        outputLocal_ = outputBuf_.Get<float>();
        box1AreaLocal_ = boxAreaBuf_.Get<float>();
        box2AreaLocal_ = box1AreaLocal_[tileTaskCountAligned];
        box1ParsedLocal_ = tmpBuf_.Get<float>();
        box2ParsedLocal_ = box1ParsedLocal_[BOX_PARSED_OFFSET * tileTaskCountAligned];
        sin1Local_ = box1ParsedLocal_[SIN_COS_OFFSET * tileTaskCountAligned];
        cos1Local_ = box1ParsedLocal_[COS1_OFFSET * tileTaskCountAligned];
        sin2Local_ = box1ParsedLocal_[SIN2_OFFSET * tileTaskCountAligned];
        cos2Local_ = box1ParsedLocal_[COS2_OFFSET * tileTaskCountAligned];
        tmpLocal1_ = box1ParsedLocal_[TMP_LOCAL1_OFFSET * tileTaskCountAligned];
        tmpLocal2_ = box1ParsedLocal_[TMP_LOCAL2_OFFSET * tileTaskCountAligned];
        tmpLocal3_ = box1ParsedLocal_[TMP_LOCAL3_OFFSET * tileTaskCountAligned];
        tmpLocal4_ = box1ParsedLocal_[TMP_LOCAL4_OFFSET * tileTaskCountAligned];
        tmpLocal5_ = box1ParsedLocal_[TMP_LOCAL5_OFFSET * tileTaskCountAligned];
        tmpLocal6_ = box1ParsedLocal_[TMP_LOCAL6_OFFSET * tileTaskCountAligned];
        maskLocal_ = maskBuf_.Get<float>();
        gatherOffsetLocal1_ = gatherBuf_.Get<uint32_t>();
        gatherOffsetLocal3_ = gatherOffsetLocal1_[GATHER_OFFSET3_OFFSET * tileTaskCountAligned];
        gatherOffsetLocal4_ = gatherOffsetLocal1_
            [GATHER_OFFSET3_OFFSET * tileTaskCountAligned + OFFSET_BUFFER_SIZE * tileTaskCountAligned];
        x1Local = box1ParsedLocal_[0 * tileTaskCountAligned];
        y1Local = box1ParsedLocal_[BOX_CORNERS_OFFSET * tileTaskCountAligned];
        r1Local = box1ParsedLocal_[MUL_FACTOR_8 * tileTaskCountAligned];
        w1Local = box1ParsedLocal_[MUL_FACTOR_12 * tileTaskCountAligned];
        h1Local = box1ParsedLocal_[MUL_FACTOR_16 * tileTaskCountAligned];
        x2Local = box2ParsedLocal_[0 * tileTaskCountAligned];
        y2Local = box2ParsedLocal_[BOX_CORNERS_OFFSET * tileTaskCountAligned];
        r2Local = box2ParsedLocal_[MUL_FACTOR_8 * tileTaskCountAligned];
        w2Local = box2ParsedLocal_[MUL_FACTOR_12 * tileTaskCountAligned];
        h2Local = box2ParsedLocal_[MUL_FACTOR_16 * tileTaskCountAligned];
        x1PointsRotated = xCorners1Local_;
        x2PointsRotated = xCorners2Local_;
        y1PointsRotated = yCorners1Local_;
        y2PointsRotated = yCorners2Local_;
        corners1Mask = maskLocal_;
        corners2Mask = maskLocal_[CORNERS_MASK_OFFSET * tileTaskCountAligned];
        xIntersectionCorners = xCorners1Local_[INTERSECTION_MASK_OFFSET * tileTaskCountAligned];
        yIntersectionCorners = xCorners1Local_[Y_INTERSECTION_OFFSET * tileTaskCountAligned];
        xVertices = xCorners1Local_;
        yVertices = xCorners1Local_[Y_VERTICES_OFFSET * tileTaskCountAligned];
    }

    __aicore__ inline void InitUB()
    {
        InitBuffers();
        InitBasicTensors();

        x1RotatedCorners_1 = box1ParsedLocal_[0 * tileTaskCountAligned];
        x1RotatedCorners_2 = x1RotatedCorners_1[tileTaskCountAligned];
        x1RotatedCorners_3 = x1RotatedCorners_2[tileTaskCountAligned];
        x1RotatedCorners_4 = x1RotatedCorners_3[tileTaskCountAligned];
        x1RotatedCorners_5 = x1RotatedCorners_4[tileTaskCountAligned];
        y1RotatedCorners_1 = x1RotatedCorners_5[tileTaskCountAligned];
        y1RotatedCorners_2 = y1RotatedCorners_1[tileTaskCountAligned];
        y1RotatedCorners_3 = y1RotatedCorners_2[tileTaskCountAligned];
        y1RotatedCorners_4 = y1RotatedCorners_3[tileTaskCountAligned];
        y1RotatedCorners_5 = y1RotatedCorners_4[tileTaskCountAligned];
        x2RotatedCorners_1 = box2ParsedLocal_[0 * tileTaskCountAligned];
        x2RotatedCorners_2 = x2RotatedCorners_1[tileTaskCountAligned];
        x2RotatedCorners_3 = x2RotatedCorners_2[tileTaskCountAligned];
        x2RotatedCorners_4 = x2RotatedCorners_3[tileTaskCountAligned];
        x2RotatedCorners_5 = x2RotatedCorners_4[tileTaskCountAligned];
        y2RotatedCorners_1 = x2RotatedCorners_5[tileTaskCountAligned];
        y2RotatedCorners_2 = y2RotatedCorners_1[tileTaskCountAligned];
        y2RotatedCorners_3 = y2RotatedCorners_2[tileTaskCountAligned];
        y2RotatedCorners_4 = y2RotatedCorners_3[tileTaskCountAligned];
        y2RotatedCorners_5 = y2RotatedCorners_4[tileTaskCountAligned];
        intersectionMask = maskLocal_[INTERSECTION_MASK_OFFSET * tileTaskCountAligned];

        tmpLocal = box1ParsedLocal_;
        sortedVerticesIdxLocal = box1ParsedLocal_.ReinterpretCast<int32_t>();
        xFrom1ForRepeat = sin1Local_[0 * tileTaskCountAligned];
        yFrom1ForRepeat = sin1Local_[BOX_CORNERS_OFFSET * tileTaskCountAligned];
        xTo1ForRepeat = sin1Local_[MUL_FACTOR_8 * tileTaskCountAligned];
        yTo1ForRepeat = sin1Local_[MUL_FACTOR_12 * tileTaskCountAligned];
        s1 = sin1Local_[MUL_FACTOR_16 * tileTaskCountAligned];
        s3 = sin1Local_[MUL_FACTOR_20 * tileTaskCountAligned];
        s2 = sin1Local_[MUL_FACTOR_24 * tileTaskCountAligned];
        s4 = sin1Local_[MUL_FACTOR_28 * tileTaskCountAligned];
        s5 = sin1Local_[MUL_FACTOR_32 * tileTaskCountAligned];
        xMax2 = sin1Local_[MUL_FACTOR_36 * tileTaskCountAligned];
        xMin2 = sin1Local_[MUL_FACTOR_40 * tileTaskCountAligned];
        yMax2 = sin1Local_[MUL_FACTOR_44 * tileTaskCountAligned];
        yMin2 = sin1Local_[MUL_FACTOR_48 * tileTaskCountAligned];
        innerTmpLocal1 = sin1Local_[MUL_FACTOR_52 * tileTaskCountAligned];
        innerTmpLocal2 = sin1Local_[MUL_FACTOR_56 * tileTaskCountAligned];
        innerTmpLocal3 = sin1Local_[MUL_FACTOR_60 * tileTaskCountAligned];
        innerTmpLocal4 = sin1Local_[MUL_FACTOR_64 * tileTaskCountAligned];
        innerTmpLocal5 = sin1Local_[MUL_FACTOR_68 * tileTaskCountAligned];
        innerTmpLocal6 = sin1Local_[MUL_FACTOR_72 * tileTaskCountAligned];
        innerTmpLocal7 = sin1Local_[MUL_FACTOR_76 * tileTaskCountAligned];
        innerTmpLocal8 = sin1Local_[MUL_FACTOR_80 * tileTaskCountAligned];
        innerTmpLocal9 = sin1Local_[MUL_FACTOR_84 * tileTaskCountAligned];
        innerTmpLocal10 = sin1Local_[MUL_FACTOR_88 * tileTaskCountAligned];
    }

    __aicore__ inline void InitPatternAndCorners()
    {
        Duplicate(patternLocal_, PATTERN8_0, PATTERN_SIZE);
        Duplicate(patternLocal_[PATTERN_SIZE], PATTERN8_1, PATTERN_SIZE);
        Duplicate(patternLocal_[PATTERN_SIZE2], PATTERN8_3, PATTERN_SIZE);
        Duplicate(patternLocal_[PATTERN_SIZE3], PATTERN8_4, PATTERN_SIZE);
        Duplicate(patternLocal_[PATTERN_SIZE4], PATTERN8_6, PATTERN_SIZE);

        box1Local_.SetValue(CORNER_IDX_0, 0.5f);
        box1Local_.SetValue(CORNER_IDX_1, -0.5f);
        box1Local_.SetValue(CORNER_IDX_2, -0.5f);
        box1Local_.SetValue(CORNER_IDX_3, 0.5f);
        box1Local_.SetValue(CORNER_IDX_4, 0.5f);
        box1Local_.SetValue(CORNER_IDX_5, -0.5f);
        box1Local_.SetValue(CORNER_IDX_6, -0.5f);
        box1Local_.SetValue(CORNER_IDX_7, 0.5f);

        box2Local_.SetValue(CORNER_IDX_0, 0.5f);
        box2Local_.SetValue(CORNER_IDX_1, 0.5f);
        box2Local_.SetValue(CORNER_IDX_2, -0.5f);
        box2Local_.SetValue(CORNER_IDX_3, -0.5f);
        box2Local_.SetValue(CORNER_IDX_4, 0.5f);
        box2Local_.SetValue(CORNER_IDX_5, 0.5f);
        box2Local_.SetValue(CORNER_IDX_6, -0.5f);
        box2Local_.SetValue(CORNER_IDX_7, -0.5f);

        uint32_t srcShape[2] = {1, REPEAT_DIM};
        uint32_t dstShape[2] = {Ceil(tileN, 2), REPEAT_DIM};

        BroadCast<float, BROADCAST_DIM, 0, false>(xConstCornersLocal_, box1Local_, dstShape, srcShape);
        BroadCast<float, BROADCAST_DIM, 0, false>(yConstCornersLocal_, box2Local_, dstShape, srcShape);
    }

    __aicore__ inline void InitConstLocal()
    {
        InitPatternAndCorners();
        uint32_t offset = 0u;
        Duplicate(gatherOffsetLocal1_[VERTICES_REDUCE_COUNT], 0u, BOX_BUFFER_MULTI, tileTaskCount, 1, CORNERS_DIM);
        for (int32_t i = 0; i < tileTaskCount; i++) {
            uint32_t offset2 = 0u;
            for (int32_t j = 0; j < CORNERS_PER_BOX; j++) {
                gatherOffsetLocal1_.SetValue(
                    i * VERTICES_ALIGNED + j * CORNERS_DIM + CORNER_IDX_0, offset * OFFSET_MULTI + offset2 + 0u);
                gatherOffsetLocal1_.SetValue(
                    i * VERTICES_ALIGNED + j * CORNERS_DIM + CORNER_IDX_1, offset * OFFSET_MULTI + offset2 + 4u);
                gatherOffsetLocal1_.SetValue(
                    i * VERTICES_ALIGNED + j * CORNERS_DIM + CORNER_IDX_2, offset * OFFSET_MULTI + offset2 + 8u);
                gatherOffsetLocal1_.SetValue(
                    i * VERTICES_ALIGNED + j * CORNERS_DIM + CORNER_IDX_3, offset * OFFSET_MULTI + offset2 + 12u);
                offset2 += CORNERS_DIM * tileTaskCountAligned * FLOAT_BYTE_SIZE;
            }

            for (int32_t j = 0; j < SCATTER_J_COUNT; j++) {
                gatherOffsetLocal1_.SetValue(
                    i * VERTICES_ALIGNED + j + SCATTER_J_START,
                    ((j + SCATTER_J_START) * tileTaskCountAligned) * FLOAT_BYTE_SIZE + offset);
            }
            offset += 1 * FLOAT_BYTE_SIZE;
        }

        offset = 0u;
        for (int32_t i = 0; i < tileTaskCount; i++) {
            for (int32_t j = 0; j < SCATTER_J_COUNT; j++) {
                gatherOffsetLocal3_.SetValue(i * SCATTER_J_COUNT + j, OFFSET_MULTI * (i * VERTICES_ALIGNED + j));
                gatherOffsetLocal4_.SetValue(i * SCATTER_J_COUNT + j, OFFSET_MULTI * (i * VERTICES_ALIGNED + j + 1));
            }
        }
        offset = 0u;
        for (int32_t i = 0; i < tileTaskCount; i++) {
            Duplicate(offsetLocal_[OFFSET_BUFFER_SIZE * i], offset, SCATTER_J_COUNT);
            offset += OFFSET_INCREMENT * FLOAT_BYTE_SIZE;
        }

        uint32_t srcShape1[2] = {1, VERTICES_ALIGNED};
        uint32_t dstShape1[2] = {tileTaskCount, VERTICES_ALIGNED};
        LocalTensor<int32_t> tmpInt32Local = tmpLocal1_.ReinterpretCast<int32_t>();
        CreateVecIndex(tmpInt32Local, 0, VERTICES_ALIGNED, 1, 1, POINTS_DIM);
        BroadCast<int32_t, BROADCAST_DIM, 0, false>(sortIdxLocal_, tmpInt32Local, dstShape1, srcShape1);
    }

    __aicore__ inline void CopyIn(
        LocalTensor<float>& boxLocal, GlobalTensor<float>& boxGlobal, const uint64_t globalTensorOffset,
        const uint32_t taskCount)
    {
        DataCopyExtParams copyParams{static_cast<uint16_t>(taskCount), TASK_SIZE * FLOAT_BYTE_SIZE, 0, 0, 0};
        DataCopyPad(boxLocal, boxGlobal[globalTensorOffset], copyParams, {false, 0, 0, 0});
    }

    __aicore__ inline void CopyOut(const uint32_t box2TaskCount, const uint64_t box1Offset, const uint64_t box2Offset)
    {
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), box2TaskCount * FLOAT_BYTE_SIZE, 0, 0, 0};
        DataCopyPad(outputGm_[box1Offset * n + box2Offset], outputLocal_, copyParams);
    }

    __aicore__ inline void Process()
    {
        uint32_t curTileIdx = blkIdx;
        uint32_t totalTileCount = tileCountN * tileCountM;

        while (curTileIdx < totalTileCount) {
            uint32_t curTileRowIdx = curTileIdx / tileCountN;
            uint32_t curTileColIdx = curTileIdx % tileCountN;

            uint32_t box1Offset = 1 * curTileRowIdx;
            uint32_t box2Offset = tileN * curTileColIdx;

            uint32_t box1TaskCount = min(1u, m - box1Offset);
            uint32_t box2TaskCount = min(tileN, n - box2Offset);

            CopyIn(box1Local_, box1Gm_, box1Offset * TASK_SIZE, box1TaskCount);
            CopyIn(box2Local_, box2Gm_, box2Offset * TASK_SIZE, box2TaskCount);

            SetFlag<HardEvent::MTE2_V>(eventMTE2V_);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2V_);

            Compute(box2TaskCount);

            SetFlag<HardEvent::V_MTE3>(eventVMTE3_);
            WaitFlag<HardEvent::V_MTE3>(eventVMTE3_);

            CopyOut(box2TaskCount, box1Offset, box2Offset);

            curTileIdx += totalCoreCount_;
        }
    }

    __aicore__ inline void ComputeIntersection(
        uint32_t curTaskSize, uint8_t repeatTimesForCopy, uint32_t mask, uint64_t rsvdCnt,
        uint16_t repeatTimesForGatherMask)
    {
        GatherMask(
            x1RotatedCorners_1, x1PointsRotated, PATTERN4_0, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x1RotatedCorners_2, x1PointsRotated, PATTERN4_1, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x1RotatedCorners_3, x1PointsRotated, PATTERN4_2, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x1RotatedCorners_4, x1PointsRotated, PATTERN4_3, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);

        GatherMask(
            y1RotatedCorners_1, y1PointsRotated, PATTERN4_0, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y1RotatedCorners_2, y1PointsRotated, PATTERN4_1, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y1RotatedCorners_3, y1PointsRotated, PATTERN4_2, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y1RotatedCorners_4, y1PointsRotated, PATTERN4_3, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);

        GatherMask(
            x2RotatedCorners_1, x2PointsRotated, PATTERN4_0, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x2RotatedCorners_2, x2PointsRotated, PATTERN4_1, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x2RotatedCorners_3, x2PointsRotated, PATTERN4_2, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            x2RotatedCorners_4, x2PointsRotated, PATTERN4_3, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);

        GatherMask(
            y2RotatedCorners_1, y2PointsRotated, PATTERN4_0, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y2RotatedCorners_2, y2PointsRotated, PATTERN4_1, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y2RotatedCorners_3, y2PointsRotated, PATTERN4_2, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
        GatherMask(
            y2RotatedCorners_4, y2PointsRotated, PATTERN4_3, false, mask, {1, repeatTimesForGatherMask, SRC_REA_STR, 0},
            rsvdCnt);
    }

    __aicore__ inline void ComputeOverlap(
        uint32_t curTaskSize, uint8_t repeatTimesForCopy, uint16_t repeatTimesForGather)
    {
        Copy(tmpLocal1_, maskLocal_, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Gather(maskLocal_, tmpLocal1_, gatherOffsetLocal1_, 0u, COPY_SIZE, repeatTimesForGather, REPEAT_DIM);

        Copy(tmpLocal1_, xVertices, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Gather(xVertices, tmpLocal1_, gatherOffsetLocal1_, 0u, COPY_SIZE, repeatTimesForGather, REPEAT_DIM);

        Copy(tmpLocal1_, yVertices, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Gather(yVertices, tmpLocal1_, gatherOffsetLocal1_, 0u, COPY_SIZE, repeatTimesForGather, REPEAT_DIM);

        WholeReduceSum(
            numValidLocal_.ReinterpretCast<float>(), maskLocal_, VERTICES_REDUCE_COUNT, curTaskSize, 1u, 1u, 4u);
        Cast(numValidLocal_, numValidLocal_.ReinterpretCast<float>(), RoundMode::CAST_CEIL, curTaskSize);

        SortVertices(
            sortedVerticesIdxLocal, xVertices, yVertices, maskLocal_, numValidLocal_, sortIdxLocal_, tmpLocal,
            curTaskSize, false);

        Muls(
            sortedVerticesIdxLocal, sortedVerticesIdxLocal, static_cast<int32_t>(POINTS_DIM),
            curTaskSize * VERTICES_ALIGNED);

        ComputeOverlapArea(xVertices, yVertices, sortedVerticesIdxLocal, tmpLocal1_, curTaskSize);
    }

    __aicore__ inline void ParseAndBroadcastBox1(
        uint32_t box2TaskCount, uint32_t curTaskSize, LocalTensor<float>& unionLocal)
    {
        uint32_t src1Shape[2] = {1, 1};
        uint32_t dst1Shape[2] = {1, box2TaskCount * POINTS_DIM};
        ParseXYZWHDRBox(tmpLocal1_, tmpLocal2_, tmpLocal3_, tmpLocal4_, tmpLocal5_, box1Local_, patternLocal_, 1);

        BroadCast<float, BROADCAST_DIM, 1, false>(x1Local, tmpLocal1_, dst1Shape, src1Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(y1Local, tmpLocal2_, dst1Shape, src1Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(w1Local, tmpLocal3_, dst1Shape, src1Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(h1Local, tmpLocal4_, dst1Shape, src1Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(r1Local, tmpLocal5_, dst1Shape, src1Shape);

        if (modeFlag_ == MODE_FLAG_IOU) {
            unionLocal = box1AreaLocal_;
            Mul(box1AreaLocal_, w1Local, h1Local, curTaskSize);
        }

        ParseXYZWHDRBox(
            tmpLocal1_, tmpLocal2_, tmpLocal3_, tmpLocal4_, tmpLocal5_, box2Local_, patternLocal_, box2TaskCount);

        if (modeFlag_ == MODE_FLAG_IOU) {
            Mul(box2AreaLocal_, tmpLocal3_, tmpLocal4_, curTaskSize);
            Add(unionLocal, box1AreaLocal_, box2AreaLocal_, curTaskSize);
        }
    }

    __aicore__ inline void Compute(uint32_t box2TaskCount)
    {
        uint32_t src2Shape[2] = {box2TaskCount, 1};
        uint32_t dst2Shape[2] = {box2TaskCount, POINTS_DIM};

        uint32_t curTaskSize = 1 * box2TaskCount;
        LocalTensor<float> unionLocal;
        ParseAndBroadcastBox1(box2TaskCount, curTaskSize, unionLocal);

        BroadCast<float, BROADCAST_DIM, 1, false>(x2Local, tmpLocal1_, dst2Shape, src2Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(y2Local, tmpLocal2_, dst2Shape, src2Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(w2Local, tmpLocal3_, dst2Shape, src2Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(h2Local, tmpLocal4_, dst2Shape, src2Shape);
        BroadCast<float, BROADCAST_DIM, 1, false>(r2Local, tmpLocal5_, dst2Shape, src2Shape);

        Box2Corners(
            curTaskSize,
            BoxData{
                x1Local, y1Local, w1Local, h1Local, r1Local, xCorners1Local_, yCorners1Local_, sin1Local_, cos1Local_});
        Box2Corners(
            curTaskSize,
            BoxData{
                x2Local, y2Local, w2Local, h2Local, r2Local, xCorners2Local_, yCorners2Local_, sin2Local_, cos2Local_});

        uint8_t repeatTimesForCopy = Ceil(tileTaskCountAligned, PATTERN_SIZE);

        PointsInBox(
            curTaskSize, PointsInBoxData{
                             corners1Mask, x2Local, y2Local, w2Local, h2Local, x1PointsRotated, y1PointsRotated,
                             sin2Local_, cos2Local_});
        PointsInBox(
            curTaskSize, PointsInBoxData{
                             corners2Mask, x1Local, y1Local, w1Local, h1Local, x2PointsRotated, y2PointsRotated,
                             sin1Local_, cos1Local_});

        uint32_t mask = 0;
        uint64_t rsvdCnt = 0;
        uint16_t repeatTimesForGatherMask = Ceil(fourTileTaskCount_, PATTERN_SIZE);

        ComputeIntersection(curTaskSize, repeatTimesForCopy, mask, rsvdCnt, repeatTimesForGatherMask);

        Copy(
            x1RotatedCorners_5, x1RotatedCorners_1, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Copy(
            y1RotatedCorners_5, y1RotatedCorners_1, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Copy(
            x2RotatedCorners_5, x2RotatedCorners_1, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});
        Copy(
            y2RotatedCorners_5, y2RotatedCorners_1, static_cast<uint64_t>(COPY_SIZE), repeatTimesForCopy, {1, 1, 8, 8});

        Intersection(curTaskSize);
        repeatTimesForCopy = Ceil(VERTICES_REDUCE_COUNT * tileTaskCountAligned, COPY_SIZE);
        uint8_t repeatTimesForGather = Ceil(curTaskSize, 2);

        ComputeOverlap(curTaskSize, repeatTimesForCopy, repeatTimesForGather);

        if (modeFlag_ == MODE_FLAG_IOU) {
            ComputeIoU(unionLocal, curTaskSize);
        }
    }

    __aicore__ inline void ComputeIoU(LocalTensor<float>& unionLocal, const uint32_t curTaskSize)
    {
        Sub(unionLocal, unionLocal, outputLocal_, curTaskSize);
        Maxs(unionLocal, unionLocal, EPS, curTaskSize);
        Div(outputLocal_, outputLocal_, unionLocal, curTaskSize);
    }

    __aicore__ inline void Intersection(const uint32_t boxCount)
    {
        LocalTensor<float> xFrom2 = x2RotatedCorners_1;
        LocalTensor<float> yFrom2 = y2RotatedCorners_1;
        LocalTensor<float> xTo2 = x2RotatedCorners_1[tileTaskCountAligned];
        LocalTensor<float> yTo2 = y2RotatedCorners_1[tileTaskCountAligned];
        LocalTensor<float> xFrom1;
        LocalTensor<float> yFrom1;
        LocalTensor<float> xTo1;
        LocalTensor<float> yTo1;

        Max(xMax2, xFrom2, xTo2, tileTaskCountAligned * POINTS_DIM);
        Min(xMin2, xFrom2, xTo2, tileTaskCountAligned * POINTS_DIM);
        Max(yMax2, yFrom2, yTo2, tileTaskCountAligned * POINTS_DIM);
        Min(yMin2, yFrom2, yTo2, tileTaskCountAligned * POINTS_DIM);
        Sub(innerTmpLocal9, xTo2, xFrom2, POINTS_DIM * tileTaskCountAligned);
        Sub(innerTmpLocal10, yTo2, yFrom2, POINTS_DIM * tileTaskCountAligned);

        uint32_t broadCastSrcShape[2] = {1, tileTaskCountAligned};
        uint32_t broadCastDstShape[2] = {POINTS_DIM, tileTaskCountAligned};

        for (int32_t i = 0; i < POINTS_DIM; i++) {
            xFrom1 = x1RotatedCorners_1[i * tileTaskCountAligned];
            yFrom1 = y1RotatedCorners_1[i * tileTaskCountAligned];

            xTo1 = x1RotatedCorners_1[(i + 1) * tileTaskCountAligned];
            yTo1 = y1RotatedCorners_1[(i + 1) * tileTaskCountAligned];

            BroadCast<float, BROADCAST_DIM, 0, false>(xFrom1ForRepeat, xFrom1, broadCastDstShape, broadCastSrcShape);
            BroadCast<float, BROADCAST_DIM, 0, false>(yFrom1ForRepeat, yFrom1, broadCastDstShape, broadCastSrcShape);
            BroadCast<float, BROADCAST_DIM, 0, false>(xTo1ForRepeat, xTo1, broadCastDstShape, broadCastSrcShape);
            BroadCast<float, BROADCAST_DIM, 0, false>(yTo1ForRepeat, yTo1, broadCastDstShape, broadCastSrcShape);

            LocalTensor<float> mask = intersectionMask[(i * POINTS_DIM) * tileTaskCountAligned];
            LocalTensor<float> xCorners = xIntersectionCorners[(i * POINTS_DIM) * tileTaskCountAligned];
            LocalTensor<float> yCorners = yIntersectionCorners[(i * POINTS_DIM) * tileTaskCountAligned];

            ComputeCrossProducts(xFrom2, yFrom2, xTo2, yTo2);
            ComputeIntersectionMask(mask, POINTS_DIM * tileTaskCountAligned);

            ComputeIntersectionCorners(
                xCorners, yCorners, PointPair{xFrom2, yFrom2, xTo2, yTo2}, POINTS_DIM * tileTaskCountAligned);
        }
    }

    __aicore__ inline void ComputeOverlapArea(
        LocalTensor<float>& xVertices, LocalTensor<float>& yVertices, LocalTensor<int32_t>& sortedVerticesIdxLocal,
        LocalTensor<float>& tmpLocal, const uint32_t boxCount)
    {
        LocalTensor<int32_t> sortedVerticesIdx1Local = tmpLocal.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> sortedVerticesIdx2Local = tmpLocal[INDICES_PER_BOX * boxCount].ReinterpretCast<int32_t>();
        LocalTensor<float> xVerticesSorted1Local = tmpLocal[MUL_FACTOR_32 * boxCount];
        LocalTensor<float> xVerticesSorted2Local = tmpLocal[MUL_FACTOR_48 * boxCount];
        LocalTensor<float> yVerticesSorted2Local = tmpLocal[MUL_FACTOR_64 * boxCount];
        LocalTensor<float> yVerticesSorted1Local = tmpLocal[MUL_FACTOR_80 * boxCount];

        Gather(sortedVerticesIdx1Local, sortedVerticesIdxLocal, gatherOffsetLocal3_, 0u, INDICES_PER_BOX * boxCount);
        Gather(sortedVerticesIdx2Local, sortedVerticesIdxLocal, gatherOffsetLocal4_, 0u, INDICES_PER_BOX * boxCount);

        Add(sortedVerticesIdx1Local, sortedVerticesIdx1Local, offsetLocal_.ReinterpretCast<int32_t>(),
            INDICES_PER_BOX * boxCount);
        Add(sortedVerticesIdx2Local, sortedVerticesIdx2Local, offsetLocal_.ReinterpretCast<int32_t>(),
            INDICES_PER_BOX * boxCount);

        Gather(
            xVerticesSorted1Local, xVertices, sortedVerticesIdx1Local.ReinterpretCast<uint32_t>(), 0u,
            INDICES_PER_BOX * boxCount);
        Gather(
            yVerticesSorted1Local, yVertices, sortedVerticesIdx1Local.ReinterpretCast<uint32_t>(), 0u,
            INDICES_PER_BOX * boxCount);
        Gather(
            xVerticesSorted2Local, xVertices, sortedVerticesIdx2Local.ReinterpretCast<uint32_t>(), 0u,
            INDICES_PER_BOX * boxCount);
        Gather(
            yVerticesSorted2Local, yVertices, sortedVerticesIdx2Local.ReinterpretCast<uint32_t>(), 0u,
            INDICES_PER_BOX * boxCount);

        Mul(xVerticesSorted1Local, xVerticesSorted1Local, yVerticesSorted2Local, AREA_COMPUTE_COUNT * boxCount);
        Sub(xVerticesSorted1Local, xVerticesSorted1Local, xVerticesSorted2Local, INDICES_PER_BOX * boxCount);
        WholeReduceSum(xVerticesSorted1Local, xVerticesSorted1Local, AREA_REDUCE_COUNT, boxCount, 1u, 1u, 2u);
        Abs(outputLocal_, xVerticesSorted1Local, boxCount);
        Muls(outputLocal_, outputLocal_, AREA_SCALE, boxCount);
    }

    __aicore__ inline void Box2Corners(uint32_t taskCount, const BoxData& box)
    {
        static_cast<Derived*>(this)->Box2Corners(taskCount, box);
    }

    __aicore__ inline void PointsInBox(uint32_t taskCount, const PointsInBoxData& data)
    {
        static_cast<Derived*>(this)->PointsInBox(taskCount, data);
    }

    __aicore__ inline void Cross(LocalTensor<float>& res, const PointPair& p, const uint32_t calCount)
    {
        static_cast<Derived*>(this)->Cross(res, p, calCount);
    }

    __aicore__ inline void ComputeIntersectionMask(LocalTensor<float>& mask, const uint32_t calCount)
    {
        static_cast<Derived*>(this)->ComputeIntersectionMask(mask, calCount);
    }

    __aicore__ inline void ComputeIntersectionCorners(
        LocalTensor<float>& xCorners, LocalTensor<float>& yCorners, const PointPair& b, const uint32_t calCount)
    {
        static_cast<Derived*>(this)->ComputeIntersectionCorners(xCorners, yCorners, b, calCount);
    }

    __aicore__ inline void ComputeCrossProducts(
        const LocalTensor<float>& xFrom2, const LocalTensor<float>& yFrom2, const LocalTensor<float>& xTo2,
        const LocalTensor<float>& yTo2)
    {
        static_cast<Derived*>(this)->ComputeCrossProducts(xFrom2, yFrom2, xTo2, yTo2);
    }

protected:
    TPipe* pipe_;
    float margin_;
    uint32_t m, n, tileCountN, tileCountM, tileN, blkIdx, tileTaskCount, tileTaskCountAligned,
        fourTileTaskCountAligned_, fourTileTaskCount_, modeFlag_, tileNAligned_, totalCoreCount_;
    GlobalTensor<float> box1Gm_, box2Gm_, outputGm_;
    LocalTensor<float> box1Local_, box2Local_, box1ParsedLocal_, box2ParsedLocal_, xCorners1Local_, xCorners2Local_,
        yCorners1Local_, yCorners2Local_, sin1Local_, cos1Local_, sin2Local_, cos2Local_, tmpLocal1_, tmpLocal2_,
        tmpLocal3_, tmpLocal4_, tmpLocal5_, maskLocal_, xConstCornersLocal_, yConstCornersLocal_, outputLocal_,
        box1AreaLocal_, box2AreaLocal_, tmpLocal6_;
    LocalTensor<float> x1Local, y1Local, r1Local, w1Local, h1Local, x2Local, y2Local, r2Local, w2Local, h2Local;
    LocalTensor<float> x1PointsRotated, x2PointsRotated, y1PointsRotated, y2PointsRotated;
    LocalTensor<float> corners1Mask, corners2Mask;
    LocalTensor<float> x1RotatedCorners_1, x1RotatedCorners_2, x1RotatedCorners_3, x1RotatedCorners_4,
        x1RotatedCorners_5, y1RotatedCorners_1, y1RotatedCorners_2, y1RotatedCorners_3, y1RotatedCorners_4,
        y1RotatedCorners_5, x2RotatedCorners_1, x2RotatedCorners_2, x2RotatedCorners_3, x2RotatedCorners_4,
        x2RotatedCorners_5, y2RotatedCorners_1, y2RotatedCorners_2, y2RotatedCorners_3, y2RotatedCorners_4,
        y2RotatedCorners_5;
    LocalTensor<float> intersectionMask;
    LocalTensor<float> xIntersectionCorners, yIntersectionCorners;
    LocalTensor<float> xVertices, yVertices;
    LocalTensor<float> tmpLocal;
    LocalTensor<int32_t> sortedVerticesIdxLocal;
    LocalTensor<float> xFrom1ForRepeat, yFrom1ForRepeat, xTo1ForRepeat, yTo1ForRepeat;
    LocalTensor<float> s1, s2, s3, s4, s5;
    LocalTensor<float> xMax2, xMin2, yMax2, yMin2;
    LocalTensor<float> innerTmpLocal1, innerTmpLocal2, innerTmpLocal3, innerTmpLocal4, innerTmpLocal5, innerTmpLocal6,
        innerTmpLocal7, innerTmpLocal8, innerTmpLocal9, innerTmpLocal10;

    uint32_t eventMTE2V_, eventVMTE3_;

    LocalTensor<uint32_t> patternLocal_, gatherOffsetLocal1_, gatherOffsetLocal3_, gatherOffsetLocal4_, offsetLocal_;
    LocalTensor<int32_t> numValidLocal_, sortIdxLocal_;

    TBuf<TPosition::VECCALC> box1Buf_, box2Buf_, patternBuf_, cornersBuf_, tmpBuf_, maskBuf_, constCornersBuf_,
        gatherBuf_, numValidBuf_, sortIdxBuf_, offsetBuf_, outputBuf_, boxAreaBuf_;
};
#endif // BOXES_OVERLAP_BEV_V1_BASE_H
