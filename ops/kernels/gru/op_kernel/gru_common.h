/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_common.h
 * \brief
 */
#ifndef _GRU_COMMON_H_
#define _GRU_COMMON_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

constexpr int64_t GRU_GATE_SIZE = 3;
constexpr int64_t DEFAULT_QUEUE_BUFFE_SIZE = 2;
__aicore__ inline int Ceil(int a, int b) {
  if (b == 0) {
    return a;
  }
  return (a + b - 1) / b;
}

struct TRnnOffsets {
  int64_t AOffset;
  int64_t BOffset;
  int64_t COffset;
  int64_t BiasOffset;
};

struct CalcSize {
  int64_t oriBaseM;
  int64_t oriBaseN;
  int64_t tailBaseM;
  int64_t tailBaseN;
  int64_t mLoop;
  int64_t nLoop;
  int64_t hiddenMNSize;
  int64_t hiddenMKAllSize;  // mm2 左矩阵的大小
  int64_t oneBaseMTailN;
  int64_t oneLineBaseMBaseN;
  int64_t oneLineMN;
  int64_t allCellSize;
  int64_t hiddenMKSize;
  int64_t hiddenTailMKSize;
  int64_t oneTailMBaseN;
  int64_t oneTailMTailN;
  int64_t outSize;
};

// input GlobalTensors
template <typename T>
struct InputGm {
  AscendC::GlobalTensor<T> xGm;
  AscendC::GlobalTensor<T> initHGm;
  AscendC::GlobalTensor<T> weightInputGm;
  AscendC::GlobalTensor<T> weightHiddenGm;
  AscendC::GlobalTensor<T> ihBiasGm;
  AscendC::GlobalTensor<T> hhBiasGm;
};

template <typename T>
struct OutputGm {
  __aicore__ inline OutputGm() = default;
  AscendC::GlobalTensor<T> outYGm;
  AscendC::GlobalTensor<T> outHGm;
  AscendC::GlobalTensor<T> ihWorkspace;
  AscendC::GlobalTensor<T> hhWorkspace;
};

#endif
