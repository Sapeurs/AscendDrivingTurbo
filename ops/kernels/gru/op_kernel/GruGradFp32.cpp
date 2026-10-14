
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
 * \file GruGradFp32.cpp
 * \brief
 */
#include "GruGradFp32.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::Init(
    GM_ADDR grad_output, GM_ADDR grad_hn, 
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias, 
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR grad_input, GM_ADDR grad_h0, GM_ADDR grad_weights_ih, 
    GM_ADDR grad_weights_hh, GM_ADDR grad_weights_bi, GM_ADDR grad_weights_bh, GM_ADDR d_gates_ih, GM_ADDR d_gates_hh, 
    GruGradTilingData* rnnTiling, GM_ADDR workspace
  ) {
  tiling = rnnTiling;
  gradLayerOutMMTiling = tiling->gradLayerOutMMParam;
  gradWiLayerMMTiling = tiling->gradWiLayerMMParam;
  gradWhMMTiling = tiling->gradWhMMParam;
  gradHSeqMMTiling = tiling->gradHSeqMMParam;
  
  gmAddr.grad_output = grad_output;
  gmAddr.grad_hn = grad_hn;
  gmAddr.input = input;
  gmAddr.h0 = h0;
  gmAddr.ih_weight = ih_weight;
  gmAddr.hh_weight = hh_weight;
  gmAddr.ih_bias = ih_bias;
  gmAddr.hh_bias = hh_bias;
  gmAddr.h_prev = h_prev;
  gmAddr.z = z;
  gmAddr.r = r;
  gmAddr.n = n;
  gmAddr.n2 = n2;

  gmAddr.grad_input = grad_input;
  gmAddr.grad_h0 = grad_h0;
  gmAddr.grad_weights_ih = grad_weights_ih;
  gmAddr.grad_weights_hh = grad_weights_hh;
  gmAddr.grad_weights_bi = grad_weights_bi;
  gmAddr.grad_weights_bh = grad_weights_bh;

  gmAddr.d_gates_ih = d_gates_ih;
  gmAddr.d_gates_hh = d_gates_hh;

  gmAddr.workspace = workspace;

  InitGlobalBuffers();
  InitVars();
  InitQue();
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitVars() {
  int64_t ubSize = 1024 * 8; // after div the max num of exiting node at the same time,include 4 gate
  int64_t calcMaxSize = ubSize / sizeof(float);
  int64_t blockN = tiling->usedCoreNum;
  blockSize = 32 / sizeof(T);
  calBlockSize = 32 / sizeof(float);
  vectorCoreM = Ceil(tiling->batch, blockN);
  vectorCoreNum = Ceil(tiling->batch, vectorCoreM);
  vectorTailM = tiling->batch % vectorCoreM ? tiling->batch % vectorCoreM : vectorCoreM; 

  vectorSplitN = Ceil(tiling->hiddenSize, calcMaxSize);
  if (vectorSplitN == 1) {
    vectorBaseN = tiling->hiddenSize;
    vectorTailN = 0;
  } else {
    vectorBaseN = Ceil(Ceil(tiling->hiddenSize, vectorSplitN), calBlockSize) * calBlockSize;
    vectorTailN = tiling->hiddenSize - vectorBaseN * (vectorSplitN - 1);
  }

  vectorBaseM = ((calcMaxSize / vectorBaseN) > vectorCoreM) ? vectorCoreM : (calcMaxSize / vectorBaseN);

  vectorBaseTailM = vectorCoreM % vectorBaseM;
  vectorTailTailM = vectorTailM % vectorBaseM;

  vectorSplitM = Ceil(vectorCoreM, vectorBaseM);
  vectorTailSplitM = Ceil(vectorTailM, vectorBaseM);

  baseVector = vectorBaseM * Ceil(vectorBaseN, calBlockSize) * calBlockSize;

  rOffset = 0;
  zOffset = tiling->hiddenSize;
  nOffset = 2 * tiling->hiddenSize;
}



template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitQue() {
  pipe.InitBuffer(calcBuf, 6 * baseVector * sizeof(float));
  pipe.InitBuffer(inBuf, 6 * baseVector * sizeof(float));
  pipe.InitBuffer(outBuf, 4 * baseVector * sizeof(float));
  // Init Local Tensors
  ubLocal1 = calcBuf.Get<float>(6 * baseVector);
  ubLocal2 = ubLocal1[baseVector];
  ubLocal3 = ubLocal2[baseVector];
  ubLocal4 = ubLocal3[baseVector];
  ubLocal5 = ubLocal4[baseVector];
  ubLocal6 = ubLocal5[baseVector];

  ubInLocal1 = inBuf.Get<float>(6 * baseVector);
  ubInLocal2 = ubInLocal1[2 * baseVector];
  ubInLocal3 = ubInLocal2[2 * baseVector];

  ubOutLocal1 = outBuf.Get<float>(4 * baseVector);
  ubOutLocal2 = ubOutLocal1[2 * baseVector];
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::GetCoreIndex(TCubeTiling& param, int32_t& subKIndx, tailSize& mmTail,
                                                            int32_t kSize) {
  auto temp0 = Ceil(param.M, param.singleCoreM);
  auto temp1 = Ceil(param.N, param.singleCoreN);
  auto temp2 = Ceil(kSize, param.singleCoreK);  // 不切K, 应该=1
  if (temp0 == 0) {
    temp0 = 1;
  }
  if (temp2 == 0) {
    temp2 = 1;
  }
  auto divideKcoreNum = param.usedCoreNum / temp2;
  mmTail.mCoreIndx = (GetBlockIdx() % divideKcoreNum) % temp0;
  mmTail.nCoreIndx = (GetBlockIdx() % divideKcoreNum) / temp0;
  subKIndx = GetBlockIdx() / divideKcoreNum;  // 缺省为0
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CalcGMOffset(TCubeTiling& param, TRnnOffsets& offset, tailSize& mmTail,
                                                            int64_t cNdFormat, int32_t kSize) {
  int32_t subKIndx;
  GetCoreIndex(param, subKIndx, mmTail, kSize);
  offset.AOffset = mmTail.mCoreIndx * kSize * param.singleCoreM;
  offset.BOffset = mmTail.nCoreIndx * param.singleCoreN;
  offset.BiasOffset = mmTail.nCoreIndx * param.singleCoreN;

  mmTail.nCoreLoop = Ceil(param.N, param.singleCoreN);
  mmTail.tailSingleCoreN = param.N - (mmTail.nCoreLoop - 1) * param.singleCoreN;
  mmTail.notTailNCoreCount = mmTail.nCoreLoop - 1;
  mmTail.mCoreLoop = Ceil(param.M, param.singleCoreM);
  mmTail.tailSingleCoreM = param.M - (mmTail.mCoreLoop - 1) * param.singleCoreM;
  mmTail.notTailMCoreCount = mmTail.mCoreLoop - 1;

  if (cNdFormat == 1) {
    offset.COffset = mmTail.mCoreIndx * param.N * param.singleCoreM + mmTail.nCoreIndx * param.singleCoreN;
  }
}


template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitGlobalBuffers() {
  CalcGMOffset(gradLayerOutMMTiling, gradLayerOutOffsets, gradLayerTail, 1, static_cast<int32_t>(tiling->hiddenSize * GRU_GATE_SIZE));
  CalcGMOffset(gradWiLayerMMTiling, gradWiLayerOffsets, gradWiLayerTail, 1, static_cast<int32_t>(tiling->timeStep * tiling->batch));
  CalcGMOffset(gradWhMMTiling, gradWhOffsets, gradWhTail, 1, static_cast<int32_t>(tiling->timeStep * tiling->batch));
  CalcGMOffset(gradHSeqMMTiling, gradHSeqOffsets, gradHSeqTail, 1, static_cast<int32_t>(tiling->hiddenSize * GRU_GATE_SIZE));

  oneCellSize = tiling->batch * tiling->hiddenSize;
  allCellSize = oneCellSize * GRU_GATE_SIZE;
  oneLayerOutputSize = tiling->timeStep * tiling->batch * tiling->hiddenSize;

  oriGradInputOffsets = gradInputOffsets;
  oriGradLayerOutOffsets = gradLayerOutOffsets;
  oriGradWi0Offsets = gradWi0Offsets;

  oriGradWiLayerOffsets = gradWiLayerOffsets;
  oriGradWhOffsets = gradWhOffsets;
  oriGradHSeqOffsets = gradHSeqOffsets;

  outputGm.gradLayerInput.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_input));

  outputGm.gradWeightsIhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_weights_ih));
  
  outputGm.gradWeightsHhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_weights_hh));

  inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.input));
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitLayerBuffers(int64_t l) {
    inputGm.weightInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.ih_weight));
    inputGm.weightHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.hh_weight + l * tiling->hiddenSize * tiling->hiddenSize * GRU_GATE_SIZE * sizeof(T))
    );

    outputGm.layerDGatesHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.d_gates_ih + l * oneLayerOutputSize * GRU_GATE_SIZE * sizeof(T)));

    outputGm.layerDGatesHhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.d_gates_hh + l * oneLayerOutputSize * GRU_GATE_SIZE * sizeof(T)));

    inputGm.layerHPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.h_prev + l * oneLayerOutputSize * sizeof(T)));

    inputGm.GradNextHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_hn + l * oneCellSize * sizeof(T)));

    outputGm.gradHPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_h0 + l * oneCellSize * sizeof(T)));

    outputGm.dhDhPrevGm = outputGm.gradHPrevGm;
  
    outputGm.gradWeightsBiGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_weights_bi + l * tiling->hiddenSize * GRU_GATE_SIZE * sizeof(T)));
    outputGm.gradWeightsBhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gmAddr.grad_weights_bh + l * tiling->hiddenSize * GRU_GATE_SIZE * sizeof(T)));
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitLayerTimeStepBuffersStart(int64_t l, int64_t t) {
    outputGm.gradLayerOutputs.SetGlobalBuffer(
      reinterpret_cast<__gm__ T*>(gmAddr.grad_output + t * oneCellSize * sizeof(T)));

    inputGm.outZGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
        gmAddr.z + (l * oneLayerOutputSize + t * oneCellSize) * sizeof(T)));

    inputGm.outRGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
        gmAddr.r + (l * oneLayerOutputSize + t * oneCellSize) * sizeof(T))); 

    inputGm.outNGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
        gmAddr.n + (l * oneLayerOutputSize + t * oneCellSize) * sizeof(T))); 

    inputGm.outN2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
        gmAddr.n2 + (l * oneLayerOutputSize + t * oneCellSize) * sizeof(T)));
    
    inputGm.seqHPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.h_prev + (l * oneLayerOutputSize + t * oneCellSize) * sizeof(T)));

    outputGm.layerSeqDGatesHiGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.d_gates_ih + (l * oneLayerOutputSize * GRU_GATE_SIZE + t * allCellSize) * sizeof(T)));

    outputGm.layerSeqDGatesHhGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
      gmAddr.d_gates_hh + (l * oneLayerOutputSize * GRU_GATE_SIZE + t * allCellSize) * sizeof(T)));
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::InitLayerTimeStepBuffersEnd(int64_t l, int64_t t) {
   inputGm.GradNextHGm = outputGm.gradHPrevGm;
}

template <typename T>
__aicore__ inline int64_t GruGardMmSplitNDNDFP32<T>::Ceil(int64_t x, int64_t y) {
  return (x + y - 1) / y;
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::Process() {
    ProcessLayer(0);
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessLayer(int64_t l) {
    InitLayerBuffers(l);
    for (int64_t tIdx = tiling->timeStep - 1; tIdx >= 0; --tIdx) {
      InitLayerTimeStepBuffersStart(l, tIdx);
      ProcessVector(tIdx);
      SyncAll();
      ProcessTimeStepHPrevMM(tIdx);
      SyncAll();
      InitLayerTimeStepBuffersEnd(l, tIdx);
    }

    ProcessGradLayerOutMM(l);
    SyncAll();
    ProcessGradWiLayerMM(l);
    SyncAll();
    ProcessGradWHLayerMM();
    SyncAll();
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessTimeStepHPrevMM(int64_t tIdx) {
  if (GetBlockIdx() < gradHSeqMMTiling.usedCoreNum) {
    gradHSeqOffsets.COffset = oriGradHSeqOffsets.COffset;
    gradHSeqMM.SetTensorA(outputGm.layerSeqDGatesHhGm[gradHSeqOffsets.AOffset]);
    gradHSeqMM.SetTensorB(inputGm.weightHiddenGm[gradHSeqOffsets.BOffset]);

    if (gradHSeqTail.nCoreIndx == gradHSeqTail.notTailNCoreCount && gradHSeqTail.mCoreIndx == gradHSeqTail.notTailMCoreCount) {
      gradHSeqMM.SetTail(gradHSeqTail.tailSingleCoreM, gradHSeqTail.tailSingleCoreN);
    } else if (gradHSeqTail.nCoreIndx == gradHSeqTail.notTailNCoreCount) {
      gradHSeqMM.SetTail(gradHSeqMMTiling.singleCoreM, gradHSeqTail.tailSingleCoreN);
    } else if (gradHSeqTail.mCoreIndx == gradHSeqTail.notTailMCoreCount) {
      gradHSeqMM.SetTail(gradHSeqTail.tailSingleCoreM, gradHSeqMMTiling.singleCoreN);
    }
    gradHSeqMM.IterateAll(outputGm.gradHPrevGm[gradHSeqOffsets.COffset], true);
    gradHSeqMM.End();
  }

}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessGradLayerOutMM(int64_t l) {
  if (GetBlockIdx() < gradLayerOutMMTiling.usedCoreNum) {
    gradLayerOutMM.SetTensorA(outputGm.layerDGatesHiGm[gradLayerOutOffsets.AOffset]);
    gradLayerOutMM.SetTensorB(inputGm.weightInputGm[gradLayerOutOffsets.BOffset]);

    if (gradLayerTail.nCoreIndx == gradLayerTail.notTailNCoreCount && gradLayerTail.mCoreIndx == gradLayerTail.notTailMCoreCount) {
      gradLayerOutMM.SetTail(gradLayerTail.tailSingleCoreM, gradLayerTail.tailSingleCoreN);
    } else if (gradLayerTail.nCoreIndx == gradLayerTail.notTailNCoreCount) {
      gradLayerOutMM.SetTail(gradLayerOutMMTiling.singleCoreM, gradLayerTail.tailSingleCoreN);
    } else if (gradLayerTail.mCoreIndx == gradLayerTail.notTailMCoreCount) {
      gradLayerOutMM.SetTail(gradLayerTail.tailSingleCoreM, gradLayerOutMMTiling.singleCoreN);
    }
    gradLayerOutMM.IterateAll(outputGm.gradLayerInput[gradLayerOutOffsets.COffset], false);
    gradLayerOutMM.End();
  }

}


template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessGradWiLayerMM(int64_t l) {
  if (GetBlockIdx() < gradWiLayerMMTiling.usedCoreNum) {
    gradWiLayerMM.SetTensorA(outputGm.layerDGatesHiGm[gradWiLayerOffsets.AOffset / gradWiLayerMMTiling.Ka], true);
    gradWiLayerMM.SetTensorB(inputGm.xGm[gradWiLayerOffsets.BOffset]);

    if (gradWiLayerTail.nCoreIndx == gradWiLayerTail.notTailNCoreCount && gradWiLayerTail.mCoreIndx == gradWiLayerTail.notTailMCoreCount) {
      gradWiLayerMM.SetTail(gradWiLayerTail.tailSingleCoreM, gradWiLayerTail.tailSingleCoreN);
    } else if (gradWiLayerTail.nCoreIndx == gradWiLayerTail.notTailNCoreCount) {
      gradWiLayerMM.SetTail(gradWiLayerMMTiling.singleCoreM, gradWiLayerTail.tailSingleCoreN);
    } else if (gradWiLayerTail.mCoreIndx == gradWiLayerTail.notTailMCoreCount) {
      gradWiLayerMM.SetTail(gradWiLayerTail.tailSingleCoreM, gradWiLayerMMTiling.singleCoreN);
    }
    gradWiLayerMM.IterateAll(outputGm.gradWeightsIhGm[gradWiLayerOffsets.COffset], false);
    gradWiLayerMM.End();
  }

}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessGradWHLayerMM() {
  if (GetBlockIdx() < gradWhMMTiling.usedCoreNum) {
    gradWhMM.SetTensorA(outputGm.layerDGatesHhGm[gradWhOffsets.AOffset / gradWhMMTiling.Ka], true);
    gradWhMM.SetTensorB(inputGm.layerHPrevGm[gradWhOffsets.BOffset]);

    if (gradWhTail.nCoreIndx == gradWhTail.notTailNCoreCount && gradWhTail.mCoreIndx == gradWhTail.notTailMCoreCount) {
      gradWhMM.SetTail(gradWhTail.tailSingleCoreM, gradWhTail.tailSingleCoreN);
    } else if (gradWhTail.nCoreIndx == gradWhTail.notTailNCoreCount) {
      gradWhMM.SetTail(gradWhMMTiling.singleCoreM, gradWhTail.tailSingleCoreN);
    } else if (gradWhTail.mCoreIndx == gradWhTail.notTailMCoreCount) {
      gradWhMM.SetTail(gradWhTail.tailSingleCoreM, gradWhMMTiling.singleCoreN);
    }
    gradWhMM.IterateAll(outputGm.gradWeightsHhGm[gradWhOffsets.COffset], false);
    gradWhMM.End();
  }

}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessVector(int64_t tIdx) {
  auto mCoreIndex = GetBlockIdx();
  if (mCoreIndex < vectorCoreNum) {
    auto coreLoopM = vectorSplitM;
    if (mCoreIndex == vectorCoreNum - 1) {
      // Calc the last core.
      coreLoopM = vectorTailSplitM;
    }
    int64_t offset = tIdx * allCellSize;
    uint8_t ping = 0;
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);

    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    for (int64_t j = 0; j < coreLoopM; ++j) {
      for (int64_t k = 0; k < vectorSplitN; ++k) {
        ProcessVectorOnce(ping, tIdx, j, k);
        ping = 1 - ping;
      }
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);

    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
  }
}


template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::ProcessVectorOnce(uint8_t ping, int64_t tIdx, int64_t mIdx, int64_t nIdx) {
  blockIdx = GetBlockIdx();
  // get n size
  if ((vectorTailN > 0) && (nIdx == vectorSplitN - 1)) {
    calcN = vectorTailN;
  } else {
    calcN = vectorBaseN;
  }
  // get m size
  calcM = vectorBaseM;
  if ((blockIdx < vectorCoreNum - 1) && (vectorBaseTailM > 0) && (mIdx == vectorSplitM - 1)) {
    // Calc block's m_size in the base core last block.
    calcM = vectorBaseTailM;
  }
  if ((blockIdx == vectorCoreNum - 1) &&
      (vectorTailTailM > 0) && (mIdx == vectorTailSplitM - 1)) {
    // Calc block's m_size in the last core last block.
    calcM = vectorTailTailM;
  }

  // get calc once block size
  calcSize = calcM * calcN;
  calcSizeAlign = calcM * Ceil(calcN, calBlockSize) * calBlockSize;
  calcNAlign = Ceil(calcN, calBlockSize) * calBlockSize;

  dataCopyInParams.blockCount = calcM;
  dataCopyInParams.blockLen = calcN * sizeof(T);
  dataCopyInParams.srcStride = (tiling->hiddenSize - calcN) * sizeof(T);
  dataCopyInParams.dstStride = 0;

  padCopyInParams.isPad = false;
  padCopyInParams.leftPadding = 0;
  padCopyInParams.rightPadding = Ceil(calcN, blockSize) * blockSize - calcN;
  padCopyInParams.paddingValue = 0;

  dataCopyOutGateParams.blockCount = calcM;
  dataCopyOutGateParams.blockLen = calcN * sizeof(T);
  dataCopyOutGateParams.srcStride = 0;
  dataCopyOutGateParams.dstStride = (tiling->hiddenSize * GRU_GATE_SIZE - calcN) * sizeof(T);

  dataCopyOutCellParams.blockCount = calcM;
  dataCopyOutCellParams.blockLen = calcN * sizeof(T);
  dataCopyOutCellParams.srcStride = 0;
  dataCopyOutCellParams.dstStride = (tiling->hiddenSize - calcN) * sizeof(T);

  dataCopyOutBiasParams.blockCount = 1;
  dataCopyOutBiasParams.blockLen = calcN * sizeof(T);
  dataCopyOutBiasParams.srcStride = 0;
  dataCopyOutBiasParams.dstStride = 0;

  PipeBarrier<PIPE_V>();

  auto grad_h_new = ubLocal1;
  auto dh_dz = ubLocal2;
  auto dh_dn = ubLocal3;
  auto dh_dh_prev = ubLocal4;
  auto dtanh = ubLocal5;
  auto dn_dn1 = dtanh;
  auto dn_dn2 = dh_dn;
  auto zz = ubLocal6;

  auto dsigmoid_z = grad_h_new;
  auto dn_dr = grad_h_new;
  auto dsigmoid_r = dh_dz;
  auto rr = zz;

  auto inbuf1 = ubInLocal1[ping * baseVector];
  auto inbuf2 = ubInLocal2[ping * baseVector];
  auto inbuf3 = ubInLocal3[ping * baseVector];

  auto outbuf1 = ubOutLocal1[ping * baseVector];
  auto outbuf2 = ubOutLocal2[ping * baseVector];

  WaitFlag<HardEvent::V_MTE2>(ping);
  CopyIn(inbuf1, outputGm.gradLayerOutputs, tIdx, mIdx, nIdx);
  CopyIn(inbuf2, inputGm.GradNextHGm, tIdx, mIdx, nIdx);
  SetFlag<HardEvent::MTE2_V>(ping);
  WaitFlag<HardEvent::MTE2_V>(ping);
  Add(grad_h_new, inbuf1, inbuf2, calcSizeAlign);
  SetFlag<HardEvent::V_MTE2>(ping);

  WaitFlag<HardEvent::V_MTE2>(ping);
  CopyIn(inbuf1, inputGm.seqHPrevGm, tIdx, mIdx, nIdx);
  CopyIn(inbuf2, inputGm.outNGm, tIdx, mIdx, nIdx);
  CopyIn(inbuf3, inputGm.outZGm, tIdx, mIdx, nIdx);
  SetFlag<HardEvent::MTE2_V>(ping);
  WaitFlag<HardEvent::MTE2_V>(ping);
  Sub(dh_dz, inbuf1, inbuf2, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Mul(dh_dz, dh_dz, grad_h_new, calcSizeAlign);

  Mul(dh_dh_prev, grad_h_new, inbuf3, calcSizeAlign);
  Sub(dh_dn, grad_h_new, dh_dh_prev, calcSizeAlign);
  
  Mul(dtanh, inbuf2, inbuf2, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Mul(dtanh, dtanh, dh_dn, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Sub(dtanh, dh_dn, dtanh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  
  Mul(zz, inbuf3, inbuf3, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Sub(zz, inbuf3, zz, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Mul(dsigmoid_z, dh_dz, zz, calcSizeAlign);
  SetFlag<HardEvent::V_MTE2>(ping);

  WaitFlag<HardEvent::MTE3_V>(ping);
  Adds(outbuf1, dh_dh_prev, T(0.f), calcSizeAlign);
  Adds(outbuf2, dsigmoid_z, T(0.f), calcSizeAlign);
  SetFlag<HardEvent::V_MTE3>(ping);
  WaitFlag<HardEvent::V_MTE3>(ping);
  CopyOutCell(outputGm.dhDhPrevGm, outbuf1, tIdx, mIdx, nIdx);
  CopyOutGate(outputGm.layerSeqDGatesHiGm, outbuf2, tIdx, mIdx, nIdx, zOffset);
  CopyOutGate(outputGm.layerSeqDGatesHhGm, outbuf2, tIdx, mIdx, nIdx, zOffset);
  SetFlag<HardEvent::MTE3_V>(ping);

  WaitFlag<HardEvent::MTE3_V>(ping);
  Duplicate(outbuf1, T(0.f), calcNAlign);
  for (int32_t i = 0; i < calcM; ++i) {
      Add(outbuf1, outbuf1, dsigmoid_z[calcNAlign * i], calcNAlign);
  }
  SetFlag<HardEvent::V_MTE3>(ping);
  WaitFlag<HardEvent::V_MTE3>(ping);
  CopyOutBiasHi(outbuf1, tIdx, mIdx, nIdx, zOffset);
  CopyOutBiasHh(outbuf1, tIdx, mIdx, nIdx, zOffset);
  SetFlag<HardEvent::MTE3_V>(ping);


  WaitFlag<HardEvent::V_MTE2>(ping);
  CopyIn(inbuf1, inputGm.outRGm, tIdx, mIdx, nIdx);
  CopyIn(inbuf2, inputGm.outN2Gm, tIdx, mIdx, nIdx);
  SetFlag<HardEvent::MTE2_V>(ping);
  WaitFlag<HardEvent::MTE2_V>(ping);  
  Mul(dn_dn2, dtanh, inbuf1, calcSizeAlign);
  Mul(dn_dr, dtanh, inbuf2, calcSizeAlign);
  
  Mul(rr, inbuf1, inbuf1, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Sub(rr, inbuf1, rr, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Mul(dsigmoid_r, dn_dr, rr, calcSizeAlign);
  SetFlag<HardEvent::V_MTE2>(ping);


  WaitFlag<HardEvent::MTE3_V>(ping);
  Adds(outbuf1, dn_dn1, T(0.f), calcSizeAlign);
  Adds(outbuf2, dn_dn2, T(0.f), calcSizeAlign);
  SetFlag<HardEvent::V_MTE3>(ping);
  WaitFlag<HardEvent::V_MTE3>(ping);
  CopyOutGate(outputGm.layerSeqDGatesHiGm, outbuf1, tIdx, mIdx, nIdx, nOffset);
  CopyOutGate(outputGm.layerSeqDGatesHhGm, outbuf2, tIdx, mIdx, nIdx, nOffset);
  SetFlag<HardEvent::MTE3_V>(ping);

  WaitFlag<HardEvent::MTE3_V>(ping);
  Duplicate(outbuf1, T(0.f), calcNAlign);
  Duplicate(outbuf2, T(0.f), calcNAlign);
  for (int32_t i = 0; i < calcM; ++i) {
      Add(outbuf1, outbuf1, dn_dn1[calcNAlign * i], calcNAlign);
      Add(outbuf2, outbuf2, dn_dn2[calcNAlign * i], calcNAlign);
  }
  SetFlag<HardEvent::V_MTE3>(ping);
  WaitFlag<HardEvent::V_MTE3>(ping);
  CopyOutBiasHi(outbuf1, tIdx, mIdx, nIdx, nOffset);
  CopyOutBiasHh(outbuf2, tIdx, mIdx, nIdx, nOffset);
  SetFlag<HardEvent::MTE3_V>(ping);



  WaitFlag<HardEvent::MTE3_V>(ping);
  Adds(outbuf1, dsigmoid_r, T(0.f), calcSizeAlign);
  Duplicate(outbuf2, T(0.f), calcNAlign);
  for (int32_t i = 0; i < calcM; ++i) {
      Add(outbuf2, outbuf2, dsigmoid_r[calcNAlign * i], calcNAlign);
  }
  SetFlag<HardEvent::V_MTE3>(ping);
  WaitFlag<HardEvent::V_MTE3>(ping);
  CopyOutGate(outputGm.layerSeqDGatesHiGm, outbuf1, tIdx, mIdx, nIdx, rOffset);
  CopyOutGate(outputGm.layerSeqDGatesHhGm, outbuf1, tIdx, mIdx, nIdx, rOffset);
  CopyOutBiasHi(outbuf2, tIdx, mIdx, nIdx, rOffset);
  CopyOutBiasHh(outbuf2, tIdx, mIdx, nIdx, rOffset);
  SetFlag<HardEvent::MTE3_V>(ping);
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CopyIn(LocalTensor<T>& dstUb, GlobalTensor<T>& mixGm, int64_t tIdx, int64_t mIdx, int64_t nIdx) {
  int64_t offset = blockIdx * vectorCoreM * tiling->hiddenSize + mIdx * vectorBaseM * tiling->hiddenSize +
                    nIdx * vectorBaseN;
  DataCopyPad(dstUb, mixGm[offset], dataCopyInParams, padCopyInParams);
}


template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CopyOutGate(
  GlobalTensor<T>& gm, LocalTensor<T>& ub, int64_t tIdx,int64_t mIdx, int64_t nIdx, int64_t gateOffset
) {
  int64_t offset = gateOffset + blockIdx * vectorCoreM * tiling->hiddenSize * GRU_GATE_SIZE +
            mIdx * vectorBaseM * tiling->hiddenSize * GRU_GATE_SIZE +
            nIdx * vectorBaseN;
  
  DataCopyPad(gm[offset], ub, dataCopyOutGateParams);
}


template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CopyOutCell(
  GlobalTensor<T>& gm, LocalTensor<T>& ub, int64_t tIdx, int64_t mIdx, int64_t nIdx
) {
  int64_t offset = blockIdx * vectorCoreM * tiling->hiddenSize + mIdx * vectorBaseM * tiling->hiddenSize +
                    nIdx * vectorBaseN;

  DataCopyPad(gm[offset], ub, dataCopyOutCellParams);
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CopyOutBiasHi(
  LocalTensor<T>& outLocal, int64_t tIdx, int64_t mIdx, int64_t nIdx, int64_t gateOffset
) {
  int64_t offset = gateOffset  + nIdx * vectorBaseN;
  SetAtomicAdd<T>();
  DataCopyPad(outputGm.gradWeightsBiGm[offset], outLocal, dataCopyOutBiasParams);
  SetAtomicNone();
}

template <typename T>
__aicore__ inline void GruGardMmSplitNDNDFP32<T>::CopyOutBiasHh(
  LocalTensor<T>& outLocal, int64_t tIdx, int64_t mIdx, int64_t nIdx, int64_t gateOffset) {
  int64_t offset = gateOffset  + nIdx * vectorBaseN;
  SetAtomicAdd<T>();
  DataCopyPad(outputGm.gradWeightsBhGm[offset], outLocal, dataCopyOutBiasParams);
  SetAtomicNone();
}