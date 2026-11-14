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
 * \file GruFP32.cpp
 * \brief
 */
#include "GruFp32.h"

using namespace AscendC;

template <typename T>
__aicore__ inline int64_t GruMmSplitNDNDFP32<T>::Ceil(int64_t x, int64_t y) {
  return (x + y - 1) / y;
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::Init(
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias,
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR outputY, GM_ADDR outputHn, const GruTilingData* __restrict rnnTiling, GM_ADDR workspace
  ) {
  tiling = rnnTiling;
  inputMMTiling = tiling->inputMMParam;
  hiddenMMTiling = tiling->hiddenMMParam;
  InitBuffers(input, h0, ih_weight, hh_weight, ih_bias, hh_bias, h_prev, z, r, n, n2, outputY, outputHn, workspace);
  InitVars();
  InitQue();
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::InitQue() {
  pipe.InitBuffer(qidVecIn, 1, baseVector * sizeof(float));
  pipe.InitBuffer(qidVecInHh, 1, baseVector * sizeof(float));
  pipe.InitBuffer(qidVecOut, 1, baseVector * sizeof(T));
  pipe.InitBuffer(calcBuf, 3 * baseVector * sizeof(float));
  // Init Local Tensors
  ubLocal1 = calcBuf.Get<float>(3 * baseVector);
  ubLocal2 = ubLocal1[baseVector];
  ubLocal3 = ubLocal2[baseVector];
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::GetCoreIndex(TCubeTiling& param, int32_t& subKIndx, tailSize& mmTail,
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
__aicore__ inline void GruMmSplitNDNDFP32<T>::CalcGMOffset(TCubeTiling& param, TRnnOffsets& offset, tailSize& mmTail,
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
__aicore__ inline void GruMmSplitNDNDFP32<T>::InitBuffers(
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias,
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR outputY, GM_ADDR outputHn, GM_ADDR workspace
  ) {
  CalcGMOffset(hiddenMMTiling, hiddenOffsets, hiddenTail, 1, static_cast<int32_t>(tiling->hiddenSize));
  CalcGMOffset(inputMMTiling, inputOffsets, inputTail, 1, static_cast<int32_t>(tiling->inputSize));
  oneCellSize = tiling->batch * tiling->hiddenSize;
  allCellSize = oneCellSize * GRU_GATE_SIZE;
  oriHiddenOffsets = hiddenOffsets;
  oriInputOffsets = inputOffsets;

  inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input),
                              tiling->timeStep * tiling->batch * tiling->inputSize);
  inputGm.weightInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ih_weight),
                                   tiling->inputSize * GRU_GATE_SIZE * tiling->hiddenSize);
  inputGm.weightHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(hh_weight),
                                         tiling->hiddenSize * GRU_GATE_SIZE * tiling->hiddenSize);
                                  
  inputGm.ihBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ih_bias), GRU_GATE_SIZE * tiling->hiddenSize);
  inputGm.hhBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(hh_bias), GRU_GATE_SIZE * tiling->hiddenSize);

  inputGm.initHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h0), tiling->batch * tiling->hiddenSize);

  outputGm.outHPrevGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h_prev), tiling->timeStep * tiling->batch * tiling->hiddenSize);
  outputGm.outZGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), tiling->timeStep * tiling->batch * tiling->hiddenSize);
  outputGm.outRGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(r), tiling->timeStep * tiling->batch * tiling->hiddenSize);
  outputGm.outNGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(n), tiling->timeStep * tiling->batch * tiling->hiddenSize);
  outputGm.outN2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(n2), tiling->timeStep * tiling->batch * tiling->hiddenSize);

  outputGm.outYGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputY),
                                  tiling->timeStep * tiling->batch * tiling->hiddenSize);
  outputGm.outHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputHn),
                                  tiling->batch * tiling->hiddenSize);

  outputGm.ihWorkspace.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace),
                                     tiling->timeStep * tiling->batch * GRU_GATE_SIZE * tiling->hiddenSize);

  outputGm.hhWorkspace.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(
    workspace + tiling->timeStep * tiling->batch * GRU_GATE_SIZE * tiling->hiddenSize * sizeof(T)),
                                     tiling->batch * GRU_GATE_SIZE * tiling->hiddenSize);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::InitVars() {
  int64_t ubSize = 16384; // after div the max num of exiting node at the same time,include 4 gate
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
__aicore__ inline void GruMmSplitNDNDFP32<T>::ProcessInputMM() {
  if (GetBlockIdx() < inputMMTiling.usedCoreNum) {
    inputMM.SetTensorA(inputGm.xGm[inputOffsets.AOffset]);
    inputMM.SetTensorB(inputGm.weightInputGm[inputOffsets.BOffset * inputMMTiling.Kb], true);
    inputMM.SetBias(inputGm.ihBiasGm[inputOffsets.BOffset]);

    if (inputTail.nCoreIndx == inputTail.notTailNCoreCount && inputTail.mCoreIndx == inputTail.notTailMCoreCount) {
      inputMM.SetTail(inputTail.tailSingleCoreM, inputTail.tailSingleCoreN);
    } else if (inputTail.nCoreIndx == inputTail.notTailNCoreCount) {
      inputMM.SetTail(inputMMTiling.singleCoreM, inputTail.tailSingleCoreN);
    } else if (inputTail.mCoreIndx == inputTail.notTailMCoreCount) {
      inputMM.SetTail(inputTail.tailSingleCoreM, inputMMTiling.singleCoreN);
    }
    inputMM.IterateAll(outputGm.ihWorkspace[inputOffsets.COffset], false);
  }
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::ProcessHiddenMM(int64_t tIdx) {
  if (GetBlockIdx() < hiddenMMTiling.usedCoreNum) {
    hiddenMM.SetTensorA(inputGm.initHGm[hiddenOffsets.AOffset]);
    hiddenMM.SetTensorB(inputGm.weightHiddenGm[hiddenOffsets.BOffset * hiddenMMTiling.Kb], true);
    hiddenMM.SetBias(inputGm.hhBiasGm[hiddenOffsets.BOffset]);
    if (hiddenTail.nCoreIndx == hiddenTail.notTailNCoreCount && hiddenTail.mCoreIndx == hiddenTail.notTailMCoreCount) {
      hiddenMM.SetTail(hiddenTail.tailSingleCoreM, hiddenTail.tailSingleCoreN);
    } else if (hiddenTail.nCoreIndx == hiddenTail.notTailNCoreCount) {
      hiddenMM.SetTail(hiddenMMTiling.singleCoreM, hiddenTail.tailSingleCoreN);
    } else if (hiddenTail.mCoreIndx == hiddenTail.notTailMCoreCount) {
      hiddenMM.SetTail(hiddenTail.tailSingleCoreM, hiddenMMTiling.singleCoreN);
    }
    hiddenMM.IterateAll(outputGm.hhWorkspace[hiddenOffsets.COffset], false);
  }
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyGate(LocalTensor<T>& ub, GlobalTensor<T>& gm, int64_t mIdx,
                                                        int64_t nIdx, int64_t gateOffset) {
  DataCopyParams dataCopyParams;
  dataCopyParams.blockCount = calcM;
  dataCopyParams.blockLen = calcN * sizeof(T);
  dataCopyParams.srcStride = (GRU_GATE_SIZE * tiling->hiddenSize - calcN) * sizeof(T);
  dataCopyParams.dstStride = 0;

  DataCopyPadParams padParams;
  padParams.isPad = false;
  padParams.leftPadding = 0;
  padParams.rightPadding = Ceil(calcN, blockSize) * blockSize - calcN;
  padParams.paddingValue = 0;

  DataCopyPad(ub,
              gm[gateOffset + blockIdx * vectorCoreM * tiling->hiddenSize * GRU_GATE_SIZE +
                 mIdx * vectorBaseM * tiling->hiddenSize * GRU_GATE_SIZE +
                 nIdx * vectorBaseN],
              dataCopyParams,
              padParams);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyHH(LocalTensor<T>& ub, GlobalTensor<T>& gm, int64_t mIdx,
                                                        int64_t nIdx, int64_t gateOffset) {
  DataCopyParams dataCopyParams;
  dataCopyParams.blockCount = calcM;
  dataCopyParams.blockLen = calcN * sizeof(T);
  dataCopyParams.srcStride = (1 * tiling->hiddenSize - calcN) * sizeof(T);
  dataCopyParams.dstStride = 0;

  DataCopyPadParams padParams;
  padParams.isPad = false;
  padParams.leftPadding = 0;
  padParams.rightPadding = Ceil(calcN, blockSize) * blockSize - calcN;
  padParams.paddingValue = 0;

  DataCopyPad(ub,
              gm[gateOffset + blockIdx * vectorCoreM * tiling->hiddenSize * 1 +
                 mIdx * vectorBaseM * tiling->hiddenSize * 1 +
                 nIdx * vectorBaseN],
              dataCopyParams,
              padParams);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyWithSigmoid(LocalTensor<T>& dstUb, GlobalTensor<T>& mixGm,
                                                               int64_t mIdx, int64_t nIdx, int64_t gateOffset) {
  LocalTensor<T> ubLocalIn = qidVecIn.AllocTensor<T>();
  CopyGate(ubLocalIn, mixGm, mIdx, nIdx, gateOffset);
  ubLocalIn = qidVecIn.DeQue<T>();
  Sigmoid(dstUb, ubLocalIn, calcSizeAlign);
  qidVecIn.FreeTensor(ubLocalIn);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyWithSigmoidAddBias(LocalTensor<float>& dstUb, GlobalTensor<float>& mixGm,
                                                               int64_t mIdx, int64_t nIdx, int64_t gateOffset) {
  LocalTensor<float> ubLocalIn = qidVecIn.AllocTensor<float>();
  CopyGate(ubLocalIn, mixGm, mIdx, nIdx, gateOffset);
  ubLocalIn = qidVecIn.DeQue<float>();
  PipeBarrier<PIPE_V>();
  Sigmoid(dstUb, ubLocalIn, calcSizeAlign);
  qidVecIn.FreeTensor(ubLocalIn);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyWithTanh(LocalTensor<T>& dstUb, GlobalTensor<T>& mixGm,
                                                            int64_t mIdx, int64_t nIdx, int64_t gateOffset) {
  LocalTensor<T> ubLocalIn = qidVecIn.AllocTensor<T>();
  CopyGate(ubLocalIn, mixGm, mIdx, nIdx, gateOffset);
  ubLocalIn = qidVecIn.DeQue<T>();
  Tanh(dstUb, ubLocalIn, calcSizeAlign);
  qidVecIn.FreeTensor(ubLocalIn);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyWithMul(LocalTensor<T>& dstUb, LocalTensor<T>& other,
                                                           GlobalTensor<T>& mixGm, int64_t mIdx, int64_t nIdx) {
  LocalTensor<T> ubLocalIn = qidVecIn.AllocTensor<T>();
  DataCopyParams dataCopyParams;
  dataCopyParams.blockCount = calcM;
  dataCopyParams.blockLen = calcN * sizeof(T);
  dataCopyParams.srcStride = (tiling->hiddenSize - calcN) * sizeof(T);
  dataCopyParams.dstStride = 0;

  DataCopyPadParams padParams;
  padParams.isPad = false;
  padParams.leftPadding = 0;
  padParams.rightPadding = Ceil(calcN, blockSize) * blockSize - calcN;
  padParams.paddingValue = 0;

  DataCopyPad(ubLocalIn,
              mixGm[blockIdx * vectorCoreM * tiling->hiddenSize + mIdx * vectorBaseM * tiling->hiddenSize +
                    nIdx * vectorBaseN],
              dataCopyParams,
              padParams);
  qidVecIn.EnQue(ubLocalIn);
  ubLocalIn = qidVecIn.DeQue<T>();
  Mul(dstUb, ubLocalIn, other, calcSizeAlign);
  qidVecIn.FreeTensor(ubLocalIn);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyInHC(LocalTensor<T>& dstUb, GlobalTensor<T>& mixGm, int64_t tIdx, int64_t mIdx, int64_t nIdx) {
  LocalTensor<T> ubLocalIn = qidVecIn.AllocTensor<T>();
  DataCopyParams dataCopyParams;
  dataCopyParams.blockCount = calcM;
  dataCopyParams.blockLen = calcN * sizeof(T);
  dataCopyParams.srcStride = (tiling->hiddenSize - calcN) * sizeof(T);
  dataCopyParams.dstStride = 0;

  DataCopyPadParams padParams;
  padParams.isPad = false;
  padParams.leftPadding = 0;
  padParams.rightPadding = Ceil(calcN, blockSize) * blockSize - calcN;
  padParams.paddingValue = 0;

  DataCopyPad(ubLocalIn,
              mixGm[blockIdx * vectorCoreM * tiling->hiddenSize + mIdx * vectorBaseM * tiling->hiddenSize +
                    nIdx * vectorBaseN],
              dataCopyParams,
              padParams);
  qidVecIn.EnQue(ubLocalIn);
  ubLocalIn = qidVecIn.DeQue<T>();
  PipeBarrier<PIPE_V>();
  Adds(dstUb, ubLocalIn, (float)0.0, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  qidVecIn.FreeTensor(ubLocalIn);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::CopyOutput(GlobalTensor<T>& gm, LocalTensor<T>& ub, int64_t tIdx,
                                                          int64_t mIdx, int64_t nIdx) {
  LocalTensor<T> outLocal = qidVecOut.AllocTensor<T>();
  PipeBarrier<PIPE_V>();
  Muls(outLocal, ub, (float)1.0, calcSizeAlign);
  qidVecOut.EnQue(outLocal);
  outLocal = qidVecOut.DeQue<T>();
  int64_t offset;
  offset = tIdx * tiling->batch * tiling->hiddenSize +
            blockIdx * vectorCoreM * tiling->hiddenSize +
            mIdx * vectorBaseM * tiling->hiddenSize +
            nIdx * vectorBaseN;
  DataCopyParams dataCopyParams;
  dataCopyParams.blockCount = calcM;
  dataCopyParams.blockLen = calcN * sizeof(T);
  dataCopyParams.srcStride = 0;
  dataCopyParams.dstStride = (tiling->hiddenSize - calcN) * sizeof(T);

  DataCopyPadParams padParams;
  padParams.isPad = false;
  padParams.leftPadding = 0;
  padParams.rightPadding = 0;
  padParams.paddingValue = 0;
  
  DataCopyPad(gm[offset], outLocal, dataCopyParams);
  qidVecOut.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::ProcessVectorOnce(int64_t tIdx, int64_t mIdx, int64_t nIdx,
                                                                 AscendC::GlobalTensor<T>& mixIhGm, AscendC::GlobalTensor<T>& mixhhGm) {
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

  PipeBarrier<PIPE_V>();
  
  auto rSigmoid = ubLocal1;
  LocalTensor<float> ubLocalIn = qidVecIn.AllocTensor<float>();
  LocalTensor<float> ubLocalInHh = qidVecInHh.AllocTensor<float>();
  
  CopyGate(ubLocalIn, mixIhGm, mIdx, nIdx, rOffset);
  qidVecIn.EnQue(ubLocalIn);
  
  CopyGate(ubLocalInHh, mixhhGm, mIdx, nIdx, rOffset);
  qidVecInHh.EnQue(ubLocalInHh);
  
  ubLocalIn = qidVecIn.DeQue<float>();
  ubLocalInHh = qidVecInHh.DeQue<float>();

  Add(rSigmoid, ubLocalIn, ubLocalInHh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Sigmoid(rSigmoid, rSigmoid, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  CopyOutput(outputGm.outRGM, rSigmoid, tIdx, mIdx, nIdx);

  qidVecIn.FreeTensor(ubLocalIn);
  qidVecInHh.FreeTensor(ubLocalInHh);

  auto zSigmoid = ubLocal2;
  ubLocalIn = qidVecIn.AllocTensor<float>();
  ubLocalInHh = qidVecInHh.AllocTensor<float>();
  
  CopyGate(ubLocalIn, mixIhGm, mIdx, nIdx, zOffset);
  qidVecIn.EnQue(ubLocalIn);
  
  CopyGate(ubLocalInHh, mixhhGm, mIdx, nIdx, zOffset);
  qidVecInHh.EnQue(ubLocalInHh);
  
  ubLocalIn = qidVecIn.DeQue<float>();
  ubLocalInHh = qidVecInHh.DeQue<float>();

  Add(zSigmoid, ubLocalIn, ubLocalInHh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Sigmoid(zSigmoid, zSigmoid, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  CopyOutput(outputGm.outZGM, zSigmoid, tIdx, mIdx, nIdx);
  qidVecIn.FreeTensor(ubLocalIn);
  qidVecInHh.FreeTensor(ubLocalInHh);

  auto nTanh = ubLocal3;
  ubLocalIn = qidVecIn.AllocTensor<float>();
  ubLocalInHh = qidVecInHh.AllocTensor<float>();

  CopyGate(ubLocalIn, mixIhGm, mIdx, nIdx, nOffset);
  qidVecIn.EnQue(ubLocalIn);
  
  CopyGate(ubLocalInHh, mixhhGm, mIdx, nIdx, nOffset);
  qidVecInHh.EnQue(ubLocalInHh);  

  ubLocalIn = qidVecIn.DeQue<float>();
  ubLocalInHh = qidVecInHh.DeQue<float>();

  Mul(nTanh, rSigmoid, ubLocalInHh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Add(nTanh, nTanh, ubLocalIn, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Tanh(nTanh, nTanh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  CopyOutput(outputGm.outNGM, nTanh, tIdx, mIdx, nIdx);
  CopyOutput(outputGm.outN2Gm, ubLocalInHh, tIdx, mIdx, nIdx);

  qidVecIn.FreeTensor(ubLocalIn);
  qidVecInHh.FreeTensor(ubLocalInHh);
  
  PipeBarrier<PIPE_V>();

  ubLocalInHh = qidVecInHh.AllocTensor<float>();
  CopyHH(ubLocalInHh, inputGm.initHGm, mIdx, nIdx, 0);
  qidVecInHh.EnQue(ubLocalInHh); 
  ubLocalInHh = qidVecInHh.DeQue<float>();
  
  Sub(rSigmoid, ubLocalInHh, nTanh, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Mul(rSigmoid, rSigmoid, zSigmoid, calcSizeAlign);
  PipeBarrier<PIPE_V>();
  Add(rSigmoid, rSigmoid, nTanh, calcSizeAlign);

  PipeBarrier<PIPE_V>();
  CopyOutput(outputGm.outHPrevGM, ubLocalInHh, tIdx, mIdx, nIdx);
  qidVecInHh.FreeTensor(ubLocalInHh);
  
  CopyOutput(outputGm.outYGm, rSigmoid, tIdx, mIdx, nIdx);

  CopyOutput(outputGm.outHGm, rSigmoid, 0, mIdx, nIdx);
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::ProcessVector(int64_t tIdx) {
  auto mCoreIndex = GetBlockIdx();
  if (mCoreIndex < vectorCoreNum) {
    auto coreLoopM = vectorSplitM;
    if (mCoreIndex == vectorCoreNum - 1) {
      // Calc the last core.
      coreLoopM = vectorTailSplitM;
    }
    int64_t offset;
    offset = tIdx * allCellSize;
    for (int64_t j = 0; j < coreLoopM; ++j) {
      for (int64_t k = 0; k < vectorSplitN; ++k) {
        auto mixIhGm = outputGm.ihWorkspace[offset];
        ProcessVectorOnce(tIdx, j, k, mixIhGm, outputGm.hhWorkspace);
      }
    }
  }
}

template <typename T>
__aicore__ inline void GruMmSplitNDNDFP32<T>::Process() {
  ProcessInputMM();

  for (int64_t tIdx = 0; tIdx < tiling->timeStep; tIdx++) {
    SyncAll();

    ProcessHiddenMM(tIdx);

    SyncAll();

    ProcessVector(tIdx);

    SyncAll();

    inputGm.initHGm = outputGm.outHGm;
  }
}
