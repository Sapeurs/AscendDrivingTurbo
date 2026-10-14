/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file GruFp32.h
 * \brief
 */
#ifndef _ASCENDC_GRUFP32_H_
#define _ASCENDC_GRUFP32_H_

#include "gru_common.h"

template <typename T>
class GruMmSplitNDNDFP32 {
 public:
  __aicore__ inline GruMmSplitNDNDFP32() = default;
  __aicore__ inline void Process();
  __aicore__ inline void Init(GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias,
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR outputY, GM_ADDR outputHn, const GruTilingData* __restrict rnnTiling, GM_ADDR workspace);
  __aicore__ inline void InitVars();
  __aicore__ inline void InitBuffers(
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias, 
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR outputY, GM_ADDR outputHn, GM_ADDR workspace);
 protected:
  struct tailSize {
    int64_t tailSingleCoreN;
    int64_t tailSingleCoreM;
    int64_t notTailNCoreCount;
    int64_t notTailMCoreCount;
    int32_t nCoreLoop;
    int32_t mCoreLoop;
    int64_t nCoreIndx;
    int64_t mCoreIndx;
  };

  __aicore__ inline void CalcGMOffset(TCubeTiling& param, TRnnOffsets& offset, tailSize& mmTail,
                                      int64_t cNdFormat, int32_t kSize);
  __aicore__ inline void InitQue();
  __aicore__ inline void ProcessInputMM();
  __aicore__ inline void ProcessHiddenMM(int64_t tIdx);
  __aicore__ inline void ProcessVectorOnce(int64_t tIdx, int64_t mIdx, int64_t nIdx, AscendC::GlobalTensor<T>& mixIhGm, AscendC::GlobalTensor<T>& mixhhGm);
  __aicore__ inline void ProcessVector(int64_t tIdx);
  __aicore__ inline void CopyGate(AscendC::LocalTensor<T>& ub, AscendC::GlobalTensor<T>& gm, int64_t mIdx,
                                  int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyHH(AscendC::LocalTensor<T>& ub, AscendC::GlobalTensor<T>& gm, int64_t mIdx,
                                  int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyWithSigmoid(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t mIdx,
                                        int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyWithSigmoidAddBias(AscendC::LocalTensor<float>& dstUb, AscendC::GlobalTensor<float>& mixGm, int64_t mIdx,
                                                int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyWithTanh(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t mIdx,
                                      int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyWithMul(AscendC::LocalTensor<T>& dstUb, AscendC::LocalTensor<T>& other,
                                     AscendC::GlobalTensor<T>& mixGm, int64_t mIdx, int64_t nIdx);
  __aicore__ inline void CopyInHC(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm,
                                  int64_t tIdx, int64_t mIdx, int64_t nIdx);
  __aicore__ inline void CopyInSeq(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm,
                                   int64_t tIdx, int64_t mIdx, int64_t nIdx);
  __aicore__ inline void CopyOutput(AscendC::GlobalTensor<T>& gm, AscendC::LocalTensor<T>& ub, int64_t tIdx,
                                    int64_t mIdx, int64_t nIdx);
  __aicore__ inline void GetCoreIndex(TCubeTiling& param, int32_t& subKIndx, tailSize& mmTail, int32_t kSize);
  __aicore__ inline int64_t Ceil(int64_t x, int64_t y);

 public:
  AscendC::TPipe pipe;

  // describe Matmul input/output dtype&format
  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T, true>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>>
      inputMM;

  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T, true>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>>
      hiddenMM;

 protected:
  // output GlobalTensors
  struct OutputGm {
    __aicore__ inline OutputGm() = default;
    AscendC::GlobalTensor<T> outYGm;
    AscendC::GlobalTensor<T> outHGm;

    AscendC::GlobalTensor<T> outHPrevGM;
    AscendC::GlobalTensor<T> outZGM;
    AscendC::GlobalTensor<T> outRGM;
    AscendC::GlobalTensor<T> outNGM;
    AscendC::GlobalTensor<T> outN2Gm;
    
    AscendC::GlobalTensor<T> ihWorkspace;
    AscendC::GlobalTensor<T> hhWorkspace;
  };

  // input GlobalTensors
  struct InputGm {
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> initHGm;
    AscendC::GlobalTensor<T> weightInputGm;
    AscendC::GlobalTensor<T> weightHiddenGm;
    AscendC::GlobalTensor<T> ihBiasGm;
    AscendC::GlobalTensor<T> hhBiasGm;
  };

  // Queue
  AscendC::TQue<AscendC::QuePosition::VECIN, 1> qidVecIn;
  AscendC::TQue<AscendC::QuePosition::VECIN, 1> qidVecInHh;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 1> qidVecOut;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf;

  // LocalTensor
  AscendC::LocalTensor<float> ubLocal1, ubLocal2, ubLocal3;

  OutputGm outputGm;
  InputGm inputGm;

  int64_t inputMKAllSize;
  int64_t iOffset;
  int64_t oOffset;
  int64_t jOffset;
  int64_t fOffset;
  
  int64_t rOffset;
  int64_t zOffset;
  int64_t nOffset;

  int64_t tailSingleCoreN;
  int64_t tailSingleCoreM;
  int64_t notTailNCoreCount;
  int64_t notTailMCoreCount;
  int32_t nCoreLoop;
  int32_t mCoreLoop;
  TRnnOffsets inputOffsets;
  TRnnOffsets hiddenOffsets;

  int64_t allCellSize;
  int64_t oneCellSize;
  tailSize hiddenTail;
  tailSize inputTail;
  int32_t oriSingleCoreN;
  TRnnOffsets oriInputOffsets;
  TRnnOffsets oriHiddenOffsets;

  AscendC::GlobalTensor<int32_t> sync_gm;
  const GruTilingData* __restrict tiling;
  TCubeTiling inputMMTiling;
  TCubeTiling hiddenMMTiling;
  AscendC::LocalTensor<int> sync_buf;

  int64_t blockSize;
  int64_t calBlockSize;
  int64_t vectorCoreM;
  int64_t vectorTailM;
  int64_t vectorCoreNum;
  int64_t vectorBaseM;
  int64_t vectorBaseTailM;
  int64_t vectorTailTailM;
  int64_t baseVector;
  int64_t calcSize;
  int64_t calcSizeAlign;
  int64_t blockIdx;
  int64_t vectorSplitM;
  int64_t vectorSplitN;
  int64_t vectorTailSplitM;
  int64_t vectorTailN;
  int64_t vectorBaseN;
  int64_t calcM;
  int64_t calcN;
  int64_t coreCalcM;
};

#endif
