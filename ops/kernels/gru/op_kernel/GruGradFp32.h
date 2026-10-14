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
 * \file GruGradFp32.h
 * \brief
 */
#ifndef _ASCENDC_GRUGRADFP32_H_
#define _ASCENDC_GRUGRADFP32_H_

#include "gru_common.h"

template <typename T>
class GruGardMmSplitNDNDFP32 {
 public:
  __aicore__ inline GruGardMmSplitNDNDFP32() = default;
  __aicore__ inline void Init(
    GM_ADDR grad_output, GM_ADDR grad_hn, 
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias, 
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR grad_input, GM_ADDR grad_h0, GM_ADDR grad_weights_ih, 
    GM_ADDR grad_weights_hh, GM_ADDR grad_weights_bi, GM_ADDR grad_weights_bh, GM_ADDR d_gates_ih, GM_ADDR d_gates_hh, 
    GruGradTilingData* rnnTiling, GM_ADDR workspace);

  __aicore__ inline void Process();
  __aicore__ inline void ProcessLayer(int64_t l);
  __aicore__ inline void InitVars();
  __aicore__ inline void InitGlobalBuffers();
  __aicore__ inline void InitLayerBuffers(int64_t l);
  __aicore__ inline void InitLayerTimeStepBuffersStart(int64_t l, int64_t t);
  __aicore__ inline void InitLayerTimeStepBuffersEnd(int64_t l, int64_t t);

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
  __aicore__ inline void ProcessVectorOnce(uint8_t ping, int64_t tIdx, int64_t mIdx, int64_t nIdx);
  __aicore__ inline void ProcessVectorOnce2(uint8_t ping, int64_t tIdx, int64_t mIdx, int64_t nIdx);
  __aicore__ inline void ProcessVector(int64_t tIdx);
  __aicore__ inline void ProcessTimeStepHPrevMM(int64_t tIdx);
  __aicore__ inline void ProcessGradLayer0OutMM();
  __aicore__ inline void ProcessGradLayerOutMM(int64_t l);
  __aicore__ inline void ProcessGradWiLayer0MM();
  __aicore__ inline void ProcessGradWiLayerMM(int64_t l);
  __aicore__ inline void ProcessGradWHLayerMM();
  __aicore__ inline void GetCoreIndex(TCubeTiling& param, int32_t& subKIndx, tailSize& mmTail, int32_t kSize);
  __aicore__ inline int64_t Ceil(int64_t x, int64_t y);
  __aicore__ inline void CopyIn(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t tIdx, int64_t mIdx, int64_t nIdx);

  __aicore__ inline void CopyInAdd(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t tIdx, int64_t mIdx, int64_t nIdx);

  __aicore__ inline void CopyOutGate(AscendC::GlobalTensor<T>& gm, AscendC::LocalTensor<T>& ub, int64_t tIdx, 
                                     int64_t mIdx, int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyOutCell(AscendC::GlobalTensor<T>& gm, AscendC::LocalTensor<T>& ub, int64_t tIdx,
                                                          int64_t mIdx, int64_t nIdx);

  __aicore__ inline void CopyOutBiasHi(AscendC::LocalTensor<T>& outLocal, int64_t tIdx, int64_t mIdx, int64_t nIdx, int64_t gateOffset);
  __aicore__ inline void CopyOutBiasHh(AscendC::LocalTensor<T>& outLocal, int64_t tIdx, int64_t mIdx, int64_t nIdx, int64_t gateOffset);
 
 public:
  AscendC::TPipe pipe;

  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>>
    gradLayerOutMM;

  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>>
    gradHSeqMM;

  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T, true>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>>
    gradWiLayerMM;

  matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T, true>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                 matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>>
    gradWhMM;

 protected:
  // output GlobalTensors
  struct OutputGm {
    __aicore__ inline OutputGm() = default;
    AscendC::GlobalTensor<T> gradHPrevGm;
    AscendC::GlobalTensor<T> gradCPrevGm;
    AscendC::GlobalTensor<T> gradWeightsIhGm;
    AscendC::GlobalTensor<T> gradWeightsHhGm;
    AscendC::GlobalTensor<T> gradWeightsBiGm;
    AscendC::GlobalTensor<T> gradWeightsBhGm;
    AscendC::GlobalTensor<T> layerSeqDGatesHiGm;
    AscendC::GlobalTensor<T> layerDGatesHiGm;
    AscendC::GlobalTensor<T> layerSeqDGatesHhGm;
    AscendC::GlobalTensor<T> layerDGatesHhGm;
    AscendC::GlobalTensor<T> dhDhPrevGm;
    AscendC::GlobalTensor<T> workspace;
    AscendC::GlobalTensor<T> gradLayerInput;
    AscendC::GlobalTensor<T> gradLayerOutputs;
  };

  // input GlobalTensors
  struct InputGm {
    AscendC::GlobalTensor<T> gradOutputGm;
    AscendC::GlobalTensor<T> GradNextHGm;

    AscendC::GlobalTensor<T> outZGm;
    AscendC::GlobalTensor<T> outRGm;
    AscendC::GlobalTensor<T> outNGm;
    AscendC::GlobalTensor<T> outN2Gm;

    AscendC::GlobalTensor<T> layerHPrevGm;
    AscendC::GlobalTensor<T> seqHPrevGm;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> weightInputGm;
    AscendC::GlobalTensor<T> weightHiddenGm;
  };

  struct GmTensorAddr {
    GM_ADDR grad_output; 
    GM_ADDR grad_hn; 
    GM_ADDR input;  
    GM_ADDR h0;  
    GM_ADDR ih_weight;  
    GM_ADDR hh_weight;  
    GM_ADDR ih_bias; 
    GM_ADDR hh_bias;
    GM_ADDR h_prev;
    GM_ADDR z;  
    GM_ADDR r;  
    GM_ADDR n;  
    GM_ADDR n2; 
    GM_ADDR grad_input;  
    GM_ADDR grad_h0; 
    GM_ADDR grad_weights_ih;  
    GM_ADDR grad_weights_hh;  
    GM_ADDR grad_weights_bi;  
    GM_ADDR grad_weights_bh;
    GM_ADDR d_gates_ih;
    GM_ADDR d_gates_hh;
    GM_ADDR workspace;
  };

  // Queue
  AscendC::TQue<AscendC::QuePosition::VECIN, 1> qidVecIn;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 1> qidVecOut;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf;
  
  AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf;
  
  // LocalTensor
  AscendC::LocalTensor<float> ubLocal1, ubLocal2, ubLocal3, ubLocal4;
  AscendC::LocalTensor<float> ubLocal5, ubLocal6, ubLocal7, ubLocal8;
  AscendC::LocalTensor<float> ubInLocal1, ubInLocal2, ubInLocal3;
  AscendC::LocalTensor<float> ubOutLocal1, ubOutLocal2;

  AscendC::TSCM<AscendC::TPosition::GM, 1> scm;
  AscendC::LocalTensor<T> scmLocal;

  AscendC::LocalTensor<T> gradNextH;
  AscendC::LocalTensor<T> gradNextC;

  AscendC::DataCopyParams dataCopyInParams;
  AscendC::DataCopyParams dataCopyOutGateParams;
  AscendC::DataCopyParams dataCopyOutCellParams;
  AscendC::DataCopyParams dataCopyOutBiasParams;
  AscendC::DataCopyPadParams padCopyInParams;

  OutputGm outputGm;
  InputGm inputGm;
  GmTensorAddr gmAddr;
  GM_ADDR initH_; 
  GM_ADDR initC_;

  int64_t rOffset;
  int64_t zOffset;
  int64_t nOffset;

  int64_t inputMKAllSize;
  int64_t iOffset;
  int64_t oOffset;
  int64_t jOffset;
  int64_t fOffset;
  int64_t tailSingleCoreN;
  int64_t tailSingleCoreM;
  int64_t notTailNCoreCount;
  int64_t notTailMCoreCount;
  int32_t nCoreLoop;
  int32_t mCoreLoop;
  TRnnOffsets gradInputOffsets;
  TRnnOffsets gradLayerOutOffsets;
  TRnnOffsets gradWi0Offsets;
  TRnnOffsets gradWiLayerOffsets;
  TRnnOffsets gradWhOffsets;
  TRnnOffsets gradHSeqOffsets;

  int64_t allCellSize;
  int64_t oneCellSize;
  int64_t oneLayerOutputSize;
  tailSize gradInputTail;
  tailSize gradLayerTail;
  tailSize gradWi0Tail;
  tailSize gradWiLayerTail;
  tailSize gradWhTail;
  tailSize gradHSeqTail;
  int32_t oriSingleCoreN;
  TRnnOffsets oriGradInputOffsets;
  TRnnOffsets oriGradLayerOutOffsets;
  TRnnOffsets oriGradWi0Offsets;
  TRnnOffsets oriGradWiLayerOffsets;
  TRnnOffsets oriGradWhOffsets;
  TRnnOffsets oriGradHSeqOffsets;

  AscendC::GlobalTensor<int32_t> sync_gm;
  GruGradTilingData* tiling;
  TCubeTiling gradLayerOutMMTiling;
  TCubeTiling gradWiLayerMMTiling;
  TCubeTiling gradWhMMTiling;
  TCubeTiling gradHSeqMMTiling;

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
  int64_t calcNAlign;
  int64_t coreCalcM;
};

#endif
