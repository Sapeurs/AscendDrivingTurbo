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
 * \file gru_grad.cpp
 * \brief op_host of gru_grad
 */
#include "gru_grad.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

constexpr int INPUT_X_INDEX = 2;
constexpr int INPUT_H0_INDEX = 3;

namespace optiling
{
  bool AddWorkspaceGRUGrad(gert::TilingContext *context, const size_t workspace)
  {
    size_t *workspace_size = context->GetWorkspaceSizes(1);
    *workspace_size = workspace;
    return true;
  }

  ge::graphStatus TilingForGRUGrad(gert::TilingContext *context)
  {
    CHECK_NULLPTR(context);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t doubleNum = 2;
    int32_t sysAicCoreNum = ascendcPlatform.GetCoreNumAic();
    int32_t sysAivCoreNum = sysAicCoreNum * doubleNum;

    auto xTensor = context->GetInputShape(INPUT_X_INDEX);
    auto xShape = xTensor->GetStorageShape();

    auto h0Tensor = context->GetInputShape(INPUT_H0_INDEX);
    auto h0Shape = h0Tensor->GetStorageShape();

    int64_t time_step = static_cast<int64_t>(xShape.GetDim(0));
    int64_t batch_size = static_cast<int64_t>(xShape.GetDim(1));
    int64_t input_size = static_cast<int64_t>(xShape.GetDim(2));
    int64_t hidden_size = static_cast<int64_t>(h0Shape.GetDim(1));

    int32_t hiddenBlock = 3;
    GruGradTilingData tilingData;

    matmul_tiling::MultiCoreMatmulTiling mm1;
    matmul_tiling::MultiCoreMatmulTiling mm2;
    matmul_tiling::MultiCoreMatmulTiling mm3;
    matmul_tiling::MultiCoreMatmulTiling mm4;
    
    auto dataType = static_cast<matmul_tiling::DataType>(context->GetInputDesc(0)->GetDataType());

    mm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm1.SetDim(sysAivCoreNum);
    mm1.SetOrgShape(time_step * batch_size, input_size, hiddenBlock * hidden_size);
    mm1.SetShape(time_step * batch_size, input_size, hiddenBlock * hidden_size);
    mm1.SetBufferSpace(-1, -1, -1);
    if (mm1.GetTiling(tilingData.gradLayerOutMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    mm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm2.SetDim(sysAivCoreNum);
    mm2.SetOrgShape(batch_size, hidden_size, hiddenBlock * hidden_size);
    mm2.SetShape(batch_size, hidden_size, hiddenBlock * hidden_size);
    mm2.SetBufferSpace(-1, -1, -1);
    if (mm2.GetTiling(tilingData.gradHSeqMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    mm3.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType, true);
    mm3.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm3.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm3.SetDim(sysAivCoreNum);
    mm3.SetOrgShape(hiddenBlock * hidden_size, input_size, time_step * batch_size);
    mm3.SetShape(hiddenBlock * hidden_size, input_size, time_step * batch_size);
    mm3.SetBufferSpace(-1, -1, -1);
    if (mm3.GetTiling(tilingData.gradWiLayerMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    mm4.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType, true);
    mm4.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm4.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm4.SetDim(sysAivCoreNum);
    mm4.SetOrgShape(hiddenBlock * hidden_size, hidden_size, time_step * batch_size);
    mm4.SetShape(hiddenBlock * hidden_size, hidden_size, time_step * batch_size);
    mm4.SetBufferSpace(-1, -1, -1);
    if (mm4.GetTiling(tilingData.gradWhMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    tilingData.set_usedCoreNum(sysAivCoreNum);
    tilingData.set_timeStep(time_step);
    tilingData.set_batch(batch_size);
    tilingData.set_inputSize(input_size);
    tilingData.set_hiddenSize(hidden_size);

    ADD_TILING_DATA(context, tilingData);

    size_t systemWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    int64_t workspaceSize = (time_step + 1) * batch_size * hiddenBlock * hidden_size * 4 + 20 * 1024 * 1024;
    workspaceSize += systemWorkspaceSize;
    context->SetBlockDim(sysAicCoreNum);
    AddWorkspaceGRUGrad(context, workspaceSize);
    return ge::GRAPH_SUCCESS;
  }
} // namespace optiling

namespace ge
{
  namespace ops
  {
    constexpr int DY_SHAPE_SIZE_LIMIT = 3;
    constexpr int X_SHAPE_SIZE_LIMIT = 3;
    constexpr int WEIGHT_INPUT_SIZE_LIMIT = 2;
    constexpr int ALIGN_UNITS = 16;
    constexpr int CONSTANT_FOUR = 4;
    constexpr int CONSTANT_THREE = 3;
    constexpr int CONSTANT_TWO = 2;
    constexpr int CONSTANT_ONE = 1;
    constexpr int CONSTANT_ZERO = 0;
    constexpr int GATES_NUMBERS = 3;
    constexpr int INPUT_INDEX_OFFSET = 2;
    constexpr int RNN_OUTPUT_INDEX_C = 2;
    constexpr int RNN_OUTPUT_INDEX_I = 3;
    constexpr int RNN_OUTPUT_INDEX_J = 4;
    constexpr int RNN_OUTPUT_INDEX_F = 5;
    constexpr int RNN_OUTPUT_INDEX_O = 6;
    constexpr int RNN_OUTPUT_INDEX_TANHC = 7;
    constexpr int64_t UNKNOWN_DIM_VALUE = -1;

    static ge::graphStatus InferShape4GRUGrad(gert::InferShapeContext *context)
    {
      // Todo
      return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataType4GRUGrad(gert::InferDataTypeContext *context)
    {
      auto input_x_dtype = context->GetInputDataType(INPUT_X_INDEX);
      context->SetOutputDataType(0, input_x_dtype);
      return ge::GRAPH_SUCCESS;
    }

    // IMPL_OP_INFERSHAPE(DynamicRNN).InferShape(InferShape4DynamicRNN).InferDataType(InferDataType4DynamicRNN);
  } // namespace ops
} // namespace ge

// Ascend info
namespace ops
{
  class GruGrad : public OpDef
  {
  public:
    explicit GruGrad(const char *name) : OpDef(name)
    {
      this->Input("grad_output")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("grad_hn")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();        
      this->Input("input")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("h0")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("w_ih")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("w_hh")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("b_ih")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("b_hh")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("h_prev")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("z")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("r")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("n")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();
      this->Input("n2")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}).AutoContiguous();

      this->Output("grad_input")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("grad_h0")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("grad_weights_ih")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("grad_weights_hh")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("grad_weights_bi")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("grad_weights_bh")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("d_gates_ih")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("d_gates_hh")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->SetInferShape(ge::ops::InferShape4GRUGrad).SetInferDataType(ge::ops::InferDataType4GRUGrad);
      this->AICore().SetTiling(optiling::TilingForGRUGrad);
      this->AICore().AddConfig("ascend910b");
      this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
      this->AICore().AddConfig("ascend950");
#endif
    }
  };

  OP_ADD(GruGrad);
} // namespace ops