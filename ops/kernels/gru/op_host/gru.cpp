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
 * \file gru.cpp
 * \brief op_host of gru
 */
#include "gru.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


namespace optiling
{
  bool AddWorkspaceGRU(gert::TilingContext *context, const size_t workspace)
  {
    size_t *workspace_size = context->GetWorkspaceSizes(1);
    *workspace_size = workspace;
    return true;
  }

  ge::graphStatus TilingForGRU(gert::TilingContext *context)
  {
    CHECK_NULLPTR(context);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t doubleNum = 2;
    int32_t sysAicCoreNum = ascendcPlatform.GetCoreNumAic();
    int32_t sysAivCoreNum = sysAicCoreNum * doubleNum;

    auto xTensor = context->GetInputShape(0);
    auto xShape = xTensor->GetStorageShape();

    auto yTensor = context->GetOutputShape(0);
    auto yShape = yTensor->GetStorageShape();

    int64_t time_step = static_cast<int64_t>(xShape.GetDim(0));
    int64_t batch_size = static_cast<int64_t>(xShape.GetDim(1));
    int64_t input_size = static_cast<int64_t>(xShape.GetDim(2));
    int64_t hidden_size = static_cast<int64_t>(yShape.GetDim(2));

    int32_t hiddenBlock = 3;
    GruTilingData tilingData;

    matmul_tiling::MultiCoreMatmulTiling mm1;
    matmul_tiling::MultiCoreMatmulTiling mm2;
    
    auto dataType = static_cast<matmul_tiling::DataType>(context->GetInputDesc(0)->GetDataType());

    mm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType, true);
    mm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm1.SetBias(true);
    mm1.SetDim(sysAivCoreNum);
    mm1.SetOrgShape(time_step * batch_size, hiddenBlock * hidden_size, input_size);
    mm1.SetShape(time_step * batch_size, hiddenBlock * hidden_size, input_size);
    mm1.SetBufferSpace(-1, -1, -1);
    if (mm1.GetTiling(tilingData.inputMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    mm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType, true);
    mm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    mm2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    mm2.SetBias(true);
    mm2.SetDim(sysAivCoreNum);
    mm2.SetOrgShape(batch_size, hiddenBlock * hidden_size, hidden_size);
    mm2.SetShape(batch_size, hiddenBlock * hidden_size, hidden_size);
    mm2.SetBufferSpace(-1, -1, -1);
    if (mm2.GetTiling(tilingData.hiddenMMParam) == -1) {
        return ge::GRAPH_FAILED;
    }

    tilingData.set_usedCoreNum(sysAivCoreNum);
    tilingData.set_timeStep(time_step);
    tilingData.set_batch(batch_size);
    tilingData.set_inputSize(input_size);
    tilingData.set_hiddenSize(hidden_size);

    ADD_TILING_DATA(context, tilingData);

    int64_t workspaceSize = (time_step + 1) * batch_size * hiddenBlock * hidden_size * 4 + 20 * 1024 * 1024;
    context->SetBlockDim(sysAicCoreNum);
    AddWorkspaceGRU(context, workspaceSize);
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

    static ge::graphStatus InferShape4GRU(gert::InferShapeContext *context)
    {
      auto x_shape = context->GetInputShape(0);
      auto h_shape = context->GetInputShape(1);

      auto y_shape = context->GetOutputShape(0);

      int64_t num_step = x_shape->GetDim(0);
      int64_t batch_size = x_shape->GetDim(1);
      int64_t hidden_size = h_shape->GetDim(1);

      *y_shape = {num_step, batch_size, hidden_size};
      return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataType4GRU(gert::InferDataTypeContext *context)
    {
      auto input_x_dtype = context->GetInputDataType(0);
      context->SetOutputDataType(0, input_x_dtype);
      return ge::GRAPH_SUCCESS;
    }

    // IMPL_OP_INFERSHAPE(DynamicRNN).InferShape(InferShape4DynamicRNN).InferDataType(InferDataType4DynamicRNN);
  } // namespace ops
} // namespace ge

// Ascend info
namespace ops
{
  class Gru : public OpDef
  {
  public:
    explicit Gru(const char *name) : OpDef(name)
    {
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

      this->Output("h_prev")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
      this->Output("z")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
      this->Output("r")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
      this->Output("n")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
      this->Output("n2")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("y_output")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->Output("hn_output")
          .ParamType(REQUIRED)
          .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
          .Format({ge::FORMAT_ND, ge::FORMAT_ND})
          .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

      this->SetInferShape(ge::ops::InferShape4GRU).SetInferDataType(ge::ops::InferDataType4GRU);
      this->AICore().SetTiling(optiling::TilingForGRU);
      this->AICore().AddConfig("ascend910b");
      this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
      this->AICore().AddConfig("ascend950");
#endif
    }
  };

  OP_ADD(Gru);
} // namespace ops