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
 * \file gru_grad.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_GRU_GRAD_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_GRU_GRAD_H_
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "register/op_def_registry.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GruGradTilingData)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, timeStep);
TILING_DATA_FIELD_DEF(int64_t, batch);
TILING_DATA_FIELD_DEF(int64_t, inputSize);
TILING_DATA_FIELD_DEF(int64_t, hiddenSize);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, gradLayerOutMMParam);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, gradWiLayerMMParam);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, gradWhMMParam);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, gradHSeqMMParam);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GruGrad, GruGradTilingData)

}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_GRU_GRAD_H_