/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * 
 * Template Operator Tiling Data Header
 */

#ifndef TEMPLATE_OP_TILING_H_
#define TEMPLATE_OP_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TemplateOpTilingData)
  TILING_DATA_FIELD_DEF(int32_t, core_data);
  TILING_DATA_FIELD_DEF(int32_t, core_used);
  TILING_DATA_FIELD_DEF(int32_t, copy_loop);
  TILING_DATA_FIELD_DEF(int32_t, copy_tail);
  TILING_DATA_FIELD_DEF(int32_t, last_copy_loop);
  TILING_DATA_FIELD_DEF(int32_t, last_copy_tail);
  TILING_DATA_FIELD_DEF(int32_t, box_number);
  TILING_DATA_FIELD_DEF(int32_t, available_ub_size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TemplateOp, TemplateOpTilingData)

} // namespace optiling

#endif // TEMPLATE_OP_TILING_H_