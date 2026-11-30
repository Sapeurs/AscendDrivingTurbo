// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <tuple>

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t STEER_ACC_RANK = 3;
constexpr int64_t STEER_ACC_CHANNELS = 2;
constexpr int64_t GT_TS_RANK = 2;
constexpr int64_t INIT_STATE_RANK = 2;
constexpr int64_t INIT_STATE_LEN = 4;
constexpr int64_t GT_LOC_RANK = 3;
constexpr int64_t PRED_TRAJ_LAST_DIM = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_steer_acc_integrate(const at::Tensor &steer_acc,
    const at::Tensor &gt_ts, const at::Tensor &init_state, const c10::optional<at::Tensor> &gt_loc) {
    TORCH_CHECK_NPU(steer_acc);
    TORCH_CHECK_NPU(gt_ts);
    TORCH_CHECK_NPU(init_state);
    TORCH_CHECK(steer_acc.dim() == STEER_ACC_RANK && steer_acc.size(STEER_ACC_RANK - 1) == STEER_ACC_CHANNELS,
        "steer_acc must be [B, seg, 2].");
    TORCH_CHECK(gt_ts.dim() == GT_TS_RANK, "gt_ts must be [B, N].");
    TORCH_CHECK(init_state.dim() == INIT_STATE_RANK && init_state.size(INIT_STATE_RANK - 1) == INIT_STATE_LEN,
        "init_state must be [B, 4].");
    TORCH_CHECK(steer_acc.scalar_type() == at::kFloat && gt_ts.scalar_type() == at::kFloat &&
                    init_state.scalar_type() == at::kFloat,
        "SteerAccIntegrate only supports float32 inputs; cast at the operator entry.");
    TORCH_CHECK(steer_acc.size(0) == gt_ts.size(0) && init_state.size(0) == gt_ts.size(0),
        "batch size mismatch between inputs.");
    if (gt_loc.has_value() && gt_loc.value().defined()) {
        const at::Tensor &gtLoc = gt_loc.value();
        TORCH_CHECK_NPU(gtLoc);
        TORCH_CHECK(gtLoc.dim() == GT_LOC_RANK && gtLoc.size(0) == gt_ts.size(0) &&
                        gtLoc.size(1) == gt_ts.size(1) && gtLoc.size(2) == PRED_TRAJ_LAST_DIM,
            "gt_loc must be [B, N, 2].");
        TORCH_CHECK(gtLoc.scalar_type() == at::kFloat, "gt_loc must be float32.");
    }

    const int64_t batch = gt_ts.size(0);
    const int64_t seqLen = gt_ts.size(1);
    auto options = steer_acc.options().dtype(at::kFloat);

    at::Tensor pred_traj = at::empty({batch, seqLen, PRED_TRAJ_LAST_DIM}, options);
    at::Tensor v_batch = at::empty({batch, seqLen}, options);
    at::Tensor ts_mask = at::empty({batch, seqLen}, options);

    EXEC_NPU_CMD(aclnnAdDrivingSteerAccIntegrate, steer_acc, gt_ts, init_state, gt_loc, pred_traj, v_batch, ts_mask);
    return std::make_tuple(pred_traj, v_batch, ts_mask);
}
