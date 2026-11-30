// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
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

#include <vector>

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t kConstsPerRow = 512; // 8 constants x 64 lanes (Brcb blocks)
constexpr int64_t kMaxGt = 256;
constexpr int64_t kMaxIgn = 256;
} // namespace

// Bumped whenever the operator's input contract changes, so a stale installed
// extension is detected instead of surfacing as a confusing shape error.
//   1: priors were [B, Np]
//   2: priors are shared [Np]
//   3: const rows are [B, K, 512] (8 constants x 64 Brcb lanes); a 64-wide row
//      with a 512-reading kernel walks off the buffer, so this must match
int64_t npu_loss_by_feat_contract() { return 3; }

std::vector<at::Tensor> npu_loss_by_feat(
    const at::Tensor &cls, const at::Tensor &obj,
    const at::Tensor &dx, const at::Tensor &dy, const at::Tensor &dw, const at::Tensor &dh,
    const at::Tensor &px, const at::Tensor &py, const at::Tensor &sw, const at::Tensor &sh,
    const at::Tensor &gtConst, const at::Tensor &ignConst) {
    at::Tensor t0 = cls.contiguous();
    at::Tensor t1 = obj.contiguous();
    at::Tensor t2 = dx.contiguous();
    at::Tensor t3 = dy.contiguous();
    at::Tensor t4 = dw.contiguous();
    at::Tensor t5 = dh.contiguous();
    at::Tensor t6 = px.contiguous();
    at::Tensor t7 = py.contiguous();
    at::Tensor t8 = sw.contiguous();
    at::Tensor t9 = sh.contiguous();
    at::Tensor t10 = gtConst.contiguous();
    at::Tensor t11 = ignConst.contiguous();

    for (const auto *t : {&t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7, &t8, &t9, &t10, &t11}) {
        TORCH_CHECK_NPU(*t);
        TORCH_CHECK(t->scalar_type() == at::kFloat, "loss_by_feat v1: all inputs must be float32");
    }
    TORCH_CHECK(t0.dim() == 2 && t1.dim() == 2, "cls/obj must be [B, Np]");
    TORCH_CHECK(t0.sizes() == t1.sizes(), "cls/obj shape mismatch");
    for (const auto *t : {&t2, &t3, &t4, &t5}) {
        TORCH_CHECK(t->sizes() == t0.sizes(), "bbox delta tensor shape mismatch (all must be [B, Np])");
    }
    // The prior geometry is identical for every image, so it is shared: [Np].
    for (const auto *t : {&t6, &t7, &t8, &t9}) {
        TORCH_CHECK(t->dim() == 1 && t->size(0) == t0.size(1),
            "prior tensor must be [Np] (shared across the batch)");
    }
    TORCH_CHECK(t10.dim() == 3 && t10.size(2) == kConstsPerRow, "gt_const must be [B, Gmax, 512]");
    TORCH_CHECK(t11.dim() == 3 && t11.size(2) == kConstsPerRow, "ign_const must be [B, Imax, 512]");
    TORCH_CHECK(t10.size(0) == t0.size(0) && t11.size(0) == t0.size(0), "batch mismatch");

    const int64_t batch = t0.size(0);
    const int64_t numPriors = t0.size(1);
    const int64_t gmax = t10.size(1);
    const int64_t imax = t11.size(1);
    TORCH_CHECK(batch > 0 && batch <= 65536, "invalid batch");
    TORCH_CHECK(numPriors > 0 && numPriors <= (1 << 22), "invalid Np");
    TORCH_CHECK((numPriors & 7) == 0, "Np must be a multiple of 8 (32B row alignment)");
    TORCH_CHECK(gmax >= 1 && gmax <= kMaxGt, "1 <= Gmax <= 256");
    TORCH_CHECK(imax >= 1 && imax <= kMaxIgn, "1 <= Imax <= 256");

    auto f32Opt = t0.options().dtype(at::kFloat);
    auto cost = at::empty({batch, gmax, numPriors}, f32Opt);
    auto iou = at::empty({batch, gmax, numPriors}, f32Opt);
    auto ignMask = at::empty({batch, numPriors}, f32Opt);
    auto validMask = at::empty({batch, numPriors}, f32Opt);
    auto argGt = at::empty({batch, numPriors}, f32Opt);
    auto argIou = at::empty({batch, numPriors}, f32Opt);

    EXEC_NPU_CMD(aclnnAdDrivingLossByFeat,
        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
        cost, iou, ignMask, validMask, argGt, argIou);

    return {cost, iou, ignMask, validMask, argGt, argIou};
}
