
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor npu_l2_distance(const at::Tensor& x1, const at::Tensor& x2)
{
    auto batch_size = x1.size(0);
    auto n = x1.size(1);
    auto p = x1.size(2);
    auto r = x2.size(2);

    at::SmallVector<int64_t, 4> output_size = {batch_size, n, p, r};

    at::Tensor output = at::empty(output_size, x1.options());
    EXEC_NPU_CMD(aclnnL2Distance, x1, x2, output);
    return output;
}

