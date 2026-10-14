// Copyright (c) 2025 Huawei Technologies Co., Ltd

#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"
#include <iostream>

namespace {
using npu_preparation = at_npu::native::OpPreparation;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_forward(
  const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
  const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias
) {
  int64_t num_step = input.size(0);
  int64_t batch_size = input.size(1);
  int64_t hidden_size = h0.size(1);
  c10::SmallVector<int64_t, SIZE> output_size = {num_step, batch_size, hidden_size};
  c10::SmallVector<int64_t, SIZE> hn_output_size = {batch_size, hidden_size};

  at::Tensor h_prev = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));
  at::Tensor z = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));
  at::Tensor r = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));
  at::Tensor n = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));
  at::Tensor n2 = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));

  at::Tensor y_output = at_npu::native::empty_with_format(output_size, input.options(), at_npu::native::get_npu_format(input));
  at::Tensor hn_output = at_npu::native::empty_with_format(hn_output_size, input.options(), at_npu::native::get_npu_format(input));

  EXEC_NPU_CMD(aclnnGru, input, h0, ih_weight, hh_weight, ih_bias, hh_bias,
      h_prev, z, r, n, n2, y_output, hn_output);

  return std::make_tuple(h_prev, z, r, n, n2, y_output, hn_output);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_backward(
  const at::Tensor &grad_output, const at::Tensor &grad_hn, 
  const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
  const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias,
  const at::Tensor &h_prev, const at::Tensor &z, const at::Tensor &r, const at::Tensor &n, const at::Tensor &n2
) {
  int64_t num_step = input.size(0);
  int64_t batch_size = input.size(1);
  int64_t input_size = input.size(2);
  int64_t hidden_size = h0.size(1);
  
  c10::SmallVector<int64_t, SIZE> d_gates_size = {num_step, batch_size, 3 * hidden_size};
  c10::SmallVector<int64_t, SIZE> bias_size = {3 * hidden_size};
  
  at::Tensor grad_input = at::empty(input.sizes(), input.options().dtype(at::kFloat));
  at::Tensor grad_h0 = at::empty(h0.sizes(), h0.options().dtype(at::kFloat));

  at::Tensor grad_weights_ih =  at::zeros(ih_weight.sizes(), ih_weight.options().dtype(at::kFloat));
  at::Tensor grad_weights_hh =  at::zeros(hh_weight.sizes(), hh_weight.options().dtype(at::kFloat));

  at::Tensor grad_weights_bi = at::zeros(ih_bias.sizes(), ih_bias.options());
  at::Tensor grad_weights_bh = at::zeros(hh_bias.sizes(), hh_bias.options());

  at::Tensor d_gates_ih =  at::zeros(d_gates_size, ih_weight.options().dtype(at::kFloat));
  at::Tensor d_gates_hh =  at::zeros(d_gates_size, hh_weight.options().dtype(at::kFloat));

  EXEC_NPU_CMD(aclnnGruGrad, grad_output, grad_hn, input, h0, ih_weight, hh_weight, ih_bias, hh_bias, h_prev, z, r, n, n2, 
  grad_input, grad_h0, grad_weights_ih, grad_weights_hh, grad_weights_bi, grad_weights_bh, d_gates_ih, d_gates_hh);

  return std::make_tuple(grad_input, grad_h0, grad_weights_ih, grad_weights_hh, grad_weights_bi, grad_weights_bh, d_gates_ih, d_gates_hh);
}

