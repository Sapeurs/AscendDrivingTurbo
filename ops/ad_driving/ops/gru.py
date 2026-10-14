import os
import copy
import numpy as np
import time
import ad_driving
import torch
import torch.nn as nn
import torch.nn.functional as F

class NpuCustomGRULayerFunction(torch.autograd.Function):
    """单层GRU的autograd Function"""
    @staticmethod
    def forward(ctx, x, h0, W_ih, W_hh, b_ih, b_hh):
        """
        x: (seq_len, batch, input_size) - 当前层的输入
        h_prev: (batch, hidden_size) - 当前层的初始隐藏状态
        """
        h_prev, z, r, n, n2, outputs, h= ad_driving._C.gru_forward(x, h0, W_ih, W_hh, b_ih, b_hh)

        # 保存用于反向传播的张量
        weights = (W_ih, W_hh, b_ih, b_hh)
        seq_len, batch_size, input_size = x.shape
        hidden_size = h0.shape[1]

        ctx.save_for_backward(x, h0, *weights)
        ctx.intermediates = (h_prev, z, r, n, n2)
        ctx.seq_len = seq_len
        ctx.batch_size = batch_size
        ctx.input_size = input_size
        ctx.hidden_size = hidden_size

        return outputs, h

    @staticmethod
    def backward(ctx, grad_output, grad_h):
        """
        grad_output: (seq_len, batch, hidden_size) - 对输出的梯度
        grad_h: (batch, hidden_size) - 对最终隐藏状态的梯度

                const at::Tensor &grad_output, const at::Tensor &grad_hn, 
        const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
        const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias,
        const at::Tensor &h_prev, const at::Tensor &z, const at::Tensor &r, const at::Tensor &n, const at::Tensor &n2
        """
        saved_tensors = ctx.saved_tensors
        x = saved_tensors[0]
        h0 = saved_tensors[1]
        weights = saved_tensors[2:]

        W_ih = weights[0]
        W_hh = weights[1]
        b_ih = weights[2]
        b_hh = weights[3]
        
        h_output, z, r, n, n2 = ctx.intermediates
        
        grad_input, grad_h_prev, grad_weights_ih, grad_weights_hh, grad_weights_bi, grad_weights_bh, d_gates_ih, d_gates_hh = ad_driving._C.gru_backward(
            grad_output, grad_h,
            x,  h0, W_ih, W_hh, b_ih, b_hh, 
            h_output, z, r, n, n2
            )
        return grad_input, grad_h_prev, grad_weights_ih, grad_weights_hh, grad_weights_bi, grad_weights_bh

npu_gru_layer_function = NpuCustomGRULayerFunction.apply


def npu_gru_forward(x, hx, flat_weights, num_layers, dropout=False, training=True, bidirectional=False, batch_first=False):
    """
    多层GRU的前向传播
    
    Args:
        x: (seq_len, batch, input_size) - 输入序列
        hx: (num_layers, batch, hidden_size) - 初始隐藏状态
        flat_weights: 每层的参数 [W_ih_0, W_hh_0, b_ih_0, b_hh_0, W_ih_1, ...]
    
    Returns:
        outputs: (seq_len, batch, hidden_size) - 最后一层的输出
        h_n: (num_layers, batch, hidden_size) - 每层的最终隐藏状态
    """
    if batch_first:
        x = x.transpose(0, 1).contiguous()
    
    layer_outputs = x
    h_n = []
    
    for l in range(num_layers):
        h = hx[l]
        W_ih = flat_weights[l * 4 + 0]
        W_hh = flat_weights[l * 4 + 1]
        b_ih = flat_weights[l * 4 + 2]
        b_hh = flat_weights[l * 4 + 3]
        outputs, h_final = npu_gru_layer_function(layer_outputs, h, W_ih, W_hh, b_ih, b_hh)
        
        layer_outputs = outputs  # 更新为当前层的输出，作为下一层的输入
        h_n.append(h_final)      # 保存当前层的最终隐藏状态
    
    h_n = torch.stack(h_n)  # (num_layers, batch, hidden_size)
    
    return layer_outputs, h_n