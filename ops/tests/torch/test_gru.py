import unittest
import torch
import torch.nn as nn
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from ad_driving import npu_gru_forward


class TestGRU(TestCase):
    """Test single-layer GRU forward and backward functions."""
    def test_gru_forward(self):
        sequence_length = 16
        batch_size = 32
        input_size = 128
        num_layers = 1
        hidden_size = 128

        rnn0 = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, device = 'cpu')

        input = torch.ones(batch_size, sequence_length, input_size).cpu()
        h0 = torch.zeros(num_layers, batch_size, hidden_size).cpu()

        input.requires_grad = True
        h0.requires_grad = True

        input1 = input.clone().detach().npu()
        input1 = input1.permute(1, 0, 2).contiguous().npu()
        h1 = h0.clone().detach().npu()

        input1.requires_grad = True
        h1.requires_grad = True

        _flat_weights = []
        for l in range(num_layers):
            wi = rnn0._flat_weights[l * 4].clone().detach().npu()
            wh = rnn0._flat_weights[l * 4 + 1].clone().detach().npu()
            bi = rnn0._flat_weights[l * 4 + 2].clone().detach().npu()
            bh = rnn0._flat_weights[l * 4 + 3].clone().detach().npu()
            
            wi.requires_grad = True
            wh.requires_grad = True
            bi.requires_grad = True
            bh.requires_grad = True

            w_l = (wi, wh, bi, bh)
            _flat_weights.extend(w_l)

        output, hn = rnn0(input, h0)
        output1, hn1 = npu_gru_forward(input1, h1, _flat_weights, num_layers)

        output1 = output1.permute(1, 0, 2)

        grad = torch.ones_like(output)
        output.backward(grad, retain_graph=True)

        grad1 = torch.ones_like(output1)
        output1.backward(grad1, retain_graph=True)

        self.assertRtolEqual(output, output1, 1e-6, 1e-6)
        self.assertRtolEqual(hn, hn1, 1e-6, 1e-6)
        self.assertRtolEqual(h0.grad, h1.grad.cpu(), 1e-5, 1e-5)
        self.assertRtolEqual(input.grad, input1.grad.permute(1, 0, 2).cpu(), 1e-6, 1e-6)
        [self.assertRtolEqual(rnn0._flat_weights[i].grad, _flat_weights[i].grad.cpu(), 1e-3, 1e-3) for i in range(len(_flat_weights))]


if __name__ == "__main__":
    run_tests()
