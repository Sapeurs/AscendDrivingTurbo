import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from ad_driving import l2_distance

class TestL2Distance(TestCase):
    def test_small_case1(self):
        a = torch.rand([2, 20, 600, 2]).npu()
        b = torch.rand([2, 1, 750, 2]).npu()
        d1 = torch.cdist(a, b, p=2)
        d2 = l2_distance(a, b)

        self.assertRtolEqual(d1, d2)
        self.assertEqual(d2.shape, torch.Size([2, 20, 600, 750]))

    def test_large_case(self):
        a = torch.rand([2, 50, 1000, 2]).npu()
        b = torch.rand([2, 1, 2000, 2]).npu()
        d1 = torch.cdist(a, b, p=2)
        d2 = l2_distance(a, b)

        self.assertRtolEqual(d1, d2)
        self.assertEqual(d2.shape, torch.Size([2, 50, 1000, 2000]))

    def test_shape_invalid(self):
        with self.assertRaises((ValueError, RuntimeError)) as context:
            a = torch.rand([3, 50, 1000, 2]).npu()
            b = torch.rand([2, 1, 2000, 2]).npu()
            d = l2_distance(a, b)

        with self.assertRaises((ValueError, RuntimeError)) as context:
            a = torch.rand([2, 50, 1000, 2]).npu()
            b = torch.rand([2, 10, 2000, 2]).npu()
            d = l2_distance(a, b)

        with self.assertRaises((ValueError, RuntimeError)) as context:
            a = torch.rand([2, 50, 1000, 3]).npu()
            b = torch.rand([2, 1, 2000, 2]).npu()
            d = l2_distance(a, b)


if __name__ == "__main__":
    run_tests()
