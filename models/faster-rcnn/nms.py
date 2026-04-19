# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# from ._utils import _C
# from model import _C
from model.cpu_nms import cpu_nms

# nms = _C.nms
nms = cpu_nms
# nms.__doc__ = """
# This function performs Non-maximum suppresion"""
