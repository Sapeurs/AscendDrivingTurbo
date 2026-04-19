# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detectron2/blob/master/demo/demo.py
import argparse
import glob
import multiprocessing as mp
import os

# fmt: off
import sys
sys.path.insert(1, os.path.join(sys.path[0], '..'))
# fmt: on

import tempfile
import time
import warnings

import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu

import cv2
import numpy as np
import tqdm
import pickle

from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.logger import setup_logger
from detectron2.structures import Instances, Boxes

from maskdino import add_maskdino_config
from predictor import VisualizationDemo

from datetime import datetime


# constants
WINDOW_NAME = "mask2former demo"


def setup_cfg(args):
    # load config from file and command-line arguments
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def get_parser():
    parser = argparse.ArgumentParser(description="maskdino demo for builtin configs")
    parser.add_argument(
        "--config-file",
        default="configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--webcam", action="store_true", help="Take inputs from webcam.")
    parser.add_argument("--video-input", help="Path to video file.")
    parser.add_argument(
        "--input",
        nargs="+",
        help="A list of space separated input images; "
        "or a single glob pattern such as 'directory/*.jpg'",
    )
    parser.add_argument(
        "--output",
        help="A file or directory to save output visualizations. "
        "If not given, will show output in an OpenCV window.",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum score for instance predictions to be shown",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options using the command-line 'KEY VALUE' pairs",
        default=[],
        nargs=argparse.REMAINDER,
    )
    return parser


def test_opencv_video_format(codec, file_ext):
    with tempfile.TemporaryDirectory(prefix="video_format_test") as dir:
        filename = os.path.join(dir, "test_file" + file_ext)
        writer = cv2.VideoWriter(
            filename=filename,
            fourcc=cv2.VideoWriter_fourcc(*codec),
            fps=float(30),
            frameSize=(10, 10),
            isColor=True,
        )
        [writer.write(np.zeros((10, 10, 3), np.uint8)) for _ in range(30)]
        writer.release()
        if os.path.isfile(filename):
            return True
        return False


# ========== 使用示例 ==========
# 假设你有一个列表 predictions_list，包含 100 个图像的 Instances 结果
# predictions_list = [...]  # 例如来自模型推理循环

# 保存所有结果到一个文件
# save_predictions(predictions_list, "all_predictions.pkl")

# 或者保存每个结果到单独文件
# for i, pred in enumerate(predictions_list):
#     save_predictions(pred, f"pred_{i:04d}.pkl")
def instances_to_dict(instances: Instances) -> dict:
    """
    将 Detectron2 的 Instances 对象转换为可序列化的字典。
    所有张量将转换为 NumPy 数组，并放到 CPU 上。
    """
    # 如果是 Instances 对象，执行转换
    instances = instances['instances']
    result = {}
    for field in instances._fields:
        value = getattr(instances, field)
        if isinstance(value, torch.Tensor):
            result[field] = value.cpu().numpy()
        elif isinstance(value, Boxes):
            result[field] = value.tensor.cpu().numpy()
        elif isinstance(value, Instances):
            # 递归处理嵌套 Instances（通常不会发生）
            result[field] = instances_to_dict(value)
        else:
            result[field] = value
    print(f"=========================================result is:=========================================\n{result}")
    return result

def save_predictions(predictions, file_path: str):
    """
    保存预测结果到文件。
    predictions 可以是单个 Instances 对象，也可以是列表（多个结果）。
    保存格式为 pickle，包含转换后的字典。
    """
    if isinstance(predictions, list):
        # 多个预测结果
        data_to_save = [instances_to_dict(pred) for pred in predictions]
    elif isinstance(predictions, Instances):
        data_to_save = instances_to_dict(predictions)
    else:
        raise TypeError("predictions must be Instances or list of Instances")
    
    with open(file_path, 'wb') as f:
        pickle.dump(data_to_save, f)
    print(f"Saved predictions to {file_path}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = get_parser().parse_args()
    setup_logger(name="fvcore")
    logger = setup_logger()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)
    demo = VisualizationDemo(cfg)

    if args.input:
        if len(args.input) == 1:
            args.input = glob.glob(os.path.expanduser(args.input[0]))
            assert args.input, "The input path(s) was not found"

            # 确定输出目录或文件
            output_is_dir = args.output and os.path.isdir(args.output) if args.output else False

        for path in tqdm.tqdm(args.input, disable=not args.output):
            # use PIL, to be consistent with evaluation
            img = read_image(path, format="BGR")
            start_time = time.time()
            predictions, visualized_output = demo.run_on_image(img)
            logger.info(
                "{}: {} in {:.2f}s".format(
                    path,
                    "detected {} instances".format(len(predictions["instances"]))
                    if "instances" in predictions
                    else "finished",
                    time.time() - start_time,
                )
            )
            
            if args.output:
                # 确定预测结果保存路径
                if output_is_dir:
                    base_name = os.path.splitext(os.path.basename(path))[0]
                    pred_filename = os.path.join(args.output, base_name + '_predictions.pkl')
                else:
                    # 单张图片且输出为文件时，预测结果保存为同名 .pkl
                    pred_filename = os.path.splitext(args.output)[0] + '_predictions.pkl'
                # 保存该图片的预测结果
                with open(pred_filename, 'wb') as f:
                    pickle.dump(predictions, f)
                logger.info(f"===========================================Saved predictions to {pred_filename}")
                
                if os.path.isdir(args.output):
                    assert os.path.isdir(args.output), args.output
                    out_filename = os.path.join(args.output, os.path.basename(path))
                else:
                    assert len(args.input) == 1, "Please specify a directory with args.output"
                    out_filename = args.output
                visualized_output.save(out_filename)
            else:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
                if cv2.waitKey(0) == 27:
                    break  # esc to quit
    elif args.webcam:
        assert args.input is None, "Cannot have both --input and --webcam!"
        assert args.output is None, "output not yet supported with --webcam!"
        cam = cv2.VideoCapture(0)
        for vis in tqdm.tqdm(demo.run_on_video(cam)):
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, vis)
            if cv2.waitKey(1) == 27:
                break  # esc to quit
        cam.release()
        cv2.destroyAllWindows()
    elif args.video_input:
        video = cv2.VideoCapture(args.video_input)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames_per_second = video.get(cv2.CAP_PROP_FPS)
        num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        basename = os.path.basename(args.video_input)
        codec, file_ext = (
            ("x264", ".mkv") if test_opencv_video_format("x264", ".mkv") else ("mp4v", ".mp4")
        )
        if codec == ".mp4v":
            warnings.warn("x264 codec not available, switching to mp4v")
        if args.output:
            if os.path.isdir(args.output):
                output_fname = os.path.join(args.output, basename)
                output_fname = os.path.splitext(output_fname)[0] + file_ext
            else:
                output_fname = args.output
            assert not os.path.isfile(output_fname), output_fname
            output_file = cv2.VideoWriter(
                filename=output_fname,
                # some installation of opencv may not support x264 (due to its license),
                # you can try other format (e.g. MPEG)
                fourcc=cv2.VideoWriter_fourcc(*codec),
                fps=float(frames_per_second),
                frameSize=(width, height),
                isColor=True,
            )
        assert os.path.isfile(args.video_input)
        for vis_frame in tqdm.tqdm(demo.run_on_video(video), total=num_frames):
            if args.output:
                output_file.write(vis_frame)
            else:
                cv2.namedWindow(basename, cv2.WINDOW_NORMAL)
                cv2.imshow(basename, vis_frame)
                if cv2.waitKey(1) == 27:
                    break  # esc to quit
        video.release()
        if args.output:
            output_file.release()
        else:
            cv2.destroyAllWindows()
