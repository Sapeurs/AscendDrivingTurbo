#!/bin/bash

#CONFIG_FILE="/MaskDINO-main/configs/ade20k/semantic-segmentation/maskdino_R50_bs16_160k_steplr.yaml"
CONFIG_FILE="/MaskDINO-main/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml"
INPUT_FILE="/MaskDINO-main/datasets/images"
OUTPUT_FILE="/MaskDINO-main/datasets/results/"

# SRC="/MaskDINO-main/demo/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth"
# DST_DIR="/root/.torch/iopath_cache/detectron2/ImageNetPretrained/torchvision"

# if [ ! -d "$DST_DIR" ]; then
#     mkdir -p "$DST_DIR"
# fi

# cp "$SRC" "$DST_DIR/"

# echo "拷贝完成"

export ASCEND_RT_VISIBLE_DEVICES=4

# 执行 Python 脚本,--input "$INPUT_FILE/*.jpg"
python demo.py \
	--config-file "$CONFIG_FILE" \
	--input "$INPUT_FILE/*.jpg" \
	--output "$OUTPUT_FILE"		\
    --opts MODEL.WEIGHTS "/MaskDINO-main/demo/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth"
