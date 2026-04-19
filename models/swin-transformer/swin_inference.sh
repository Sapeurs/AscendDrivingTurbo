#!/bin/bash

CUR_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

source /usr/local/Ascend/ascend-toolkit/set_env.sh

print_help() {
    echo "用法: sh $0 [options]"
    echo "Options:"
    echo "  -h, --help      展示这条帮助消息"
    echo "  --device-id     指定的加速卡ID，默认值：0"
    echo "  --data-path     数据集路径，默认值：./imagenet_val"
    echo "  --model-name    timm模型名称，默认值：swin_base_patch4_window7_224"
    echo "  --weights-path  模型权重路径，精确到具体权重文件，默认值：./timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k/model.safetensors"
    echo "  --batch-size    批处理规模，根据显存情况填写，默认值：512"
    echo "  --num-workers   数据加载时使用的子进程（worker）数量，根据CPU情况填写，默认值：32"
    exit 0
}

device_id=0
data_path="./imagenet_val"
model_name="swin_base_patch4_window7_224"
weights_path="./timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k/model.safetensors"
batch_size="512"
num_workers="32"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            print_help
            exit 0
            ;;
        --device-id)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--device-id' 需要一个值" >&2
                exit 1
            fi
            device_id="$2"
            shift 2
            ;;
        --data-path)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--data-path' 需要一个值" >&2
                exit 1
            fi
            data_path="$2"
            shift 2
            ;;
        --model-name)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--model-name' 需要一个值" >&2
                exit 1
            fi
            model_name="$2"
            shift 2
            ;;
        --weights-path)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--weights-path' 需要一个值" >&2
                exit 1
            fi
            weights_path="$2"
            shift 2
            ;;
        --batch-size)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--batch-size' 需要一个值" >&2
                exit 1
            fi
            batch_size="$2"
            shift 2
            ;;
        --num-workers)
            if [[ -z "${2+x}" || "${2:0:1}" == "-" ]]; then
                echo "错误: '--num-workers' 需要一个值" >&2
                exit 1
            fi
            num_workers="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1，使用 -h 或 --help 查看帮助" >&2
            exit 1
            ;;
    esac
done

export HCCL_EXEC_TIMEOUT=0
export HCCL_CONNECT_TIMEOUT=7200
export ASCEND_DEVICE_ID="${device_id}"
export ASCEND_RT_VISIBLE_DEVICES="${device_id}"
export ASCEND_LAUNCH_BLOCKING=1

python swin_inference.py \
  --data-path "${data_path}" \
  --model-name "${model_name}" \
  --weights-path "${weights_path}" \
  --batch-size "${batch_size}" \
  --num-workers "${num_workers}" 2>&1 | tee -a "${CUR_DIR}/swin_inference.log"