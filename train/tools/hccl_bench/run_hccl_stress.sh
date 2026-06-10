#!/usr/bin/env bash

set -x

NPUS=${NPUS:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

PYTHON=${PYTHON:-"python"}

export HCCL_EXEC_TIMEOUT=0
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_WHITELIST_DISABLE=1

$PYTHON -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$NPUS \
    --master_port=$PORT \
    $(dirname "$0")/hccl_stress_test.py \
    "$@"
