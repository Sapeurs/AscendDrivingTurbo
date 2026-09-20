# -*- coding: utf-8 -*-
"""msProbe dump 接入模板（PyTorch 训练 + 评测），带可开关插桩。

使用方法：不要直接跑本文件——把 4 处 [MSPROBE] 标记的代码段照搬进你的训练入口脚本。
适用：torch / torch_npu / torchrun 分布式 / 单机单卡（自动落 proc{pid} 目录）。
开关：`MSPROBE_DUMP=1 python3 train.py` 才采集；不设则所有 [MSPROBE] 段整体跳过，
     不 seed、不封装 API、无性能损耗——插桩可长期留在代码库里。
采集完成后的收尾（二选一，需与用户确认）：关闭开关（保留代码）/ 删除 [MSPROBE] 段。
"""
import argparse
import os

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# [MSPROBE] 1. 导包+开关：放在所有 import 之后、越靠前越好（确保待采 API 均被工具封装）。
#              开关关闭时下面 2/3/4 段全部不执行（零侵入）。
# ---------------------------------------------------------------------------
MSPROBE_DUMP = os.getenv("MSPROBE_DUMP", "0") == "1"

if MSPROBE_DUMP:
    from msprobe.pytorch import PrecisionDebugger, seed_all

    seed_all(seed=1234)  # [MSPROBE] 2. 固定随机性；做 NPU/GPU 比对时改 seed_all(mode=True)

    # [MSPROBE] 3. 实例化：整个进程一次，禁止放进训练循环；须与采集目标同进程
    debugger = PrecisionDebugger(config_path="./config.json")
else:
    debugger = None  # 开关关闭：循环内 `if debugger:` 全部短路


def train_one_epoch(model, criterion, optimizer, train_loader, device):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

        # [MSPROBE] 4. 训练循环三层接口。L0/mix 必须传 model；纯 L1 可写 debugger.start()
        if debugger:
            debugger.start(model)

        output = model(data)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if debugger:
            debugger.stop()   # 必须调用，否则 dump.json 不完整
            debugger.step()   # 结束当前 step 并落盘（step 范围外的迭代自动跳过采集）


@torch.no_grad()
def evaluate(model, val_loader, device):
    """评测（eval）阶段采集：与训练同样包三层接口，无反向时 stop 紧跟前向。"""
    model.eval()
    correct, total = 0, 0
    for data, target in val_loader:
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

        if debugger:                       # 评测也想采：保留；只采训练可删本 if 块
            debugger.start(model)
        output = model(data)
        if debugger:
            debugger.stop(); debugger.step()

        correct += output.argmax(dim=1).eq(target).sum().item()
        total += target.size(0)
    return 100.0 * correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default=0, type=int, help="NPU 卡 ID（单卡时 config.json 的 rank 必须为 []）")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")  # torch_npu 转译下 cuda==npu；裸 npu 写法 torch.device("npu", ...)
    torch.cuda.set_device(args.gpu)

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10)).to(device)  # TODO: 换成你的模型
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    train_loader = val_loader = None  # TODO: 换成你的 DataLoader；比对场景记得 shuffle=False

    for epoch in range(1):  # TODO: 你的 epoch 循环
        train_one_epoch(model, criterion, optimizer, train_loader, device)
        acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch} eval acc: {acc:.3f}%")

    # 采集完成的判据（stdout）：
    #   dump.json is at <dump_path>/step{N}.
    #   msprobe ends successfully.
    # 达到 config "step" 的最后一个编号后训练继续但不再采集，可 Ctrl+C。
    # 随后收尾（与用户确认二选一）：MSPROBE_DUMP 不再设置（保留插桩），或删除全部 [MSPROBE] 段。


if __name__ == "__main__":
    # 多卡 torchrun 启动时无需任何额外代码：rank 目录由工具经
    # torch.distributed.get_rank() 自动生成；仅当 get_rank 不唯一（如 sglang DP）
    # 才需要 debugger.start(model, rank_id=<进程内唯一ID>)。
    main()
