import argparse
import os
import torch
from torchvision import datasets, transforms
from tqdm import tqdm
import timm

try:
    import torch_npu

    HAS_NPU = True
except ImportError:
    HAS_NPU = False


def get_device():
    if HAS_NPU:
        # 此处卡0为逻辑ID，不是物理ID
        device = torch.device('npu:0')
        torch.npu.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    return device


def load_model(model_name: str, weights_path: str = None):
    # 这里会自动从HuggingFace下载默认权重，但容易遇到网络不通的问题，建议还是自行下载后加载本地权重
    if weights_path is None:
        print(f"自动下载预训练权重: {model_name}")
        return timm.create_model(model_name, pretrained=True)

    print(f"加载本地 timm 权重: {weights_path}")
    model = timm.create_model(model_name, pretrained=False)

    # 支持 .safetensors 和 .pth/.bin
    if weights_path.endswith('.safetensors'):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path, device='cpu')
    else:
        ckpt = torch.load(weights_path, map_location='cpu')
        if isinstance(ckpt, dict):
            if 'state_dict' in ckpt:
                state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                state_dict = ckpt['model']
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print("Missing keys:", missing)
    if unexpected:
        # 权重文件因其完整性包含了部分非可学习参数（buffers），这些非可学习参数在模型初始化时就计算好了，无需训练更新，因此可以不关注，如需查看也可打印出来
        # print("Unexpected keys:", unexpected)
        pass

    return model


def main():
    parser = argparse.ArgumentParser(description="Swin Transformer 在 ImageNet-1k 上评估")
    parser.add_argument('--data-path', type=str, required=True,
                        help='ImageNet 数据集根目录（需包含 val/ 子目录，且 val 下有 1000 个类子目录）')
    parser.add_argument('--model-name', type=str, default='swin_base_patch4_window7_224',
                        help='timm 模型名称')
    parser.add_argument('--weights-path', type=str, default=None,
                        help='可选：本地权重路径（.safetensors 或 .pth 或 .bin）')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--num-workers', type=int, default=32)
    args = parser.parse_args()

    device = get_device()

    # === 加载模型 ===
    model = load_model(args.model_name, args.weights_path)
    model.eval()
    model = model.to(device)

    # === 数据预处理（标准 ImageNet 验证流程）===
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.exists(val_dir):
        raise ValueError(f"验证集目录不存在: {val_dir}")

    val_dataset = datasets.ImageFolder(val_dir, transform=transform)
    if len(val_dataset.classes) != 1000:
        raise ValueError(f"期望 1000 个类别，但实际检测到 {len(val_dataset.classes)} 个。"
                         "请确认 val/ 目录下有 1000 个子目录（WordNet ID 命名）。")

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda')  # NPU 不开 pin_memory
    )

    # === AMP 上下文（NPU/GPU）===
    if device.type == 'npu':
        amp_context = torch.npu.amp.autocast()
    elif device.type == 'cuda':
        amp_context = torch.cuda.amp.autocast()
    else:
        amp_context = None

    # === 推理评估 ===
    top1_correct = top5_correct = total = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="推理中"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if amp_context is not None:
                with amp_context:
                    outputs = model(images)
            else:
                outputs = model(images)

            # Top-1 和 Top-5 准确率
            _, pred_top1 = outputs.topk(1, dim=1)  # [B, 1]
            _, pred_top5 = outputs.topk(5, dim=1)  # [B, 5]

            top1_correct += pred_top1.eq(labels.view(-1, 1)).sum().item()
            top5_correct += pred_top5.eq(labels.view(-1, 1)).sum().item()
            total += labels.size(0)

    # === 输出结果 ===
    top1_acc = top1_correct / total
    top5_acc = top5_correct / total

    print("\n" + "=" * 60)
    print(f"评估完成 | 设备: {device.type.upper()} | 模型: {args.model_name}")
    print(f"Top-1 准确率: {top1_acc:.4f} ({top1_correct}/{total})")
    print(f"Top-5 准确率: {top5_acc:.4f} ({top5_correct}/{total})")
    print("=" * 60)


if __name__ == '__main__':
    main()
