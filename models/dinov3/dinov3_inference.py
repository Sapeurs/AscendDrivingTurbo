import os
import pickle
import numpy as np
import torch
from torchvision.transforms import v2
import torch_npu 
from torch_npu.contrib import transfer_to_npu
from torchvision import datasets
from torch.utils.data import DataLoader
import time
from tqdm import tqdm

imagenet100_root = "./mini_imagenet" # 数据集路径
model_name = "dinov3_vits16plus" # 模型选择
weight_path = "./dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth" # 模型对应的权重文件
dinov3_path = "./dinov3" # dinov3源码路径


def make_transform(resize_size: int = 256):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])


def extract_imagenet100_batch(data_root, model, split='val', batch_size=32, output_path=None):
    """
    :param data_root: ImageNet-100根目录
    :param model: DINOv3模型
    :param split: 'train' 或 'val'
    :param batch_size: 批处理大小
    :param output_path: 输出pkl文件路径
    :return: 包含特征和标签的字典
    """
    transform = make_transform(256)
    
    # 使用ImageFolder加载数据集
    dataset = datasets.ImageFolder(
        root=os.path.join(data_root, split),
        transform=transform
    )
    
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"数据集大小: {len(dataset)} 张图片")
    print(f"类别数: {len(dataset.classes)}")
    
    device = next(model.parameters()).device
    model.eval()
    
    all_features = []
    all_labels = []
    all_paths = []
    
    duration = 0
    # 批量提取特征
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="提取特征"):
            images = images.to(device)

            start_time = time.time()
            features = model(images)
            end_time = time.time()
            duration += end_time - start_time

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_features = np.vstack(all_features)
    all_labels = np.concatenate(all_labels)

    features_dict = {
        'features_matrix': all_features,
        'labels': all_labels,
        'class_names': dataset.classes,
        'samples': dataset.samples,
    }
    
    if output_path:
        with open(output_path, 'wb') as f:
            pickle.dump(features_dict, f)
        print(f"特征已保存到: {output_path}")
    
    print(f"总推理耗时：{duration:.4f}s")
    per_time = duration/len(dataset)
    print(f"单张图片的平均推理耗时：{per_time:.4f}s")
    return features_dict


if __name__ == "__main__":
    # 设备
    device = torch.device('npu' if torch.npu.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型（PyTorch Hub）
    model = torch.hub.load(dinov3_path, model_name, source='local', weights=weight_path)
    model.to(device)
    
    features_batch = extract_imagenet100_batch(
        data_root=imagenet100_root,
        model=model,
        split='val',
        batch_size=32,
        output_path='imagenet100_val_features_batch.pkl'
    )
    
    # 加载保存的特征
    with open('./imagenet100_val_features_batch.pkl', 'rb') as f:
        loaded_features = pickle.load(f)
    
    print(f"特征矩阵形状: {loaded_features['features_matrix'].shape}")
    
    print("特征提取并保存完成。")