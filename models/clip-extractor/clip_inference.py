import pickle
import time

import ssl
import os
import clip
import torch
import torch_npu
from torch.utils.data import DataLoader
from tqdm import tqdm

from torchvision.datasets import CIFAR100
from torch_npu.contrib import transfer_to_npu

device = "npu"

def main():
    # 临时禁用 SSL 验证
    ssl._create_default_https_context = ssl._create_unverified_context
    
    # 加载模型
    model, preprocess = clip.load('ViT-L/14@336px', device)
    print("模型设备:", next(model.parameters()).device)

    # 下载并加载数据
    cifar100 = CIFAR100(root=os.path.expanduser("~/.cache"), download=True, train=False, transform=preprocess)

    # 标签序列化
    text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in cifar100.classes]).to(device)
    # 标签特征提取
    with torch.no_grad():
        text_features = model.encode_text(text_inputs)
        # 文本特征归一化 
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # 10000张图片推理耗时
    durations = 0.0  

    # 10000张图片的特征
    all_features = []
    with torch.no_grad():
        for idx, (images, labels)  in enumerate(tqdm(DataLoader(cifar100, shuffle=False,batch_size=1))):

            start_time = time.time()
            image_features = model.encode_image(images.to(device))
            end_time = time.time()

            # 单张图片推理耗时
            duration = end_time - start_time
            durations = durations + duration
            
            all_features.append(image_features)
            # 图片特征归一化    
            image_features /= image_features.norm(dim=-1, keepdim=True)
            # 图片特征与文本特征计算相似度
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            # 取相似度高的前5个
            values, indices = similarity[0].topk(5)
            # 打印预测结果
            print("\nTop predictions:\n")
            for value, index in zip(values, indices):
                print(f"{cifar100.classes[index]:>16s}: {100 * value.item():.2f}%")

    perT = durations / 10000
    print(f"单张图片的平均处理时间：{perT:.3f}")

    # 保存图片特征
    image_features = torch.cat(all_features)
    path = "image_features.pkl"
    image_features = image_features.to("cpu")
    with open(path, "wb") as f:
        pickle.dump(image_features, f)

if __name__ == "__main__":
    main()
