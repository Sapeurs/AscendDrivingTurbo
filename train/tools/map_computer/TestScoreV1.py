# -*- coding: utf-8 -*-
"""
Created on Wed Mar 15 09:18:27 2023

@author: Linjy
"""

from json import encoder
# from get_token import get_token
import numpy as np
from io import BytesIO
import base64
import requests
import json
import os
import tqdm
import time
from eval_util import eval_model

import warnings
import pandas as pd

IMAGE_SUFFIX = (".JPG", ".jpg", ".JPEG", ".jpeg", ".PNG", ".png")


def encode(image_path):
    with open(image_path, 'rb') as f:
        b64_code = base64.b64encode(f.read())

    return b64_code


def decode(b64_code):
    return np.loadtxt(BytesIO(base64.b64decode(b64_code)))


# "Host": "10.200.8.42"
# f95bbdf9a63742e9b606b921bd721655.apic.api.sj-dl-1.dlcloud.com
def inference_image(image_path, url, appcode, result_dir='.'):
    # token = get_token()
    # headers = {"Content-Type": "application/json",
               # "X-Apig-Appcode": appcode,
               # "X-Auth-Token": token,
               # "X-HW-ID":"9eacf8c2-402b-4265-a14a-b2a6a6fe6425",
               # "Host": "iit-online-infer.js-dl-1.dlcloud.com"  # appcode认证使用
               # "Host": "10.200.8.42"#token认证使用
               # }
    b64_code = encode(image_path).decode('utf-8')
    body = {"images": b64_code}
    #res = requests.post(url=url, json=body, headers=headers, verify=False)
    res = requests.post(url=url, json=body)
    out = res.text.encode('utf-8')

    out = json.loads(out)

    #  pd.json_normalize(out).to_csv(r"F:\00000001------华为大模型\test\\a.csv")
    #  print("AAAAAAAAAAAAAAA")
    print(out)
    final_result = out['result.jpg'][1:]

    return final_result


def eval_dir(image_dir, result_dir, url, appcode, max_retry=3):
    all_times = []
    os.makedirs(result_dir, exist_ok=True)
    for image_file in tqdm.tqdm(os.listdir(image_dir)):
        if not image_file.endswith(IMAGE_SUFFIX):
            continue

        image_path = os.path.join(image_dir, image_file)
        for i in range(max_retry):
            try:
                s = time.time()
                res = inference_image(image_path, url, appcode)
                e = time.time()
                all_times.append(e - s)
                if isinstance(res, list):
                    break
            except Exception as e:
                print(f'Inference {image_path} error {i} times')
                print(e)
                time.sleep(1)
                pass
        else:
            continue

        image_name_prefix = os.path.splitext(image_file)[0]
        save_file = os.path.join(result_dir, image_name_prefix + '.json')

        with open(save_file, 'w', encoding='utf-8') as f:
            json.dump(res, f)
    print(len(all_times))
    return sum(all_times) / len(all_times)


if __name__ == '__main__':
    # image_dir = r'F:\00000001------华为大模型\吊钩闭锁识别\南京\val' #peidaianquandai-  #diaogou-v1
    # image_dir = r'D:\1大模型\1样本\泰州配电\鸟巢\val' #anquanmao
    image_dir = r'D:\国网测试\1104\1103修正后的数据\配电无人机-sample'  # 测试图片
    # image_dir = r'F:\00000001------华为大模型\11-马甲识别\筛选后\val' #peidaianquandai  #majia
    result_dir = image_dir + '-res-1104'

    # bb41e2e0-f414-4075-a810-7a5c197386b6
    # url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/fc9d62a6-746f-48a8-8138-684abd5a7f75" #现场作业1
    # url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/3cbe737d-f24a-46a7-999e-7c861d1d3f94" #现场作业2
    # url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/b033ac6b-08f8-4906-b7ea-727fe34e55ba" #输电无人机
    # url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/1d213312-f35f-4ad7-a835-b80ad43fc1b6" #输电通道
    url = "http://192.168.1.34:64907"  # 宝物镀锌板表检

    #appcode = "a6d2e6717ef241b3b8f1abfd070cea452f163469e8d744ebb1c091d5499676aa"

    average_time = eval_dir(image_dir, result_dir, url)
    map, tr, fpr, eval_results = eval_model(image_dir, result_dir, iou_threshold=0.5, score_threshold=0.5, is_post=True)
    print('\n')
    print(f"***** [平均时间消耗]:  {average_time}s")
    # print(f"***** [mAP]:  {map}")
    # print(f"***** [发现率]:  {tr}")
    # print(f"***** [误报率]:  {fpr}")

