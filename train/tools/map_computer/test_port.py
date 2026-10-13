from json import encoder
import numpy as np
from io import BytesIO
import base64
import requests
import json
import os


def encode(image_path):
    with open(image_path, 'rb') as f:
        b64_code = base64.b64encode(f.read())
    return b64_code


def decode(b64_code):
    return np.loadtxt(BytesIO(base64.b64decode(b64_code)))


def test_post(image_path):
    b64_code = encode(image_path).decode("utf-8")
    url = 'http://192.168.1.34:57775'
    body = {"images": b64_code}
    # json_mod = json.dumps(body)
    res = requests.post(url=url, json=body)
    out_s = res.text.encode('utf-8').decode('unicode_escape')
    return out_s


def test_val(val_dir):
    class_list = os.listdir(val_dir)
    for cls in class_list:
        cls_dir = os.path.join(val_dir, cls)
        # one_omage_path = os.path.join(cls_dir, cls)
        out_s = test_post(cls_dir)
        print(out_s)


if __name__ == '__main__':
    image_path = "./xiaohai.jpg"
    print(test_post(image_path))
    # test_dir = "D:/industry/meitan/zhuyun/testdir/"
    # test_val(test_dir)