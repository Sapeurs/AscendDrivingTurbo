# -*- coding: utf-8 -*-
"""
Created on Wed Mar 15 09:18:27 2023

@author: Linjy
"""

from json import encoder

import numpy as np
from io import BytesIO
import base64
import requests
import json
import os
import tqdm
import time
from eval_util import eval_model
#from get_token import get_token
#import warnings
#import pandas as pd
#import glob
import cv2
#import xml.etree.ElementTree as ET
#from xml.dom.minidom import Document
from lxml import etree

import requests
 

IMAGE_SUFFIX = (".JPG", ".jpg", ".JPEG", ".jpeg", ".PNG", ".png")

def encode(image_path):
    with open(image_path, 'rb') as f:
        b64_code = base64.b64encode(f.read())
       
    return b64_code

def decode(b64_code):
    return np.loadtxt(BytesIO(base64.b64decode(b64_code)))
#"Host": "10.200.8.42"
#f95bbdf9a63742e9b606b921bd721655.apic.api.sj-dl-1.dlcloud.com

def batched_iou(bboxes1, bboxes2, eps=1e-6):
    if len(bboxes1.shape) == 1:
        bboxes1 = bboxes1[None, ...]
    if len(bboxes2.shape) == 1:
        bboxes2 = bboxes2[None, ...]

    lt = np.maximum(bboxes1[:, None, :2],
                    bboxes2[None, :, :2])  # [N, M, 2]
    rb = np.minimum(bboxes1[:, None, 2:],
                    bboxes2[None, :, 2:])  # [N, M, 2]

    wh = np.maximum(rb - lt, 0)

    overlap = wh[..., 0] * wh[..., 1]

    area1 = (bboxes1[:, None, 2] - bboxes1[:, None, 0]) * (bboxes1[:, None, 3] - bboxes1[:, None, 1])
    area2 = (bboxes2[None, :, 2] - bboxes2[None, :, 0]) * (bboxes2[None, :, 3] - bboxes2[None, :, 1])

    union = area1 + area2 - overlap
    union = np.maximum(union, eps)
    ious = overlap / union
    return ious
def merge_boxes(boxes, scores, labels, threshold=0.1):
    iou_matrix = batched_iou(boxes, boxes)
    ignore_idxes = set()
    new_boxes = []
    new_scores = []
    new_labels = []
    keep_idxes = []
    for i, iou_vector in enumerate(iou_matrix):
        if i in ignore_idxes:
            continue
        critical_value = iou_vector > threshold
        critical_idxes = np.nonzero(critical_value)[0].tolist()

        critical_idxes.remove(i)
        cur_label = labels[i]
        critical_idxes = [idx for idx in critical_idxes if cur_label == labels[idx]]
        cur_box = boxes[i]
        cur_score = scores[i]

        keep_idxes.append(i)
        if critical_idxes:
            for idx in critical_idxes:
                ignore_idxes.add(idx)

            tmp_boxes = np.concatenate([boxes[critical_idxes, :], cur_box[None, ...]], axis=0)
            left = tmp_boxes[:, 0::2].min()
            right = tmp_boxes[:, 0::2].max()
            top = tmp_boxes[:, 1::2].min()
            bottom = tmp_boxes[:, 1::2].max()

            tmp_score = max([cur_score] + [scores[idx] for idx in ignore_idxes])
            new_boxes.append(np.array([[left, top, right, bottom]]))
            new_labels.append(np.array([cur_label]))
            new_scores.append(np.array([tmp_score]))
        else:
            new_boxes.append(cur_box[None, ...])
            new_labels.append(np.array([cur_label]))
            new_scores.append(np.array([cur_score]))

    return np.concatenate(new_boxes, axis=0), np.concatenate(new_labels, axis=0), np.concatenate(new_scores,
                                                                                                axis=0), keep_idxes
def write_xml(out_folder, json_file, new_boxes, new_labels, w, h):
    # 创建XML根元素
    root = etree.Element('annotation')

    # 添加子元素
    folder = etree.SubElement(root, 'folder')
    folder.text = 'VOC2007'

    filename = etree.SubElement(root, 'filename')
    filename.text = json_file+'.xml'
    #filename.text = escape(image_filename, entities={'"': '&quot;'}).encode('utf-8').decode('utf-8')
    path = etree.SubElement(root, 'path')
    path.text = out_folder+json_file
    size = etree.SubElement(root, 'size')
    width = etree.SubElement(size, 'width')
    width.text = str(w)
    height = etree.SubElement(size, 'height')
    height.text = str(h)


    segmented = etree.SubElement(root, 'segmented')
    segmented.text = '0'
    
    for i in range(len(new_boxes)):
        box = new_boxes[i]
        label = new_labels[i]
        obj = etree.SubElement(root, 'object')
        name = etree.SubElement(obj, 'name')
        name.text = label 
        pose = etree.SubElement(obj, 'pose')
        pose.text = 'Unspecified'
        truncated = etree.SubElement(obj, 'truncated')
        truncated.text = '0'

        difficult = etree.SubElement(obj, 'difficult')
        difficult.text = '0'

        bndbox = etree.SubElement(obj, 'bndbox')
        xmin = etree.SubElement(bndbox, 'xmin')
        xmin.text = str(box[0])
        ymin = etree.SubElement(bndbox, 'ymin')
        ymin.text = str(box[1])
        xmax = etree.SubElement(bndbox, 'xmax')
        xmax.text = str(box[2])
        ymax = etree.SubElement(bndbox, 'ymax')
        ymax.text = str(box[3])
  
    xml_tree = etree.ElementTree(root)
    xml_string = etree.tostring(root, pretty_print=True, encoding='utf-8')

        # 写入XML文件
    xml_filename = os.path.join(out_folder, os.path.splitext(json_file)[0]) + '.xml'

        #print(xml_filename)

    with open(xml_filename, 'wb') as xml_file:
        xml_file.write(xml_string)
    
def inference_image(dir_path, image_file, url, appcode, result_dir='.'):
    dbbox = []
    dscores = []
    dlabel = []
    image_path = os.path.join(dir_path, image_file)
    # token = get_token()
    headers = {"Content-Type": "application/json",
               "X-Apig-Appcode": appcode,
               #"X-Auth-Token": token,
               #"X-HW-ID":"9eacf8c2-402b-4265-a14a-b2a6a6fe6425",
               "Host": "iit-online-infer.js-dl-1.dlcloud.com"#appcode认证使用
               #"Host": "10.200.8.42"#token认证使用
               }
    b64_code = encode(image_path).decode('utf-8')
    body = {"images": b64_code}
    res = requests.post(url=url, json=body, headers=headers, verify=False)
    out = res.text.encode('utf-8')
    out = json.loads(out)
    out = out['result.jpg'][1:]
    pic_x = int(image_file.split('.')[0].split('-')[-2])
    pic_y = int(image_file.split('.')[0].split('-')[-1])
    for item in out:
        scores = item['Score']
        box = item['Box']
        label = item['label']
        xmin = box['X'] + pic_x
        ymin = box['Y'] + pic_y
        xmax = box['X'] + box['Width'] + pic_x
        ymax = box['Y'] + box['Height'] + pic_y 
        dbbox.append([xmin, ymin, xmax, ymax])
        dscores.append(scores)
        dlabel.append(label)
    return dbbox, dscores, dlabel


def split(imgname, dirsrc, crop_dir, subsize=640, gap=200, iou_thresh=0.3, ext='.jpg'):
    """
    imgname:   待裁切图像名（带扩展名）
    dirsrc:    待裁切的图像保存目录的上一个目录，默认图像与标注文件在一个文件夹下，图像在images下，标注在labelTxt下，标注文件格式为每行一个gt,
               格式为xmin,ymin,xmax,ymax,class,想读其他格式自己动手改
    dirdst:    裁切的图像保存目录的上一个目录，目录下有images,labelTxt两个目录分别保存裁切好的图像或者txt文件，
               保存的图像和txt文件名格式为 oriname_min_ymin.png(.txt),(xmin,ymin)为裁切图像在原图上的左上点坐标,txt格式和原文件格式相同
    subsize:   裁切图像的尺寸，默认为正方形，想裁切矩形自己动手改
    gap:       相邻行或列的图像重叠的宽度
    iou_thresh:小于该阈值的BBGT不会保存在对应图像的txt中（在图像过于边缘或与图像无交集）
    ext:       保存图像的格式
    """
    img = cv2.imread(os.path.join(os.path.join(dirsrc), imgname))
    img_h, img_w = img.shape[:2]
    top = 0
    reachbottom = False
    crop_list = []
    while not reachbottom:
        reachright = False
        left = 0
        if top+subsize >= img_h:
            reachbottom = True
            top = max(img_h-subsize, 0)
        while not reachright:
            if left+subsize >= img_w:
                reachright = True
                left = max(img_w-subsize, 0)
            imgsplit = img[top:min(top+subsize, img_h), left:min(left+subsize, img_w)]
            if imgsplit.shape[:2] != (subsize, subsize):
                template = np.zeros((subsize, subsize, 3), dtype=np.uint8)
                template[0:imgsplit.shape[0], 0:imgsplit.shape[1]] = imgsplit
                imgsplit = template
            cv2.imwrite(os.path.join(crop_dir, imgname.split('.')[0] + '-' + str(left) + '-' + str(top) + ext), imgsplit)
            crop_list.append(imgname.split('.')[0] + '-' + str(left) + '-' + str(top) + ext)
            left += subsize-gap
        top += subsize-gap
    return img_w, img_h, crop_list

def eval_dir(image_dir, crop_dir, result_dir, url, appcode, max_retry=1):
    all_times = []
    subsize = 640
    gap = 200
    iou_thresh = 0.5
    ext = '.jpg'
    num_thresh = 8
    crop_list = []
    abbox = []
    ascore = []
    alabel = []
    os.makedirs(result_dir, exist_ok=True)
    for image_file in tqdm.tqdm(os.listdir(image_dir)):
        abbox = []
        ascore = []
        alabel = []
        if not image_file.endswith(IMAGE_SUFFIX):
            continue
        image_path = os.path.join(image_dir, image_file)
        for i in range(max_retry):
            try:
                s = time.time()
                img_w, img_h, crop_list = split(image_file, image_dir, crop_dir, subsize, gap, iou_thresh, ext)
                for i in crop_list:
                    bbox, scores, label = inference_image(crop_dir, i, url, appcode, crop_dir)  # 对裁剪图像做推理
                    abbox = abbox + bbox
                    ascore = ascore + scores
                    alabel = alabel + label
                new_boxes, new_labels, new_scores, idxes = merge_boxes(np.array(abbox),np.array(ascore),np.array(alabel))
                write_xml(result_dir, image_file, new_boxes, new_labels, img_w, img_h)
                e = time.time()
                all_times.append(e-s)
#                if isinstance(res, list):
#                    break
            except Exception as e:                
                #print(f'Inference {image_path} error {i} times')
                #print(e)
                time.sleep(1)
                pass
        else:
            continue
                
    print(len(all_times))
    return sum(all_times) / len(all_times)
    
if __name__ == '__main__':
    #image_dir = r'F:\00000001------华为大模型\吊钩闭锁识别\南京\val' #peidaianquandai-  #diaogou-v1
    #image_dir = r'D:\1大模型\1样本\泰州配电\鸟巢\val' #anquanmao
    image_dir = r'C:\Data\testset' #测试图片
    crop_dir = r'C:\Data\heyi'
    result_dir = image_dir + '-res-1120'
 
    #bb41e2e0-f414-4075-a810-7a5c197386b6
    url = "http://192.168.1.34:64907" #宝武POC
    #url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/3cbe737d-f24a-46a7-999e-7c861d1d3f94" #现场作业2
    #url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/b033ac6b-08f8-4906-b7ea-727fe34e55ba" #输电无人机
    #url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/1d213312-f35f-4ad7-a835-b80ad43fc1b6" #输电通道
    #url = "https://f95bbdf9a63742e9b606b921bd721655.apic-api.js-dl-1.dlcloud.com/v1/infers/812384e4-0c02-4279-bc1e-12a553c683fe" #配网无人机
    
    
    appcode = "a6d2e6717ef241b3b8f1abfd070cea452f163469e8d744ebb1c091d5499676aa"
    
     
    average_time = eval_dir(image_dir, crop_dir, result_dir, url, appcode, 1)
    map, tr, fpr, eval_results = eval_model(image_dir, result_dir, iou_threshold=0.5, score_threshold=0.5, is_post=True)
    print('\n')
    print(f"***** [平均时间消耗]:  {average_time}s")
    #print(f"***** [mAP]:  {map}")
    #print(f"***** [发现率]:  {tr}")
    #print(f"***** [误报率]:  {fpr}")
    
    