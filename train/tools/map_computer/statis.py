# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import os
import tqdm
from multiprocessing import Pool, cpu_count
#from PIL import Image
import xml.etree.ElementTree as ET
import shutil

IMAGE_SUFFIX = (".JPG", ".jpg", ".JPEG", ".jpeg", ".PNG", ".png")

def parse_xml(xml_path):

    try:
        xml_path=open(xml_path,encoding='utf-8')
        tree = ET.parse(xml_path)
    except ET.ParseError as e:
        #print(f"Error parsing XML file {xml_path}: {str(e)}")
        # 将出错的 XML 和对应的图片移动到新的目录
        file_name = os.path.basename(xml_path)
        new_xml_path = os.path.join(error_xml_dir, file_name)
        new_image_path = os.path.join(error_xml_dir, os.path.splitext(file_name)[0] + ".jpg")
        shutil.move(xml_path, new_xml_path)
        shutil.move(os.path.splitext(xml_path)[0] + ".jpg", new_image_path)
        print("move error ",xml_path)
        return {}, []

    root = tree.getroot()
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    file_name = root.find("filename").text
    image_info = dict(file_name=file_name, height=height, width=width)
    coords = []
    for object_item in root.findall("object"):
        class_name = object_item.find("name").text
        bbox = object_item.find("bndbox")
        x_min = int(float(bbox.find('xmin').text))
        y_min = int(float(bbox.find('ymin').text))
        x_max = int(float(bbox.find('xmax').text))
        y_max = int(float(bbox.find('ymax').text))
        coords.append([[x_min, y_min, x_max, y_max], class_name])
    return image_info, coords

def statis_class_num(xml_dir):
    cls_num_dict = {}
    cls_num_file_dict = {}
    for file_name in tqdm.tqdm(os.listdir(xml_dir)):
        if not file_name.endswith('.xml'):
            continue
        file_path = os.path.join(xml_dir, file_name)
        image_info, coords = parse_xml(file_path)
        for bbox, cls_name in coords:
            cls_num_dict[cls_name] = cls_num_dict.get(cls_name, 0) + 1
            if cls_name in cls_num_file_dict:
                cls_num_file_dict[cls_name].add(file_name)
            else:
                cls_num_file_dict[cls_name] = set()
                print("图片名称：", cls_name + ":" + file_name)
    for i in cls_num_file_dict:
        if len(cls_num_file_dict[i]) >= 0:
            cls_num_file_dict[i] = len(cls_num_file_dict[i])
    return cls_num_dict, cls_num_file_dict


if __name__ == '__main__':
    xml_dir = r"C:\Data\SlideOutput"
    error_xml_dir = r"C:\Data\error"
    if not os.path.exists(error_xml_dir):
        os.makedirs(error_xml_dir)
    res, res2 = statis_class_num(xml_dir)
    res_list = [[k, v] for k, v in res.items()]
    res_list.sort(key = lambda x:x[1])
    
    res2_list = [[k, v] for k, v in res2.items()]
    res2_list.sort(key = lambda x:x[1])
    
    
    print("每类标签标注框数量：", res_list)
    print("每类标签图片数量：", res2_list)

