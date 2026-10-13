import os
import json
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom.minidom import parse
from PIL import Image



IMAGE_SUFFIX = (".JPG", ".jpg", ".JPEG", ".jpeg", ".PNG", ".png")


def parse_xml(xml_path):
    tree = ET.parse(xml_path)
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
        coords.append([class_name, [x_min, y_min, x_max, y_max]])
    return image_info, coords


def write_xml(annos, xml_file, img_file):
    """
    annos: [[class_code, class_description, score, bbox], ...]
    """
    lines_base = '<?xml version="1.0" encoding="UTF-8"?>\n\
        <annotations>\n\
        </annotations>'
    with open(xml_file, 'w') as f:
        f.write(lines_base)
    
    domTree = parse(xml_file)
    rootNode = domTree.documentElement
    customers = rootNode.getElementsByTagName("object")
    for node in customers:
        rootNode.removeChild(node)
        
    img_name = os.path.basename(img_file)
    add_nodes("filename", img_name, rootNode, domTree)
    obj_node = domTree.createElement("size")
    
    img = Image.open(img_file)
    h,w = img.size[:2]
    add_nodes("width", str(w), obj_node, domTree)
    add_nodes("height", str(h), obj_node, domTree)
    add_nodes("depth", "3", obj_node, domTree)
    
    rootNode.appendChild(obj_node)
    
    add_nodes("objectsum", str(len(annos)), rootNode, domTree)
    
    for i in range(len(annos)):
        cls_code, cls_des, score, bbox = annos[i]
        
        add_bbox(rootNode, domTree, bbox, cls_code, i)
    
    with open(xml_file, 'w', encoding='utf-8') as f:
        domTree.writexml(f, addindent=' ', encoding='utf-8')


def add_nodes(name, val, root_node, domTree):
    tmp_node = domTree.createElement(name)
    tmp_text_value = domTree.createTextNode(val)
    tmp_node.appendChild(tmp_text_value)
    root_node.appendChild(tmp_node)
    return tmp_node


def add_bbox(rootNode, domTree, bbox, ann, idx):
    obj_node = domTree.createElement("object")
    add_nodes("Serial", str(idx + 1), obj_node, domTree)
    add_nodes("name", ann, obj_node, domTree)
    add_nodes("pose", "Unspecified", obj_node, domTree)
    add_nodes("truncated", "0", obj_node, domTree)
    add_nodes("difficult", "0", obj_node, domTree)
    
    bbox_node = domTree.createElement("bndbox")
    add_nodes("xmin", str(bbox[0]), bbox_node, domTree)
    add_nodes("ymin", str(bbox[1]), bbox_node, domTree)
    add_nodes("xmax", str(bbox[2]), bbox_node, domTree)
    add_nodes("ymax", str(bbox[3]), bbox_node, domTree)
    obj_node.appendChild(bbox_node)
    
    rootNode.appendChild(obj_node)
    return obj_node


def parse_det_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        file_name = os.path.splitext(os.path.basename(json_path))[0]
        coords = []
        for object_item in data:
            class_name, score, box = object_item['label'], object_item['Score'], object_item['Box']
            bbox = [box['X'], box['Y'], box['X']+box['Width'], box['Y']+box['Height']]
            coords.append([class_name, score, bbox])
    else:
        file_name = list(data.keys())[0]
        coords = []
        for object_item in data[file_name]:
           class_name, score, box = object_item['label'], object_item['Score'], object_item['Box']
           bbox = [box['X'], box['Y'], box['X']+box['Width'], box['Y']+box['Height']]
           coords.append([class_name, score, bbox])
    return file_name, coords


def write_json(annos, json_file, image_file):
    local_service_res = []
    for item in annos:
        class_code, class_name, score, bbox = item
        
        xmin, ymin, xmax, ymax = bbox
        height = ymax - ymin 
        width = xmax - xmin
        local_service_res_item = {"Box":{"Angle": 0, 
                                         "Height": height,
                                         "Width": width,
                                         "X": xmin,
                                         "Y": ymin},
                                  "Score": score,
                                  "label": class_code}
        local_service_res.append(local_service_res_item)
    
    if not os.path.exists(json_dir):
        os.mkdir(json_dir)
    
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(local_service_res, f) 
 

def single_nms(boxes, iou_thres):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    scores = boxes[:, 4]
    areas = (x2-x1) * (y2-y1)
    keep = []
    index = np.argsort(scores)[::-1]
    while(index.size):
        i = index[0]
        keep.append(index[0])
        if(index.size == 1):
            break
        inter_x1 = np.maximum(x1[i], x1[index[1:]])
        inter_y1 = np.maximum(y1[i], y1[index[1:]])
        inter_x2 = np.minimum(x2[i], x2[index[1:]])
        inter_y2 = np.minimum(y2[i], y2[index[1:]])
        inter_area = np.maximum(inter_x2 - inter_x1, 0) * np.maximum(inter_y2 - inter_y1, 0)
        iou = inter_area / (areas[index[1:]] + areas[i] - inter_area)
        ids = np.where(iou < iou_thres)[0]
        index = index[ids+1]
    return boxes[keep]
    

def post_process(coords, iou_threshold=0.5):
    class_list = list(set([x[0] for x in coords]))
    det_results = [[] for _ in range(len(class_list))]
    for class_name, score, box in coords:
        idx = class_list.index(class_name)
        det_results[idx].append(box + [score])
    new_det_results = []
    for idx, item in enumerate(det_results):
        
        new_item = single_nms(np.array(item), iou_threshold)
        for i in range(new_item.shape[0]):
            box = new_item[i][:4].tolist()
            score = new_item[i][4]
            new_det_results.append([class_list[idx], score, box])
    return new_det_results
     


base_color = [255, 127, 0]
COLORS = []
for i in range(3):
    for j in range(3):
        for k in range(3):
            COLORS.append((base_color[i], base_color[j], base_color[k]))
            
def draw_boxes(image_path, coords, save_dir, score_threshold=0.5):
    os.makedirs(save_dir, exist_ok=True)
    # img = cv2.imread(image_path)
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
    class_list = list(set([x[0] for x in coords]))
    for item in coords:
        if len(item) == 2:
            class_name, box = item
            score = 1
        elif len(item) == 3:
            class_name, score, box = item
        else:
            raise ValueError
        if score < score_threshold:
            continue
        idx = class_list.index(class_name)
        box = list(map(int, box))
        color = COLORS[idx%len(class_name)]
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color ,4)
        label = f"{class_name} {score}"
        cv2.putText(img, label, (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        result_file = os.path.join(save_dir, os.path.basename(image_path))
        #cv2.imwrite(result_file, img)
        cv2.imencode('.jpg', img)[1].tofile(result_file)
        

def draw_det_boxes(image_path, save_path, det_results, score_threshold=0.5):
    # img = cv2.imread(image_path)
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
    for object_item in det_results:
        
        class_name, score, box = object_item['label'], object_item['Score'], object_item['Box']
        bbox = [box['X'], box['Y'], box['X']+box['Width'], box['Y']+box['Height']]
        if score < score_threshold:
            continue

        box = list(map(int, bbox))
        color = [255, 0, 0]
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color ,2)
        label = f"{class_name} {score}"
        cv2.putText(img, label, (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    #cv2.imshow('result', img)
    #cv2.waitKey(0)
    cv2.imwrite(save_path, img)
    

def draw_det_results(image_path, det_json_path, save_dir, score_threshold=0.5):
    _, coords = parse_det_json(det_json_path)
    draw_boxes(image_path, coords, save_dir, score_threshold)
    
