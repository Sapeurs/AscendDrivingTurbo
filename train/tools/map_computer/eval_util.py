 # -*- coding: utf-8 -*-
import os
import copy
import numpy as np
from multiprocessing import Pool
from data_util import parse_xml, parse_det_json, post_process


def bbox_overlaps(bboxes1, bboxes2, eps=1e-6):

    bboxes1, bboxes2 = bboxes1[:, :4], bboxes2[:, :4]
    A = bboxes1.shape[0]
    B = bboxes2.shape[0]

    xy_max = np.minimum(bboxes1[:, np.newaxis, 2:].repeat(B, axis=1),
                        np.broadcast_to(bboxes2[:, 2:], (A, B, 2)))
    xy_min = np.maximum(bboxes1[:, np.newaxis, :2].repeat(B, axis=1),
                        np.broadcast_to(bboxes2[:, :2], (A, B, 2)))

    # 计算交集面积
    inter = np.clip(xy_max-xy_min, a_min=0, a_max=np.inf)
    inter = inter[:, :, 0]*inter[:, :, 1]

    # 计算每个矩阵的面积
    area_0 = ((bboxes1[:, 2]-bboxes1[:, 0])*(
        bboxes1[:, 3] - bboxes1[:, 1]))[:, np.newaxis].repeat(B, axis=1)
    area_1 = ((bboxes2[:, 2] - bboxes2[:, 0])*(
        bboxes2[:, 3] - bboxes2[:, 1]))[np.newaxis, :].repeat(A, axis=0)

    return inter/(area_0+area_1-inter)


def average_precision(recalls, precisions, mode='area'):
    """Calculate average precision (for single or multiple scales).

    Args:
        recalls (ndarray): shape (num_scales, num_dets) or (num_dets, )
        precisions (ndarray): shape (num_scales, num_dets) or (num_dets, )
        mode (str): 'area' or '11points', 'area' means calculating the area
            under precision-recall curve, '11points' means calculating
            the average precision of recalls at [0, 0.1, ..., 1]

    Returns:
        float or ndarray: calculated average precision
    """
    no_scale = False
    if recalls.ndim == 1:
        no_scale = True
        recalls = recalls[np.newaxis, :]
        precisions = precisions[np.newaxis, :]
    num_scales = recalls.shape[0]
    ap = np.zeros(num_scales, dtype=np.float32)
    if mode == 'area':
        zeros = np.zeros((num_scales, 1), dtype=recalls.dtype)
        ones = np.ones((num_scales, 1), dtype=recalls.dtype)
        mrec = np.hstack((zeros, recalls, ones))
        mpre = np.hstack((zeros, precisions, zeros))
        for i in range(mpre.shape[1] - 1, 0, -1):
            mpre[:, i - 1] = np.maximum(mpre[:, i - 1], mpre[:, i])
        for i in range(num_scales):
            ind = np.where(mrec[i, 1:] != mrec[i, :-1])[0]
            ap[i] = np.sum(
                (mrec[i, ind + 1] - mrec[i, ind]) * mpre[i, ind + 1])
    elif mode == '11points':
        for i in range(num_scales):
            for thr in np.arange(0, 1 + 1e-3, 0.1):
                precs = precisions[i, recalls[i, :] >= thr]
                prec = precs.max() if precs.size > 0 else 0
                ap[i] += prec
        ap /= 11
    else:
        raise ValueError(
            'Unrecognized mode, only "area" and "11points" are supported')
    if no_scale:
        ap = ap[0]
    return ap


def tpfp_default(det_bboxes, gt_bboxes, iou_thr=0.5):
    """Check if detected bboxes are true positive or false positive.

    Args:
        det_bbox (ndarray): Detected bboxes of this image, of shape (m, 5).
        gt_bboxes (ndarray): GT bboxes of this image, of shape (n, 4).
        iou_thr (float): IoU threshold to be considered as matched.
            Default: 0.5.

    Returns:
        tuple[np.ndarray]: (tp, fp) whose elements are 0 and 1. The shape of
            each array is (num_scales, m).
    """

    num_dets = det_bboxes.shape[0]
    num_gts = gt_bboxes.shape[0]
    tp = np.zeros(num_dets, dtype=np.float32)
    fp = np.zeros(num_dets, dtype=np.float32)

    if gt_bboxes.shape[0] == 0:
        fp[...] = 1
        return tp, fp

    ious = bbox_overlaps(det_bboxes, gt_bboxes)
    ious_max = ious.max(axis=1)
    # for each det, which gt overlaps most with it
    ious_argmax = ious.argmax(axis=1)
    # sort all dets in descending order by scores
    sort_inds = np.argsort(-det_bboxes[:, -1])
    gt_covered = np.zeros(num_gts, dtype=bool)

    for i in sort_inds:
        if ious_max[i] >= iou_thr:
            matched_gt = ious_argmax[i]
            if not gt_covered[matched_gt]:
                gt_covered[matched_gt] = True
                tp[i] = 1
            else:
                fp[i] = 1
        else:
            fp[i] = 1
    return tp, fp


class EvalDataset:
    def __init__(self, xml_list, xml_dir):
        self.xml_dir = xml_dir
        self.images = []
        self.classes = set()
        self.gts = dict()
        self.build_dataset(xml_list)

    def build_dataset(self, xml_list):
        for xml_name in xml_list:
            xml_path = os.path.join(self.xml_dir, xml_name)
            image_info, coords = parse_xml(xml_path)
            image_name = os.path.splitext(os.path.basename(xml_path))[0]
            self.images.append(image_name)
            temp_ann = dict()
            for cls_name, bbox in coords:
                self.classes.add(cls_name)
                if cls_name in temp_ann:
                    temp_ann[cls_name].append(bbox)
                else:
                    temp_ann[cls_name] = [bbox]
            self.gts[image_name] = copy.deepcopy(temp_ann)
            #print(self.gts)

    def get_single_class_gt_boxes(self, class_name):
        single_class_bbox = []
        for image in self.images:
            gt = self.gts.get(image, {})
            boxes = gt.get(class_name)
            if boxes is None:
                single_class_bbox.append(np.zeros((0, 4)))
            else:
                single_class_bbox.append(np.array(boxes))
        return single_class_bbox

    def get_single_class_det_boxes(self, det_results, class_name, threshold):
        single_class_bbox = []
        for idx, image in enumerate(self.images):
            det = det_results.get(image, [])
            temp_format_det = []
            for cls_code, score, bbox in det:
                if cls_code == class_name and score > threshold:
                    temp_bbox = bbox + [score]
                    temp_format_det.append(temp_bbox)
            if len(temp_format_det) == 0:
                single_class_bbox.append(np.zeros((0, 5)))
            else:
                single_class_bbox.append(np.array(temp_format_det))
        return single_class_bbox

    def evaluate(self, det_results, iou_thr=0.5, score_thr=0.05, nproc=1):
        pool = Pool(nproc)
        eval_results = []
        ap_list = []
        num_imgs = len(self.images)
        m1_all, m2_all, m_all = 0, 0 ,0
        for class_name in self.classes:
          
            cls_dets = self.get_single_class_det_boxes(
                det_results, class_name, score_thr)
            cls_gts = self.get_single_class_gt_boxes(class_name)
            tmp = zip(cls_dets, cls_gts, [iou_thr for _ in range(num_imgs)])
            #tpfp = pool.starmap(tpfp_default,
            #                    zip(cls_dets, cls_gts, [iou_thr for _ in range(num_imgs)]))
            tpfp = []
            for cls_det,cls_gt in zip(cls_dets,cls_gts):
                tmp_tp,tmp_fp = tpfp_default(cls_det,cls_gt,iou_thr)
                tpfp.append((tmp_tp,tmp_fp))
            tp, fp = tuple(zip(*tpfp))
            cls_gts = np.vstack(cls_gts)
            num_gts = cls_gts.shape[0]

            cls_dets = np.vstack(cls_dets)
            num_dets = cls_dets.shape[0]
            sort_inds = np.argsort(-cls_dets[:, -1])
            tp = np.hstack(tp)[sort_inds]
            fp = np.hstack(fp)[sort_inds]
            eps = np.finfo(np.float32).eps
            tp = np.cumsum(tp)
            fp = np.cumsum(fp)
            recalls = (tp / np.maximum(num_gts, eps))
            precisions = (tp / np.maximum((tp + fp), eps))
            ap = average_precision(recalls, precisions)
            if tp.size < 1:
                m1 = 0
            else:
                m1 = tp[-1]
            m2 = np.maximum(num_dets, eps)
            m = np.maximum(num_gts, eps)
            tr = m1 / m  # 发现率
            fpr = 1 - m1 / m2  # 误报率
            m_all += m
            m1_all += m1
            m2_all += m2
            # fpr = (m2-m1) / m if m1 != 0 else 0
            single_class_eval_result = {
                'class_name': str(class_name),
                'num_gts': int(num_gts),
                'num_dets': int(num_dets),
                'tp': int(m1),
                'fp': int(m2-m1),
                'tr': round(float(tr), 4),
                'fpr': round(float(fpr), 4),
                'ap': round(float(ap), 4)
            }
            eval_results.append(copy.deepcopy(single_class_eval_result))
            if num_gts > 0:
                ap_list.append(ap)
                
            print('\n')
            print(f"***** [class name]:  {str(class_name)}")
            print(f"***** [AP]:  {round(float(ap), 4)}")
            print(f"***** [发现率]:  {tr}")
            print(f"***** [误报率]:  {fpr}")

        mAP = np.array(ap_list).mean().item() if ap_list else 0.0
        #tr = np.array([item['tr'] for item in eval_results]).mean()
        #fpr = np.array([item['fpr'] for item in eval_results]).mean()
        tr = m1_all / m_all
        fpr = (m2_all - m1_all) / m2_all
        
        return float(mAP), tr, fpr, eval_results


def eval_model(xml_dir, det_dir, iou_threshold=0.5, score_threshold=0.3, post_iou=0.5, is_post=False):
    eval_data_xml_list = [item for item in os.listdir(xml_dir) if item.endswith('.xml')]
    det_result_json_list = [item for item in os.listdir(det_dir) if item.endswith('.json')]
    eval_dataset = EvalDataset(eval_data_xml_list, xml_dir)
    det_results = dict()
    for idx, file_name in enumerate(det_result_json_list):
        file_path = os.path.join(det_dir, file_name)
        image_name, coords = parse_det_json(file_path)
        if is_post:
            coords = post_process(coords, post_iou)
        det_results[image_name] = coords
    #print(det_results)
    mAP, tr, fpr, eval_results = eval_dataset.evaluate(det_results, iou_threshold, score_threshold)


    return mAP, tr, fpr, eval_results

if __name__ == '__main__':
    xml_dir = r'D:\001------------华为大模型\003--------样本处理\防外破\输电汇总val'
    det_dir = r'D:\001------------华为大模型\003--------样本处理\防外破\输电汇总val-res-v1'
    map, tr, fpr, eval_results = eval_model(xml_dir, det_dir, iou_threshold=0.5, score_threshold=0.5, is_post=False)
    print(eval_results)
    print(f"***** [mAP]:  {map}")
    print(f"***** [发现率]:  {tr}")
    print(f"***** [误报率]:  {fpr}")

 