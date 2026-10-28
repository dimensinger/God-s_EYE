"""部署用ROI、定位解码和去重，保留已验收版本的数值语义。

源自同事分支的frozen_helpers，仅保留生产调用的函数。
"""
import cv2
import numpy as np

def deployed_roi(box, hw, margin: float = 0.25):
    """裁剪定位框后扩张ROI，左上向下取整、右下向上取整，与部署模型一致。"""
    h, w = hw
    b = np.asarray(box, float).copy()
    b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
    delta = (b[2:] - b[:2]) * margin
    low = np.maximum([0, 0], np.floor(b[:2] - delta)).astype(int)
    high = np.minimum([w, h], np.ceil(b[2:] + delta)).astype(int)
    return low, high

def crop_resize(frame, low, high, size):
    """保持训练部署裁剪语义：越界区域填114，再双线性缩放。"""
    h, w = frame.shape[:2]
    low = np.asarray(low, np.int64)
    high = np.asarray(high, np.int64)
    crop = np.full((int(high[1] - low[1]), int(high[0] - low[0]), 3), 114, np.uint8)
    source_low = np.maximum(low, [0, 0])
    source_high = np.minimum(high, [w, h])
    target_low = source_low - low
    target_high = target_low + source_high - source_low
    if np.all(source_high > source_low):
        crop[target_low[1]:target_high[1], target_low[0]:target_high[0]] = \
            frame[source_low[1]:source_high[1], source_low[0]:source_high[0]]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)

def nms_classwise(boxes, scores, classes, iou_threshold, max_det=300):
    keep_all = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(-scores[idx], kind="stable")]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
            area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
            union = area_i + area_r - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
            order = rest[iou <= iou_threshold]
        keep_all.extend(keep)
    keep_all = np.asarray(sorted(keep_all), dtype=int)
    truncated = len(keep_all) > max_det
    return keep_all[:max_det], {"max_det_truncation_occurred": bool(truncated)}

def decode_detector(raw, confidence, nms_iou):
    rows = np.asarray(raw)[0].T
    class_ids = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + class_ids]
    sel = scores > confidence
    rows, class_ids, scores = rows[sel], class_ids[sel], scores[sel]
    if not len(rows):
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    kept, audit = nms_classwise(boxes, scores, class_ids, nms_iou)
    if audit["max_det_truncation_occurred"]:
        raise RuntimeError("NMS exceeded max_det")
    return boxes[kept], class_ids[kept].astype(int), scores[kept]

def restore_boxes(boxes, transform, image_hw):
    gain, left, top = transform
    out = np.asarray(boxes, dtype=np.float64).copy()
    if not len(out):
        return out
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / gain
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / gain
    h, w = image_hw
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out

def deduplicate_points(points, radius_px=2.0):
    ordered = sorted(points, key=lambda p: (-p["confidence"], p["kind"], *p["xy_full"], p["crop_id"]))
    kept = []
    for p in ordered:
        if not any(p["kind"] == q["kind"] and p["crop_id"] != q["crop_id"] and
                   np.linalg.norm(np.asarray(p["xy_full"]) - np.asarray(q["xy_full"])) <= radius_px for q in kept):
            kept.append(dict(p))
    return kept
