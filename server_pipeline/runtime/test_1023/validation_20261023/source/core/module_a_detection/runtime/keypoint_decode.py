"""中心点与角点热图/偏移解码，部署阈值保持0.25。"""
import cv2
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def decode(heat, offsets, center_threshold=.25, vertex_threshold=.25):
    probs = sigmoid(heat)
    result = []
    kernel = np.ones((3, 3), np.uint8)
    for channel, (kind, threshold) in enumerate((('center', center_threshold), ('vertex', vertex_threshold))):
        maxima = cv2.dilate(probs[channel], kernel)
        ys, xs = np.where((probs[channel] >= threshold) & (probs[channel] >= maxima - 1e-12))
        if len(xs) == 0:
            continue
        scores = probs[channel, ys, xs]
        for j in np.argsort(-scores, kind='stable')[:32]:
            y, x = int(ys[j]), int(xs[j])
            dx = float(sigmoid(offsets[channel * 2, y, x]))
            dy = float(sigmoid(offsets[channel * 2 + 1, y, x]))
            result.append({'kind': kind, 'confidence': float(scores[j]),
                           'xy_norm': [(x + dx) / 80., (y + dy) / 80.]})
    return result
