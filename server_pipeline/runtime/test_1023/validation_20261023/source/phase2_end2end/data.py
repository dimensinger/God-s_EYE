"""输入与规范URFDLB输出契约，包含完整面内旋转。"""
import cv2
import numpy as np
from core.shared.cube_model import BASE_POSITIONS

FACE_ORDER = 'URFDLB'
CENTER_COLORS = [0, 4, 2, 1, 5, 3]
UNKNOWN = 7
# D面按展开图朝外观看的行序，独立于历史总线D行序。
CANONICAL_POSITIONS = BASE_POSITIONS.copy()
CANONICAL_POSITIONS[27:36] = BASE_POSITIONS[27:36].reshape(3, 3, 3)[::-1].reshape(9, 3)

def canonical_permutation(sigma):
    """sigma将body坐标转为标准颜色坐标；同时重排面及面内格子。"""
    rotated = BASE_POSITIONS @ np.asarray(sigma).T
    distances = np.linalg.norm(rotated[:, None] - CANONICAL_POSITIONS[None], axis=2)
    dest = distances.argmin(1)
    if len(set(dest.tolist())) != 54 or distances[np.arange(54), dest].max() > 1e-5:
        raise ValueError('sigma不是合法的魔方旋转')
    return dest

def canonicalize(values, sigma):
    out = np.empty_like(values)
    out[canonical_permutation(sigma)] = values
    return out

def letterbox(image, size=192):
    h, w = image.shape[:2]
    scale = size/max(h, w)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    out = np.zeros((size, size, 3), np.uint8)
    x, y = (size-nw)//2, (size-nh)//2
    out[y:y+nh, x:x+nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return out

def draw_net(colors, cell=24):
    """规范展开图：U在F上，D在F下，横排L F R B。"""
    out = np.full((9*cell, 12*cell, 3), 35, np.uint8)
    palette = [(245,245,245),(0,220,240),(50,160,40),(220,80,30),(40,40,220),(0,130,250),(70,70,70),(100,100,100)]
    for f, (row,col) in enumerate([(0,3),(3,6),(3,3),(6,3),(3,0),(3,9)]):
        for k in range(9):
            x,y = (col+k%3)*cell, (row+k//3)*cell
            cv2.rectangle(out,(x+1,y+1),(x+cell-2,y+cell-2),palette[int(colors[f*9+k])],-1)
    return out
