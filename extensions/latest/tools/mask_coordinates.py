"""Undo centered aspect-preserving YOLO letterbox on an already binary mask.

Matches ultralytics.utils.ops.scale_masks(..., padding=True, mode='nearest')
for the current centered, non-scale_fill preprocessing; no model calls.
"""
import cv2
import numpy as np

def unletterbox_binary(mask, original_shape):
    mask=np.asarray(mask)
    if mask.ndim!=2 or mask.size==0:
        raise ValueError('Expected a nonempty two-dimensional mask')
    h,w=map(int,original_shape[:2])
    if min(h,w)<=0:raise ValueError('Expected positive original height and width')
    mh,mw=mask.shape
    if (mh,mw)==(h,w):return mask.astype(np.uint8,copy=False)
    gain=min(mh/h,mw/w)
    content_h,content_w=round(h*gain),round(w*gain)
    top=round((mh-content_h)/2-.1);left=round((mw-content_w)/2-.1)
    bottom,right=top+content_h,left+content_w
    if not (0<=top<bottom<=mh and 0<=left<right<=mw):
        raise ValueError('Mask shape is inconsistent with centered letterbox')
    return cv2.resize(mask[top:bottom,left:right].astype(np.uint8),
                      (w,h),interpolation=cv2.INTER_NEAREST)
