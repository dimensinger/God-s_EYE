"""Uncached current-frame preprocessing. Input masks/cube geometry are supplied, not inferred.
For exact frozen local reproduction use exported native RGB crops instead of original RGB crop.
Original JPEG source crop avoids export recompression and may differ slightly from training.
"""
import cv2
import numpy as np

def local_tensor(rgb, mask):
    rgb=cv2.bitwise_and(rgb,rgb,mask=mask)
    h,w=mask.shape
    if max(h,w)>128:
        s=128/max(h,w); nw,nh=max(1,round(w*s)),max(1,round(h*s))
        rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA)
        mask=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    h,w=mask.shape;s=min(64/w,64/h);nw,nh=max(1,round(w*s)),max(1,round(h*s))
    canvas=np.zeros((64,64,4),np.float32);x,y=(64-nw)//2,(64-nh)//2
    canvas[y:y+nh,x:x+nw,:3]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    canvas[y:y+nh,x:x+nw,3]=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST).astype(np.float32)/255
    return canvas.transpose(2,0,1).copy()

def global_tensor(rgb,cube_roi_xyxy):
    x1,y1,x2,y2=cube_roi_xyxy;roi=rgb[y1:y2,x1:x2];h,w=roi.shape[:2];s=min(96/w,96/h);nw,nh=max(1,round(w*s)),max(1,round(h*s));px,py=(96-nw)//2,(96-nh)//2
    canvas=np.zeros((96,96,3),np.float32);canvas[py:py+nh,px:px+nw]=cv2.resize(roi,(nw,nh),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return canvas.transpose(2,0,1).copy(),(nw/w,nh/h,px,py)

def target_position(bbox,roi,transform):
    x1,y1,x2,y2=bbox;cx,cy,_,_=roi;sx,sy,px,py=transform
    return np.array([(((x1+x2)/2-cx)*sx+px)/96,(((y1+y2)/2-cy)*sy+py)/96,(x2-x1)*sx/96,(y2-y1)*sy/96],np.float32)

def prepare_frame(rgb,cube_roi_xyxy,regions):
    """regions: list of (source_xyxy, native_uint8_mask). All arrays newly computed."""
    global_rgb,transform=global_tensor(rgb,cube_roi_xyxy);local=[];position=[]
    for bbox,mask in regions:
        x1,y1,x2,y2=bbox;crop=rgb[y1:y2,x1:x2]
        if crop.shape[:2]!=mask.shape:
            crop=cv2.resize(crop,(mask.shape[1],mask.shape[0]),interpolation=cv2.INTER_AREA)
        local.append(local_tensor(crop,mask));position.append(target_position(bbox,cube_roi_xyxy,transform))
    return np.stack(local),global_rgb,np.stack(position)
