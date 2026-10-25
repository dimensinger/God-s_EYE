"""Recover missing locator boxes by right-angle inference, in original coordinates.

No pixels are synthesized or rescaled beyond the existing locator preprocessing.
The accepted original detection is retained. Alternative views are only tried
when the original locator returns no box. The same 0.45 threshold is used.
"""
import time
import numpy as np
import l192_runtime as F

def inverse_boxes(boxes,turns,height,width):
    boxes=np.asarray(boxes,float).reshape(-1,4)
    if not len(boxes):return boxes
    corners=np.stack([boxes[:,[0,1]],boxes[:,[2,1]],boxes[:,[2,3]],boxes[:,[0,3]]],1)
    x,y=corners[...,0].copy(),corners[...,1].copy()
    if turns==1:corners[...,0],corners[...,1]=width-y,x
    elif turns==2:corners[...,0],corners[...,1]=width-x,height-y
    elif turns==3:corners[...,0],corners[...,1]=y,height-x
    return np.concatenate([corners.min(1),corners.max(1)],1)

def detect_boxes(request,image):
    h,w=image.shape[:2];views=[]
    side=min(h,w)
    crops=[(0,0,w,h)]
    crops += [(x,y,side,side) for y in sorted({0,(h-side)//2,h-side})
              for x in sorted({0,(w-side)//2,w-side}) if (side,side)!=(w,h)]
    for x0,y0,cw,ch,turns in [(x,y,cw,ch,t) for x,y,cw,ch in crops for t in range(4)]:
        crop=image[y0:y0+ch,x0:x0+cw]
        frame=np.ascontiguousarray(np.rot90(crop,turns))
        tensor,transform=F.letterbox(frame,192)
        request.infer({0:tensor},share_inputs=True)
        outputs=[request.get_output_tensor(i).data.copy() for i in range(3)]
        boxes,scores,_=F.decode_l192_locator(outputs,192,.45,.50)
        boxes=F.restore_boxes(boxes,transform,frame.shape[:2])
        boxes=inverse_boxes(boxes,turns,ch,cw)
        boxes+=np.array([x0,y0,x0,y0])
        views.append(dict(turns=turns,crop_xywh=[x0,y0,cw,ch],peak=float(F.sigmoid(outputs[0]).max()),boxes=boxes.tolist(),scores=scores.tolist()))
        if (x0,y0,cw,ch,turns)==(0,0,w,h,0) and len(boxes):
            return boxes,scores,dict(recovered=False,views=views)
    boxes=np.asarray([b for v in views for b in v['boxes']],float).reshape(-1,4)
    scores=np.asarray([s for v in views for s in v['scores']],float)
    if len(boxes):
        keep,_=F.nms_classwise(boxes,scores,np.zeros(len(scores),int),.5,32)
        boxes,scores=boxes[keep],scores[keep]
    return boxes,scores,dict(recovered=bool(len(boxes)),views=views)
