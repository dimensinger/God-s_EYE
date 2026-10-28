"""Cross-frame submission with verified exact single-frame outputs."""
import time
import numpy as np
import backend as B
from gpu_runtime import Request
from d50_runtime.locator_runner import preprocess,E,OVRunner
import openvino as ov

class Models:
    def __init__(self):
        self.gpu=B.DEVICE=='cuda'
        if self.gpu:
            self.locator=Request(B.P/'batch_models/8'/B.cfg['locator'].split('/')[-1])
            self.fine=Request(B.P/'batch_models/2/detector_strict.xml')
            self.point=Request(B.P/'batch_models/2'/B.cfg['keypoints'].split('/')[-1])
        else:
            self.locator=B.F.Locator(model_path=B.cfg['locator'])
            self.fine=OVRunner(str(B.T/'detector.xml'),size=320,rect=True,threads=4,precision='F',allow_new_shapes=True)
            _,self.point=B.F.compile_graph(ov.Core(),B.cfg['keypoints'],4)

    @staticmethod
    def run(request,inputs,size):
        tensor=np.concatenate(inputs+[inputs[-1]]*(size-len(inputs)))
        return request.infer({0:tensor},share_inputs=True)

    def coarse(self,images):
        if not self.gpu:return [self.locator.predict(image) for image in images]
        prepared=[B.F.letterbox(image,192) for image in images]
        outputs=self.run(self.locator,[p[0] for p in prepared],8);results=[]
        for i,(image,(_,transform)) in enumerate(zip(images,prepared)):
            boxes,scores,_=B.F.decode_l192_locator([o[i:i+1] for o in outputs],192,.45,.50)
            boxes=B.F.restore_boxes(boxes,transform,image.shape[:2]);order=np.argsort(-scores,kind='stable')[:16]
            results.append((boxes[order],scores[order]))
        return results

    def fine_boxes(self,images):
        if not self.gpu:return [self.fine.predict(image) for image in images]
        prepared=[preprocess(image,320,True) for image in images];outputs=self.run(self.fine,[p[0] for p in prepared],2);results=[]
        for i,(image,(_,meta)) in enumerate(zip(images,prepared)):
            boxes,classes,scores=E.decode_detector(outputs[0][i:i+1],.45,.5);boxes,scores=boxes[classes==0],scores[classes==0]
            boxes=E.restore_boxes(boxes,(meta['gain'],meta['pad_left'],meta['pad_top']),image.shape[:2]);order=np.argsort(-scores,kind='stable');boxes,scores=boxes[order],scores[order]
            results.append(dict(boxes_xyxy=boxes.tolist(),scores=scores.tolist(),selected_box_xyxy=boxes[0].tolist() if len(boxes) else None,selected_score=float(scores[0]) if len(scores) else None,all_cube_boxes=boxes.tolist(),score=float(scores[0]) if len(scores) else None,transform=meta,shape=[2,3,320,320],precision='F',batch_mode='independent_single_frame_branches'))
        return results

    def points(self,crops):
        tensors=[(np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),np.float32)/255)[None] for crop in crops]
        if self.gpu:
            out=self.run(self.point,tensors,2);pairs=[(out[0][i],out[1][i]) for i in range(len(crops))]
        else:
            pairs=[]
            for x in tensors:
                self.point.infer({0:x},share_inputs=True);pairs.append((self.point.get_output_tensor(0).data[0].copy(),self.point.get_output_tensor(1).data[0].copy()))
        return [B.F.decode_point(a,b) if a.shape[0]==2 else B.F.decode_point(b,a) for a,b in pairs]
