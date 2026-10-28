"""Module A生产推理：D50定位、neck-mild关键点、原图坐标恢复。"""
import time
from pathlib import Path
import numpy as np
import os
from .locator_runner import OVRunner, E, ov
from .keypoint_decode import decode

def native_observation(record,K):
    points={'center':[],'vertex':[]}
    for p in record['points']:
        points[p['kind']].append({k:p[k] for k in ('xy_full','confidence','crop_side_x','crop_side_y') if k in p})
    return dict(frame_key=record.get('frame_key','frame'),coordinate_space='native_pixels',K=np.asarray(K).tolist(),image_size=record['image_size'],distortion_coefficients=[0.]*5,
        observed_rois=[] if record.get('roi_xyxy') is None else [dict(roi=record['roi_xyxy'],box_xyxy=record['locator_box_xyxy'],points=points)])

class Frontend:
    def __init__(self, assets=None):
        assets = Path(assets or os.environ.get('GODSEYE_TOP16_ASSETS',
                      Path(__file__).resolve().parents[3] / 'models/video_top16'))
        self.locator=OVRunner(assets/'weights/locator/detector.xml',size=320,rect=True,threads='auto',precision='F')
        self.points=ov.Core().compile_model(str(assets/'weights/keypoints/neck_mild_fp32.xml'),'CPU',{'INFERENCE_NUM_THREADS':4,'NUM_STREAMS':1,'INFERENCE_PRECISION_HINT':'f32','PERFORMANCE_HINT':'LATENCY'}).create_infer_request()
    def keypoints(self,image,box,source):
        t=time.perf_counter();r=dict(source,points=[],locator_box_xyxy=list(box),all_cube_boxes=[list(box)],locator_confidence=None,locator_confidences=[])
        low,high=E.deployed_roi(box,image.shape[:2],.25)
        if np.any(high<=low):raise ValueError('Empty ROI')
        r['roi_xyxy']=np.r_[low,high].tolist();crop=E.crop_resize(image,low,high,320)
        tensor=np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),np.float32)/255
        pre=time.perf_counter();self.points.infer({0:tensor[None]},share_inputs=True);end=time.perf_counter()
        a=np.asarray(self.points.get_output_tensor(0).data,np.float32)[0];b=np.asarray(self.points.get_output_tensor(1).data,np.float32)[0]
        heat,offset=(a,b) if a.shape[0]==2 else (b,a)
        for p in decode(heat,offset):
            r['points'].append(dict(kind=p['kind'],confidence=p['confidence'],xy_full=(low+np.asarray(p['xy_norm'])*(high-low)).tolist(),xy_roi_norm=p['xy_norm'],crop_id=0,crop_side_x=float(high[0]-low[0]),crop_side_y=float(high[1]-low[1])))
        E.deduplicate_points(r['points'],2.)
        return r,dict(point_preprocess_ms=(pre-t)*1000,point_infer_ms=(end-pre)*1000,point_postprocess_ms=(time.perf_counter()-end)*1000)
    def detect(self,image,source):
        t=time.perf_counter();d=self.locator.predict(image);ms=(time.perf_counter()-t)*1000
        if d['selected_box_xyxy'] is None:return dict(source,points=[],roi_xyxy=None,locator_box_xyxy=None,locator_confidence=None),dict(locator_ms=ms)
        r,tm=self.keypoints(image,d['selected_box_xyxy'],source)
        r.update(locator_confidence=d['selected_score'],roi_source='detected',all_cube_boxes=d['boxes_xyxy'])
        return r,dict(tm,locator_ms=ms)
    def reuse(self,image,roi,source):
        last=roi.get('last_valid_detection_timestamp_s');reason=None
        if not roi['valid'] or last is None or source['timestamp_s']-last>.2:reason='invalid_or_stale_roi'
        r=None;tm={}
        if not reason:
            r,tm=self.keypoints(image,roi['box_xyxy'],source)
            if not r['points']:reason='empty_keypoints'
        if reason:
            fresh,extra=self.detect(image,source)
            tm={k:tm.get(k,0.)+v for k,v in extra.items()}
            if fresh.get('roi_xyxy') is not None or r is None:r=fresh
        r.update(roi_source='extra_detected' if reason and r.get('roi_source')=='detected' else roi['source'],anchor_indices=roi['anchor_indices'],anchor_confidences=roi['anchor_confidences'],interpolation_alpha=roi['interpolation_alpha'],extra_detection_reason=reason,interpolation_wait_seconds=roi.get('interpolation_wait_seconds'))
        return r,tm
