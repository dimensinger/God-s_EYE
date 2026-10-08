"""One original-video decoder, <=6 buffered source frames, anchor-box reuse."""
from pathlib import Path
import time
import cv2
import numpy as np
from afe_incremental import IncrementalAFE


def afe_roi(image,box):
    x1,y1,x2,y2=np.asarray(box,float)
    side=max(16,int(np.ceil(max(x2-x1,y2-y1)*1.10)))
    left=int(round((x1+x2-side)/2));top=int(round((y1+y2-side)/2))
    canvas=np.zeros((side,side,3),np.uint8)
    sx=max(0,left);sy=max(0,top);ex=min(image.shape[1],left+side);ey=min(image.shape[0],top+side)
    if ex>sx and ey>sy:canvas[sy-top:ey-top,sx-left:ex-left]=image[sy:ey,sx:ex]
    return cv2.resize(canvas,(128,128),interpolation=cv2.INTER_AREA),[left,top,side]


def valid_box(box):
    return box is not None and np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1]


class SingleReadStream:
    def __init__(self,video,locator,afe=None,cached_anchors=None):
        self.locator=locator;self.afe=afe or IncrementalAFE();self.video=Path(video)
        self.cap=cv2.VideoCapture(str(video));self.opens=1
        if not self.cap.isOpened():raise RuntimeError(f'Cannot open {video}')
        self.fps=float(self.cap.get(cv2.CAP_PROP_FPS));self.n=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        begin=time.perf_counter();ok,self.first=self.cap.read();first_ms=(time.perf_counter()-begin)*1000
        if not ok:raise RuntimeError('Cannot read first frame')
        self.decoded=1;self.read_calls=1;self.decode_ms=[first_ms]
        self.locator_ms=[];self.crop_ms=[];self.afe_ms=[];self.anchors=[]
        self.boxes=np.full((self.n,4),np.nan,float);self.selected=[];self.afe_events=[]
        self.peak_frames=1;self.peak_bytes=int(self.first.nbytes);self.cache=cached_anchors
        self.missing_anchors=0;self.invalid_frames=[];self.held_frames=0

    def _detect(self,index,image):
        if self.cache is not None:
            row=self.cache[index];box=row['box'];conf=row['confidence'];missing=bool(row['missing']);elapsed=0.
        else:
            begin=time.perf_counter();det=self.locator.predict(image);elapsed=(time.perf_counter()-begin)*1000
            box=det['selected_box_xyxy'];conf=det.get('selected_score');missing=not valid_box(box)
        self.locator_ms.append(elapsed)
        return box,conf,missing

    def __iter__(self):
        pending=[];prev_index=None;prev_box=None;prev_conf=None;prev_detected_conf=None;last_valid=None;recover=False
        for index in range(self.n):
            if index==0:image=self.first;self.first=None
            else:
                begin=time.perf_counter();ok,image=self.cap.read();self.decode_ms.append((time.perf_counter()-begin)*1000)
                self.read_calls+=1
                if not ok:raise RuntimeError(f'Video truncated at {index}/{self.n}')
                self.decoded+=1
            pending.append((index,image));self.peak_frames=max(self.peak_frames,len(pending))
            self.peak_bytes=max(self.peak_bytes,sum(img.nbytes for _,img in pending))
            is_anchor=index%6==0 or index==self.n-1 or recover
            if not is_anchor:continue
            box,conf,missing=self._detect(index,image);self.missing_anchors+=int(missing)
            detected_conf=None if missing else conf
            if not missing:box=np.asarray(box,float);last_valid=index;recover=False
            elif prev_box is not None and last_valid is not None and (index-last_valid)/self.fps<=.2:
                box=prev_box.copy();conf=prev_conf
            else:box=None;conf=None;recover=True
            self.anchors.append(dict(frame_index=index,missing=missing,box=None if box is None else box.tolist(),confidence=detected_conf,held_confidence=conf if missing else None))
            for j,img in pending:
                alpha=1. if prev_index is None else (j-prev_index)/(index-prev_index)
                if box is None:
                    b=prev_box.copy() if prev_box is not None and last_valid is not None and (j-last_valid)/self.fps<=.2 else None
                else:b=box.copy() if prev_box is None else (1-alpha)*prev_box+alpha*box
                source='held_previous' if missing else ('detected' if j==index else 'interpolated')
                roi=dict(box_xyxy=None if b is None else b.tolist(),source=source,anchor_indices=[prev_index if prev_index is not None else index,index],
                         valid=valid_box(b),anchor_confidences=[detected_conf if prev_index is None else prev_detected_conf,detected_conf],interpolation_alpha=alpha,
                         interpolation_wait_seconds=(index-j)/self.fps,
                         last_valid_detection_index=last_valid,last_valid_detection_timestamp_s=None if last_valid is None else last_valid/self.fps)
                frame=dict(frame_index=j,timestamp_s=j/self.fps,image=img,image_size=[img.shape[1],img.shape[0]])
                if not roi['valid']:
                    self.invalid_frames.append(j)
                    # A lost ROI breaks tracking continuity. Resume with a fresh first.
                    self.afe.previous=None;self.afe.last_index=None;self.afe.since=0
                    continue
                self.boxes[j]=b;self.held_frames+=int(source=='held_previous')
                begin=time.perf_counter();small,transform=afe_roi(img,b);self.crop_ms.append((time.perf_counter()-begin)*1000)
                roi['afe_square']=transform
                begin=time.perf_counter();decision=self.afe.push(small,j,last=j==self.n-1);self.afe_ms.append((time.perf_counter()-begin)*1000)
                self.afe_events.append(decision)
                if decision['selected']:
                    self.selected.append(j)
                    yield frame,roi,decision
                del img,small
            pending.clear();prev_index=index
            prev_detected_conf=detected_conf
            if box is not None:prev_box=box;prev_conf=conf
        self.close()

    def summary(self):
        return dict(original_video_opens=self.opens,successful_original_decodes=self.decoded,original_read_calls=self.read_calls,
                    source_frames=self.n,fps=self.fps,selected_frames=len(self.selected),cache_peak_frames=self.peak_frames,
                    cache_peak_bytes=self.peak_bytes,cache_memory_definition='Pending full-frame image arrays only; excludes models, decoded codec buffers, and current consumer ROI arrays',anchor_count=len(self.anchors),missing_anchors=self.missing_anchors,
                    invalid_roi_frames=self.invalid_frames,held_roi_frames=self.held_frames,
                    no_intermediate_roi_video=True)

    def close(self):
        if self.cap is not None:self.cap.release();self.cap=None
        self.afe.close()
