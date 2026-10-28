"""Persistent upstream-equivalent AFE tracking state; no video or frame processes.

Tracking operations follow upstream tracking.cpp and flow_sampling.hpp in float32.
Native AFE decoder converts BGR to GRAY8 with libswscale, so use its bundled DLL
rather than cvtColor (the two grayscale conversions differ at pixel boundaries).
"""
import ctypes
import os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'native/windows'


class NativeGray:
    def __init__(self):
        self.directory = None
        libs=Path(cv2.__file__).resolve().parent.parent/'opencv_python.libs'
        self.util = ctypes.CDLL(str(next(libs.glob('libavutil-*.so.*'))))
        self.sws = ctypes.CDLL(str(next(libs.glob('libswscale-*.so.*'))))
        self.util.av_get_pix_fmt.argtypes = [ctypes.c_char_p]
        self.util.av_get_pix_fmt.restype = ctypes.c_int
        self.bgr = self.util.av_get_pix_fmt(b'bgr24')
        self.gray = self.util.av_get_pix_fmt(b'gray')
        self.sws.sws_getCachedContext.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*7+[ctypes.c_void_p]*3
        self.sws.sws_getCachedContext.restype = ctypes.c_void_p
        self.sws.sws_scale.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
        self.sws.sws_scale.restype = ctypes.c_int
        self.sws.sws_freeContext.argtypes = [ctypes.c_void_p]
        self.ctx = None

    def __call__(self, image):
        image=np.ascontiguousarray(image,np.uint8)
        h,w=image.shape[:2]
        self.ctx=self.sws.sws_getCachedContext(self.ctx,w,h,self.bgr,w,h,self.gray,32,None,None,None)
        if not self.ctx: raise RuntimeError('Cannot create native grayscale context')
        out=np.empty((h,w),np.uint8)
        src=(ctypes.c_void_p*4)(image.ctypes.data,None,None,None)
        dst=(ctypes.c_void_p*4)(out.ctypes.data,None,None,None)
        ss=(ctypes.c_int*4)(image.strides[0],0,0,0)
        ds=(ctypes.c_int*4)(out.strides[0],0,0,0)
        if self.sws.sws_scale(self.ctx,src,ss,0,h,dst,ds)!=h: raise RuntimeError('Incomplete grayscale conversion')
        return out

    def close(self):
        if self.ctx:self.sws.sws_freeContext(self.ctx);self.ctx=None
        if self.directory is not None:
            self.directory.close()
            self.directory=None


class IncrementalAFE:
    """Call push(128x128 BGR, index, last=True at known final frame)."""
    def __init__(self, gray_mode='native'):
        self.gray_converter=NativeGray() if gray_mode=='native' else None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow.setFinestScale(1);self.flow.setPatchSize(8);self.flow.setPatchStride(8)
        self.flow.setGradientDescentIterations(12);self.flow.setVariationalRefinementIterations(0)
        self.flow.setUseSpatialPropagation(True)
        self.previous=None;self.since=0;self.selected=[];self.last_index=None

    def reset(self,w,h):
        xs=np.arange(min(1,w-1),max(min(1,w-1)+1,w-1),7,dtype=np.float32)
        ys=np.arange(min(1,h-1),max(min(1,h-1)+1,h-1),7,dtype=np.float32)
        x,y=np.meshgrid(xs,ys)
        self.origin=np.stack((x.ravel(),y.ravel()),axis=1)
        self.current=self.origin.copy();self.alive=np.ones(len(self.origin),bool)

    def push(self,image,index,last=False):
        if self.last_index is not None and index!=self.last_index+1:raise ValueError('AFE expects contiguous frame indices')
        self.last_index=index
        gray=self.gray_converter(image) if self.gray_converter else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        h,w=gray.shape
        score=0.;ratio=1.;reason='none';selected=False
        if self.previous is None:
            self.reset(w,h);selected=True;reason='first'
        else:
            flow=self.flow.calc(self.previous,gray,None)
            p=self.current
            valid=np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<=w-1)&(p[:,1]>=0)&(p[:,1]<=h-1)
            pv=p[valid];xy0=np.floor(pv).astype(np.int32);xy1=np.minimum(xy0+1,[w-1,h-1])
            dx=(pv[:,0]-xy0[:,0]).astype(np.float32)[:,None];dy=(pv[:,1]-xy0[:,1]).astype(np.float32)[:,None]
            q00=flow[xy0[:,1],xy0[:,0]];q10=flow[xy0[:,1],xy1[:,0]]
            q01=flow[xy1[:,1],xy0[:,0]];q11=flow[xy1[:,1],xy1[:,0]]
            top=q00*(np.float32(1)-dx)+q10*dx;bottom=q01*(np.float32(1)-dx)+q11*dx
            step=top*(np.float32(1)-dy)+bottom*dy
            norm=np.hypot(step[:,0],step[:,1]);maximum=np.float32(4.444444444444445)
            clipped=norm>maximum
            step[clipped]*=(maximum/np.maximum(norm[clipped],np.float32(1e-6)))[:,None]
            self.current[valid]+=step
            p=self.current;finite=np.isfinite(p).all(1)
            inside=finite&(p[:,0]>=0)&(p[:,0]<=w-1)&(p[:,1]>=0)&(p[:,1]<=h-1)
            border=np.float32(1.0666666666666667)
            lost=~finite|(p[:,0]<-border)|(p[:,0]>np.float32(w-1)+border)|(p[:,1]<-border)|(p[:,1]>np.float32(h-1)+border)
            self.alive&=~lost
            scored=self.alive&inside;delta=p[scored]-self.origin[scored]
            displacement=np.hypot(delta[:,0],delta[:,1]).astype(np.float64)
            displacement=displacement[np.isfinite(displacement)]
            score=float(np.percentile(displacement,80)) if len(displacement) else 0.
            ratio=float(scored.sum()/max(len(p),1));self.since+=1
            reasons=[]
            if self.since>=1 and score>=5.:reasons.append('motion')
            if self.since>=1 and ratio<.55:reasons.append('low_points')
            if self.since>=60:reasons.append('interval')
            selected=bool(reasons);reason='+'.join(reasons) if reasons else 'none'
        self.previous=gray
        if selected:
            self.selected.append(index);self.reset(w,h);self.since=0
        if last:
            if not selected:self.selected.append(index);selected=True;reason='final'
            else:reason+='+final' if reason else 'final'
        return dict(frame_index=index,selected=selected,reason=reason,score=score,in_bounds_ratio=ratio)

    def close(self):
        if self.gray_converter:self.gray_converter.close()
