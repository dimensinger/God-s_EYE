"""App color inference policy 0.9-area100; frozen 0.9 source stays intact."""
from pathlib import Path
import os,hashlib
VERSION='0.9-area100'
MIN_VALID_NATIVE_PIXELS=100
MARKER='# GODSEYE_APP_COLOR_AREA100'

def install():
    import cv2,numpy as np
    import core.module_d_state.cnn_synthesizer as C
    if getattr(C.crop_facelet,'godseye_policy',None)==VERSION:return
    original=C.crop_facelet
    def crop_facelet(image,cube_mask,polygon,cube_bbox):
        if cube_mask is None or not np.isfinite(polygon).all():return None
        h,w=image.shape[:2];poly=np.int32(polygon)
        x,y,bw,bh=cv2.boundingRect(poly);x0,y0,x1,y1=max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
        if x1<=x0 or y1<=y0:return None
        mask=cube_mask[y0:y1,x0:x1];pm=np.zeros(mask.shape,np.uint8);cv2.fillPoly(pm,[poly-[x0,y0]],255)
        if cv2.countNonZero(cv2.bitwise_and(pm,mask))<MIN_VALID_NATIVE_PIXELS:return None
        # Only bypass the bbox-relative threshold; the original crop keeps its
        # dimension, visible-fraction, erosion and preprocessing checks.
        return original(image,cube_mask,polygon,None)
    crop_facelet.godseye_policy=VERSION;crop_facelet.original_09=original
    C.crop_facelet=crop_facelet

def prepare_backend(root):
    path=Path(root)/'backend.py';raw=path.read_bytes();source=raw.decode('utf-8')
    if MARKER in source:return
    archive=Path(__file__).parent/'versions'/'area100_20261028';archive.mkdir(parents=True,exist_ok=True)
    saved=archive/('backend_'+hashlib.sha256(raw).hexdigest()+'.py')
    if not saved.exists():saved.write_bytes(raw)
    source+='\n'+MARKER+"\nimport sys as _area_sys\n_area_sys.path.insert(0,str(P.parents[1]/'team_service'))\nfrom color_area_policy import install as _install_color_area_policy\n_install_color_area_policy()\n"
    # Replace the directory entry, never write through the frozen-release hardlink.
    temp=path.with_name('backend.area100.tmp');temp.write_text(source,encoding='utf-8');os.replace(temp,path)
