"""Same diagnosed mask/color/search corrections, applied inline for timing."""
import cv2,numpy as np
from dataclasses import replace
from mask_coordinates import unletterbox_binary

def fix_segmentation(segmenter):
    original=segmenter.process
    def process(obs):
        original(obs)
        if obs.cube_mask is not None:return
        view=cv2.rotate(obs.image_bgr,cv2.ROTATE_90_COUNTERCLOCKWISE)
        result=segmenter._model(view,conf=.1,verbose=False,imgsz=1280,device='cpu')[0]
        obs.cube_mask=np.zeros(obs.image_bgr.shape[:2],np.uint8)
        if result.masks is not None:
            index=int(result.boxes.conf.cpu().numpy().argmax())
            m=unletterbox_binary(result.masks.data[index].cpu().numpy().astype(np.uint8),view.shape[:2])*255
            obs.cube_mask=cv2.rotate(m,cv2.ROTATE_90_CLOCKWISE)
    segmenter.process=process

def fix_colors(base):
    from core.module_d_state.cnn_synthesizer import physical_colors
    from core.module_d_state.bitboard_synthesizer import find_correct_rotation_from_colors,build_bitboard
    original=base.process
    def process(obs):
        original(obs)
        if obs.colors_array is None:return
        colors=np.asarray(obs.colors_array).copy();colors[obs.facelet_confidences<.7]=7;obs.colors_array=colors.tolist()
        match=find_correct_rotation_from_colors(obs.colors_array);obs.sigma=None if match is None else match[1]
        obs.cube_state=build_bitboard(physical_colors(obs.colors_array,obs.sigma),obs.theta1_deg,obs.theta2_deg)
    base.process=process
    return base

def install_search_weighting(rows):
    import core.temporal.beam_core.noise_tolerant_search as ns
    weights={r['frame_id']:min(1.,max(0.,(r['effective_observation_point_count']-4)/2)) for r in rows}
    load,expand=ns.load_observation,ns._expand
    current=[0,1.]
    def weighted_load(directory,frame):
        target,visible=load(directory,frame);current[:]=[frame,weights[frame]]
        if weights[frame]==0:target[:]=7;visible=[]
        return target,visible
    def weighted_expand(beam,table,indices,target,cfg):
        return expand(beam,table,indices,target,replace(cfg,outlier_cost=cfg.outlier_cost*current[1],mismatch_cost=cfg.mismatch_cost*current[1]))
    ns.load_observation=weighted_load;ns._expand=weighted_expand
