from __future__ import annotations
import cv2
import numpy as np
from tools.a192_pose_iou_validation.white_top5 import masks_to_sparse,compare_sparse
from tools.a192_pose_iou_validation.facelet_score import render_prediction
from tools.a192_pose_iou_validation.cubie_visibility import render_facelet_masks_with_cubie_depth
from tools.a192_pose_iou_validation.fast_adapter import FastResult

def prepare_native_gt(scene):
 masks=render_facelet_masks_with_cubie_depth(scene,scene.gt_geometry,scene.gt_render,scene.rvec_gt,scene.tvec_gt,scene.K,scale=1,active_axis=scene.axis,positive_layer_angle_deg=scene.theta1_deg,negative_layer_angle_deg=scene.theta2_deg)
 ids=[i for i,mask in masks.items() if mask.any() and scene.gt_render.regions_by_physical_id[i].view_angle_deg<80-1e-10]
 return masks_to_sparse(masks,(scene.height,scene.width)),ids

def score_native(scene,candidate,prepared):
 gt,ids=prepared
 if not ids:return {"pass":False,"reason":"NO_EVALUABLE_GT","pairs":[]}
 output={k:candidate[k] for k in ("rvec","tvec","axis","theta1_deg","theta2_deg")}
 result=FastResult("uniform_top64",True,output,{})
 geometry,render=render_prediction(scene,result,scale=1)
 if render is None or render.status.value!="OK":return {"pass":False,"reason":"RENDER_FAILED","pairs":[]}
 masks=render_facelet_masks_with_cubie_depth(scene,geometry,render,np.asarray(output["rvec"]),np.asarray(output["tvec"]),scene.K,scale=1,active_axis=output["axis"],positive_layer_angle_deg=output["theta1_deg"],negative_layer_angle_deg=output["theta2_deg"])
 score=compare_sparse(gt,masks_to_sparse(masks,(scene.height,scene.width)),ids);score["reason"]="OK";return score
