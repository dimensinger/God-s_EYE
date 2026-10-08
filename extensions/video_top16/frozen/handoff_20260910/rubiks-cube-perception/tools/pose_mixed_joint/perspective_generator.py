"""Offline generator facing correction. No legacy source files are modified."""
from contextlib import contextmanager
import cv2
import numpy as np
from tools.a192_pose_iou_validation.scene_generator import _ray_hit

def visible_points_perspective(points, normals, owners, mesh, rvec, tvec, K, width, height):
    R=cv2.Rodrigues(rvec)[0]
    xyz=points@R.T+np.asarray(tvec).reshape(1,3)
    ns=normals@R.T
    xy=cv2.projectPoints(points,rvec,tvec,K,None)[0].reshape(-1,2)
    triangles=(mesh.vertices@R.T+np.asarray(tvec).reshape(1,3))[mesh.triangles]
    result=np.zeros(len(points),bool)
    for i,p in enumerate(xyz):
        if p[2]<=1e-6 or not np.isfinite(xy[i]).all(): continue
        if not (0<=xy[i,0]<width and 0<=xy[i,1]<height): continue
        if not np.any(ns[i]@(-p)>1e-8): continue
        result[i]=not _ray_hit(p,triangles,mesh.cubie_ids,int(owners[i]))
    return result

@contextmanager
def corrected_generator_visibility():
    from tools.top64_uniform_error import generator_adapter as ga
    previous=ga._visible_points
    ga._visible_points=visible_points_perspective
    try: yield
    finally: ga._visible_points=previous
