"""Candidate-only self-visibility, including the two turning layers.

No GT state enters this module. Perspective facing and segment/triangle
occlusion use the same solid cubie dimensions as the simulation generator.
"""
from contextvars import ContextVar
from functools import lru_cache
import itertools
import cv2
import numpy as np
from .scene_generator import _build_mesh, _ray_hit, _axis_rotation

ACTIVE_IMAGE = ContextVar('candidate_visibility_image', default=None)
COORDS = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))


def visibility_masks(q, K, geometry):
    image = ACTIVE_IMAGE.get()
    if image is None:
        return np.ones(8, bool), np.ones(6, bool)
    corners = np.asarray(geometry.get_dynamic_corners('z', 0., 0.), float)
    centers = np.asarray(geometry.CENTERS_3D, float)
    return _cached(tuple(np.asarray(q,float)), tuple(np.asarray(K,float).ravel()),
                   tuple(image), tuple(corners.ravel()), tuple(centers.ravel()))


@lru_cache(maxsize=256)
def _cached(qvalues, kvals, image, corner_values, center_values):
    q=np.asarray(qvalues); K=np.asarray(kvals).reshape(3,3)
    base=np.asarray(corner_values).reshape(8,3); centers=np.asarray(center_values).reshape(6,3)
    corners=base.copy(); normals=[]
    for i,p in enumerate(base):
        turn=_axis_rotation('z', -q[6] if p[2]>0 else q[7])
        corners[i]=p@turn.T
        normals.append(np.diag(np.sign(p))@turn.T)
    mesh=_build_mesh('z',float(np.degrees(q[6])),float(np.degrees(q[7])))
    R=cv2.Rodrigues(q[:3])[0]
    triangles=(mesh.vertices@R.T+q[3:6])[mesh.triangles]
    masks=[]
    for points, ns, owner_points in [(corners,np.asarray(normals),base),
            (centers,(centers/np.linalg.norm(centers,axis=1)[:,None])[:,None,:],centers)]:
        xyz=points@R.T+q[3:6]; normal_cam=ns@R.T
        homogeneous=xyz@K.T
        xy=homogeneous[:,:2]/homogeneous[:,2:]
        owners=[int(np.flatnonzero(np.all(COORDS==np.sign(p),axis=1))[0]) for p in owner_points]
        visible=np.zeros(len(points),bool)
        for i,p in enumerate(xyz):
            if p[2]<=1e-6 or not np.isfinite(xy[i]).all():continue
            if not (0<=xy[i,0]<image[0] and 0<=xy[i,1]<image[1]):continue
            # Exact perspective view direction, rather than only normal.z.
            if not np.any(normal_cam[i]@(-p)>1e-8):continue
            if not _ray_hit(p,triangles,mesh.cubie_ids,owners[i]):visible[i]=True
        visible.setflags(write=False);masks.append(visible)
    return tuple(masks)
