"""将Top1姿态写回数据总线，保持几何单位和数组形状。"""
import numpy as np

def apply_pose(obs,result):
    """写入Top1并清理旧姿态；完整Top16由solver另行保存。"""
    obs.rvec=obs.tvec=obs.axis=obs.theta1_deg=obs.theta2_deg=None
    obs.unreliable_layers=None
    obs.refined_corners=None if obs.corners_2d is None else obs.corners_2d.copy()
    candidates=result['prediction']['candidates']
    if not candidates:return
    c=candidates[0]
    obs.rvec=np.asarray(c['rvec'],float).reshape(3,1);obs.tvec=np.asarray(c['tvec'],float).reshape(3,1)
    obs.axis=c['axis'];obs.theta1_deg=float(c['theta1_deg']);obs.theta2_deg=float(c['theta2_deg'])
