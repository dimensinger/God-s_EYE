"""Offline-only memoization of the existing bbox/coverage judge, unchanged rules."""
import numpy as np
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.pose_joint_error.reevaluate_four_conditions import bbox,coverage_score
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction

class MemoJudge:
    def __init__(self,truth):
        self.truth=truth;self.scene=scene_from_gt(truth['scene']);s=self.scene
        _,self.area=bbox(s.gt_geometry,s.rvec_gt,s.tvec_gt,s.K)
        self.gids=[i for i in s.gt_render.visible_physical_ids
                   if s.gt_render.regions_by_physical_id[i].view_angle_deg<80.-1e-10]
        self.cache={};self.renders=0;self.coverage_calls=0
    def __call__(self,prediction):
        first=None;rows=[];s=self.scene
        for c in prediction['candidates']:
            key=(c['axis'],*c['rvec'],*c['tvec'],c['theta1_deg'],c['theta2_deg'])
            if key not in self.cache:
                geom,render=render_prediction(s,c,scale=1)
                _,area=bbox(geom,c['rvec'],c['tvec'],s.K);self.renders+=1
                self.cache[key]=dict(difference=area/self.area-1,
                    bbox_pass=abs(area/self.area-1)<=.05+1e-9,render=render)
            memo=self.cache[key]
            row=dict(candidate_id=c['candidate_id'],rank=c['rank'],
                bbox_relative_difference=memo['difference'],bbox_pass=memo['bbox_pass'],pass_all=False)
            if memo['bbox_pass'] and first is None:
                if 'coverage' not in memo:
                    memo['coverage']=coverage_score(s.gt_render,memo['render'],self.gids);self.coverage_calls+=1
                row.update(memo['coverage']);row['pass_all']=row['coverage_pass']
                if row['pass_all']: first=c['rank']
            rows.append(row)
        return dict(frame_key=self.truth['frame_key'],top16_hit=first is not None,
                    first_hit_rank=first,candidates=rows)
