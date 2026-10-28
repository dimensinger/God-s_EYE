"""Experimental causal beam with prediction proposals and independent births."""
from dataclasses import dataclass, field
import itertools
import cv2
import numpy as np
from .joint_candidate_refine import refine_observation, rotation_difference
from .robust_d4_adapter import solve_robust_d4
from .candidate_cover import facelet_descriptor, boundary_sample_distance, polygon_match_distance


def output_q(output):
    return np.r_[np.asarray(output['rvec']).ravel(),np.asarray(output['tvec']).ravel(),
                 np.radians([output['theta1_deg'],output['theta2_deg']])]


def q_output(q):
    return {'rvec':q[:3].tolist(),'tvec':q[3:6].tolist(),'axis':'z',
            'theta1_deg':float(np.degrees(q[6])),'theta2_deg':float(np.degrees(q[7]))}


def fold_angles(q):
    result = np.asarray(q,dtype=float).copy()
    result[6:] = (result[6:]+np.pi/4) % (np.pi/2)-np.pi/4
    return result


def cube_rotations():
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((-1.,1.),repeat=3):
            S = np.eye(3)[:,p]*np.array(signs)
            if np.linalg.det(S) > .5:
                yield S


ROTATIONS = tuple(cube_rotations())


def align_equivalent(q,reference):
    R = cv2.Rodrigues(q[:3])[0]
    variants = []
    for S in ROTATIONS:
        if abs(S[2,2]) < .5:
            if np.max(abs(q[6:])) > 1e-7:
                continue
            angles = q[6:].copy()
        else:
            angles = q[6:].copy() if S[2,2]>0 else q[6:][::-1].copy()
        angles += np.round((reference[6:]-angles)/(np.pi/2))*(np.pi/2)
        candidate = np.r_[cv2.Rodrigues(R@S)[0].ravel(),q[3:6],angles]
        delta = np.r_[rotation_difference(candidate[:3],reference[:3]), candidate[6:]-reference[6:]]
        variants.append((float(delta@delta),candidate))
    return min(variants,key=lambda value:value[0])[1]


@dataclass
class Track:
    q: np.ndarray
    timestamp: float
    measured_at: float
    velocity: np.ndarray = field(default_factory=lambda:np.zeros(8))
    cost: float = 0.

    def predict(self,timestamp):
        dt = timestamp-self.timestamp
        q = self.q.copy()
        R = cv2.Rodrigues(self.velocity[:3]*dt)[0] @ cv2.Rodrigues(q[:3])[0]
        q[:3] = cv2.Rodrigues(R)[0].ravel()
        q[3:] += self.velocity[3:]*dt
        return q


class CausalBeam:
    def __init__(self,solver_config,*,max_branches=64,bbox_weight=.25,motion_weight=.25):
        self.solver_config = solver_config
        self.max_branches = max_branches
        self.bbox_weight,self.motion_weight = bbox_weight,motion_weight
        self.tracks = []
        self.last_time = None
        self.last_global = -float('inf')

    def step(self,observation):
        timestamp = float(observation['timestamp_s'])
        if not np.isfinite(timestamp) or (self.last_time is not None and timestamp<=self.last_time):
            raise ValueError('strictly increasing finite timestamps required')
        predicted = [(track,track.predict(timestamp)) for track in self.tracks
                     if timestamp-track.measured_at <= .5]
        self.last_time = timestamp
        point_count = len(observation['vertices_xy'])+len(observation['centers_xy'])
        if point_count == 0:
            self.tracks = [Track(q,timestamp,track.measured_at,track.velocity,track.cost)
                           for track,q in predicted]
            return {'status':'PREDICTED_ONLY' if self.tracks else 'LOST',
                    'candidates':[{'rank':i+1,'output':q_output(fold_angles(t.q)),
                         'evidence_status':'PREDICTED_ONLY','prediction_age_s':timestamp-t.measured_at}
                        for i,t in enumerate(self.tracks)],'global_called':False}
        proposals = []
        def accept(fitted,parent,prior,source):
            if 'point_cost' not in fitted:
                return
            support = fitted['vertex_correct_count']+fitted['center_correct_count']
            if support < 3:
                return
            fitted_q = np.asarray(fitted['q'])
            if parent is None and fitted['status'] != 'CURRENT_SUPPORTED':
                return
            if parent is not None:
                fitted_q = align_equivalent(fitted_q,prior)
                dt = timestamp-parent.timestamp
                velocity = np.r_[rotation_difference(fitted_q[:3],parent.q[:3]),
                                 fitted_q[3:]-parent.q[3:]]/dt
                velocity = .5*parent.velocity+.5*velocity
                motion = np.linalg.norm(rotation_difference(fitted_q[:3],prior[:3]))
                cost = fitted['point_cost'] + self.motion_weight*motion + .8*parent.cost
            else:
                velocity,cost = np.zeros(8),fitted['point_cost']
            measured = fitted['status']=='CURRENT_SUPPORTED'
            # A partial update may refine the estimate but cannot reset the
            # lifetime of full-pose evidence indefinitely.
            measured_at = timestamp if measured else parent.measured_at
            proposals.append(( -support,cost,Track(fitted_q,timestamp,measured_at,velocity,cost),
                               source,fitted))
        def propose(q,parent,prior,source):
            # Joint optimization augments the pool; it must not replace the
            # endpoint which may already contain the correct white geometry.
            for iterations,label in ((0,'original'),(3,'refined')):
                fitted = refine_observation(fold_angles(q),observation,
                    prior_q=fold_angles(prior) if prior is not None else None,
                    motion_weight=self.motion_weight if prior is not None else 0.,
                    bbox_weight=self.bbox_weight,max_outer=iterations)
                fitted['proposal_variant'] = label
                accept(fitted,parent,prior,source)
        for parent,prior in predicted:
            propose(prior,parent,prior,'track')
        global_called = (not predicted or not proposals or timestamp-self.last_global>=1.)
        if global_called:
            candidates,diagnostics = solve_robust_d4(observation['vertices_xy'],observation['centers_xy'],
                observation['K'],image_size=observation['image_size'],config=self.solver_config)
            self.last_global = timestamp
            for candidate in candidates:
                propose(output_q(candidate['output']),None,None,'birth')
        K = np.asarray(observation['K'])
        births = sorted([p for p in proposals if p[3]=='birth'],key=lambda p:p[:2])
        ordered = births[:min(16,self.max_branches)] + sorted(proposals,key=lambda p:p[:2])
        kept,descriptors = [],[]
        seen = set()
        for p in ordered:
            if id(p) in seen:
                continue
            seen.add(id(p))
            try:
                d = facelet_descriptor(fold_angles(p[2].q),K)
            except ValueError:
                continue
            if any(boundary_sample_distance(d,old)<.5 and polygon_match_distance(d,old)<.5
                   for old in descriptors):
                continue
            descriptors.append(d)
            kept.append(p)
            if len(kept)>=self.max_branches:
                break
        self.tracks = [p[2] for p in kept]
        return {'status':'TRACKING' if kept else 'LOST', 'global_called':global_called,
            'candidates':[{'rank':i+1,'output':q_output(fold_angles(p[2].q)),
                'source':p[3],'evidence_status':p[4]['status'],'data_rank':p[4]['data_rank'],
                'proposal_variant':p[4]['proposal_variant'],
                'prediction_age_s':timestamp-p[2].measured_at} for i,p in enumerate(kept)]}
