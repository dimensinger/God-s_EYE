"""Full white-surface validation using the original production geometry."""
import hashlib
import cv2
import numpy as np
from core.metrics.facelet_geometry import build_facelet_geometry
from tools.pose_mixed_joint.candidate_helpers import state

class SurfaceGuard:
    def __init__(self):
        self.cache = {}
        self.rejections = []
        self.requests = 0

    def valid(self, candidate, stage):
        self.requests += 1
        q = np.asarray(candidate['q'], float) if 'q' in candidate else state(candidate)
        reason, minimum = None, None
        if q.shape != (8,) or not np.isfinite(q).all():
            reason = 'NONFINITE_OR_MALFORMED_STATE'
        elif candidate.get('axis', 'z') != 'z':
            reason = 'UNSUPPORTED_AXIS'
        else:
            key = q.tobytes()
            if key not in self.cache:
                shell = build_facelet_geometry(active_axis='z',
                    positive_layer_angle_deg=float(np.degrees(q[6])),
                    negative_layer_angle_deg=float(np.degrees(q[7])))
                R = cv2.Rodrigues(q[:3])[0]
                depth = (shell.corners_model.reshape(-1, 3) @ R.T + q[3:6])[:, 2]
                self.cache[key] = float(depth.min())
            minimum = self.cache[key]
            if not np.isfinite(minimum):
                reason, minimum = 'NONFINITE_SURFACE', None
            elif minimum <= 0.0:
                reason = 'SURFACE_CROSSES_CAMERA_PLANE'
        if reason:
            identity = candidate.get('candidate_id') or hashlib.sha1(q.tobytes()).hexdigest()[:16]
            self.rejections.append(dict(candidate_id=identity, stage=stage,
                source=candidate.get('source'), parent_id=candidate.get('parent_id'),
                source_key=str(candidate.get('source_key')), min_surface_depth=minimum,
                reason=reason))
            return False
        return True

    def filter(self, candidates, stage):
        return [c for c in candidates if self.valid(c, stage)]

    def report(self):
        return dict(check_requests=self.requests, unique_surface_checks=len(self.cache),
                    rejected_occurrences=len(self.rejections), rejections=self.rejections)
