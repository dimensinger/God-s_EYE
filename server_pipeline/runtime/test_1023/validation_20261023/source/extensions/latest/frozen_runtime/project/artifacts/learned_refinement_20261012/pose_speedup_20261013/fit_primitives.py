"""Exact coherent-fit preparation/fixed points and independent physical lifts.

All Hungarian decisions remain candidate-specific. An assignment fixed point
only skips recomputations whose inputs and deterministic result are identical.
Physical lifts share array dispatch, not pose, camera transforms or failure.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'alignment_rescue_20261013'),
                str(HERE.parent / 'evaluation'), str(HERE.parent)]
from retrieval_candidates import g, fast_modules, lift_q_fast_batch


def _readonly(value):
    value.setflags(write=False)
    return value


class MemberFitCache:
    """Only immutable library-derived member arrays and rotated vertices."""
    def __init__(self, base):
        self.base = base
        self.members = {}
        self.lifts = {}

    def member(self, member):
        member = int(member)
        if member not in self.members:
            xy, ty = self.base.member_points(member)
            xy, ty = _readonly(xy.copy()), _readonly(ty.copy())
            typed = tuple(_readonly(np.flatnonzero(ty == k)) for k in (0, 1))
            self.members[member] = xy, ty, typed
        return self.members[member]

    def lift_geometry(self, member):
        member = int(member)
        if member not in self.lifts:
            _, guard = fast_modules()
            # Keep the original singleton preparation shape and expression order.
            q = np.stack([g.raw_to_internal(self.base.parameters[member])])
            pts = np.broadcast_to(guard.VERTICES, (len(q), 24, 3)).copy()
            ang = np.where(guard.LAYER[None, :] > 0, -q[:, 6, None],
                           np.where(guard.LAYER[None, :] < 0, q[:, 7, None], 0))
            c, s = np.cos(ang), np.sin(ang)
            x, y = pts[:, :, 0].copy(), pts[:, :, 1].copy()
            pts[:, :, 0] = c * x - s * y
            pts[:, :, 1] = s * x + c * y
            rotated = pts @ Rotation.from_rotvec(q[:, :3]).as_matrix().transpose(0, 2, 1)
            self.lifts[member] = _readonly(q[0]), _readonly(rotated[0])
        return self.lifts[member]


class FitFrame:
    def __init__(self, member_cache, obs, types):
        self.member_cache = member_cache
        self.obs = np.array(obs, copy=True)
        self.types = np.array(types, copy=True)
        self.retained = {}
        self.counts = dict(coherent_fits=0, coherent_assignment_rounds=0,
                           hungarian_calls=0, fixed_point_remaining_rounds=0,
                           fixed_point_transform_reuses=0, lift_batches=0,
                           lifted_rows=0, lift_failures=0, lift_fallback_rows=0)

    def matches(self, obs, types):
        return (self.obs.dtype == obs.dtype and self.types.dtype == types.dtype
                and np.array_equal(self.obs, obs) and np.array_equal(self.types, types))

    def observation_group(self, excluded):
        if excluded not in self.retained:
            keep = np.arange(len(self.obs)) if excluded is None else np.flatnonzero(
                np.arange(len(self.obs)) != excluded)
            yy, kk = self.obs[keep], self.types[keep]
            rr = tuple(np.flatnonzero(kk == k) for k in (0, 1))
            ym = yy.mean(0)
            self.retained[excluded] = keep, yy, kk, rr, ym, yy - ym
        return self.retained[excluded]

    def fit(self, member, excluded, scale, translation, scale_bounds,
            shift_bound, fit_error):
        keep, yy, kk, rows, ym, centered_y = self.observation_group(excluded)
        xy, ty, columns = self.member_cache.member(member)
        slots = np.full(len(yy), -1)
        previous_slots = None
        s, t = scale, translation
        self.counts['coherent_fits'] += 1
        for iteration in range(3):
            self.counts['coherent_assignment_rounds'] += 1
            for kind in (0, 1):
                rr, cc = rows[kind], columns[kind]
                if len(rr) > len(cc):
                    return None
                if len(rr):
                    cost = ((yy[rr, None] - (s * xy[cc] + t)[None]) ** 2).sum(2)
                    a, b = linear_sum_assignment(cost)
                    self.counts['hungarian_calls'] += 1
                    slots[rr[a]] = cc[b]
            if previous_slots is not None and np.array_equal(slots, previous_slots):
                # Previous s/t were computed from exactly these same slots.
                # Recomputing them and every subsequent identical cost/assignment
                # returns the same bits, even when Hungarian costs contain ties.
                self.counts['fixed_point_transform_reuses'] += 1
                self.counts['fixed_point_remaining_rounds'] += 2 - iteration
                break
            x = xy[slots]
            xm = x.mean(0)
            xx = x - xm
            s = float(np.sum(xx * centered_y) / max(np.sum(xx * xx), 1e-12))
            t = ym - s * xm
            previous_slots = slots.copy()
        residual = np.linalg.norm(s * xy[slots] + t - yy, axis=1)
        if (not scale_bounds[0] <= s <= scale_bounds[1]
                or np.max(np.abs(t + (s - 1) * 160)) > shift_bound
                or residual.max() > fit_error):
            return None
        return (float(np.mean(residual ** 2)), int(member), s, t,
                float(residual.max()), slots, keep)

    def lift(self, members, transforms, roi_margin=1.5, rounds=3):
        """Return one q or None per input, preserving isolated singleton failures.

        H inverses/centers/gains retain the original scalar expressions. The
        three bbox updates run in arrays over independent surviving rows.
        """
        result = [None] * len(members)
        selected, qs, rotated, centers, desired = [], [], [], [], []
        for i, (member, H) in enumerate(zip(members, transforms)):
            try:
                q, vertices = self.member_cache.lift_geometry(member)
                center = g.apply_H(np.array([[160., 160.]]), np.linalg.inv(H))[0]
                gain = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
                target = 320 / (gain * roi_margin)
            except (ValueError, np.linalg.LinAlgError):
                self.counts['lift_failures'] += 1
                continue
            selected.append(i)
            qs.append(q)
            rotated.append(vertices)
            centers.append(center)
            desired.append(target)
        if not selected:
            return result
        self.counts['lift_batches'] += 1
        self.counts['lifted_rows'] += len(selected)
        try:
            q = np.stack(qs)
            rotated = np.stack(rotated)
            centers = np.stack(centers)
            desired = np.array(desired)
            active = np.arange(len(selected))
            denominator = np.array([g.K[0, 0], g.K[1, 1]])
            for _ in range(rounds):
                camera = rotated[active] + q[active, None, 3:6]
                bad = np.any(camera[:, :, 2] <= 1e-6 / (56 / 3), axis=1)
                self.counts['lift_failures'] += int(bad.sum())
                active = active[~bad]
                camera = camera[~bad]
                if not len(active):
                    break
                h = camera @ g.K.T
                xy = h[:, :, :2] / h[:, :, 2:]
                lo, hi = xy.min(1), xy.max(1)
                mid = (lo + hi) / 2
                side = (hi - lo).max(1)
                q[active, 3:6] *= (side / desired[active])[:, None]
                q[active, 3:5] += (centers[active] - mid) * q[active, 5, None] / denominator
            for index in active:
                if np.isfinite(q[index]).all():
                    result[selected[index]] = q[index]
                else:
                    self.counts['lift_failures'] += 1
        except (ValueError, np.linalg.LinAlgError):
            # Unusual batch dispatch failure cannot discard unrelated rows.
            for index in selected:
                try:
                    q, _ = lift_q_fast_batch([self.member_cache.base.parameters[members[index]]],
                                            transforms[index], roi_margin=roi_margin, rounds=rounds)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if np.isfinite(q).all():
                    result[index] = q[0]
                self.counts['lift_fallback_rows'] += 1
        return result

    def lift_fitted(self, fitted, H, limit, outlier=False):
        """Lift only the next needed rows; outlier failures refill as before."""
        # The original outlier loop checks its limit after appending, including
        # direct standalone calls with zero/negative limits.
        if outlier:
            limit = max(limit, 1)
        chosen = []
        position = 0
        while position < len(fitted) and len(chosen) < limit:
            batch = fitted[position:position + limit - len(chosen)]
            members, transforms, positions = [], [], []
            for offset, row in enumerate(batch):
                s, t = (row[3], row[4]) if outlier else (row[2], row[3])
                T = np.array([[s, 0, t[0]], [0, s, t[1]], [0, 0, 1.]])
                try:
                    transformed = np.linalg.inv(T) @ H
                except (ValueError, np.linalg.LinAlgError):
                    self.counts['lift_failures'] += 1
                    continue
                members.append(row[1])
                transforms.append(transformed)
                positions.append(offset)
            lifts = self.lift(members, transforms)
            for offset, q in zip(positions, lifts):
                if q is not None:
                    chosen.append((batch[offset], q))
            position += len(batch)
            if not outlier:
                break
        return chosen
