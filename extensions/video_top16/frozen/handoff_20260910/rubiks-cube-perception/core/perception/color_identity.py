"""Local, soft center-color evidence from explicitly supplied Lab statistics.

Scores are uncalibrated for a new camera or cube. Multiple observations may
favor the same identity: one-to-one assignment, not an array-order recoloring
rule, resolves that conflict later. No hard identity is invented here.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import math
import cv2
import numpy as np
from core.pose.observations import KeypointKind


# The legacy reference uses W,Y,G,B,R,O; global center IDs use W,Y,G,B,O,R.
COLOR_TO_CENTER = (0, 1, 2, 3, 5, 4)


@dataclass(frozen=True)
class ColorReference:
    centers_lab8: np.ndarray
    inverse_covariance_lab8: np.ndarray
    radius_95: np.ndarray
    sha256: str
    calibration_status: str = "LEGACY_STATISTICS_UNCALIBRATED_FOR_CURRENT_SENSOR"

    @classmethod
    def load(cls, path, *, expected_sha256=None):
        payload = Path(path).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and expected_sha256.lower() != digest:
            raise ValueError("color reference SHA mismatch")
        data = json.loads(payload)
        if set(data) != {str(i) for i in range(6)}:
            raise ValueError("six explicit legacy W,Y,G,B,R,O references required")
        centers = np.array([data[str(i)]["center_lab"] for i in range(6)], dtype=np.float64)
        inverse = np.array([data[str(i)]["inv_cov"] for i in range(6)], dtype=np.float64)
        radii = np.array([data[str(i)]["radius_95"] for i in range(6)], dtype=np.float64)
        if (centers.shape != (6, 3) or inverse.shape != (6, 3, 3) or radii.shape != (6,)
                or not all(np.isfinite(a).all() for a in (centers, inverse, radii))
                or np.any(radii <= 0) or not np.allclose(inverse, inverse.transpose(0, 2, 1), atol=1e-10)
                or np.any(np.linalg.eigvalsh(inverse) <= 0)):
            raise ValueError("invalid Lab reference or inverse covariance")
        for array in (centers, inverse, radii):
            array.setflags(write=False)
        return cls(centers, inverse, radii, digest)


def _two_clusters(values):
    mean, deviation = values.mean(axis=0), values.std(axis=0)+1e-6
    centers = np.stack((mean-.5*deviation, mean+.5*deviation))
    labels = np.zeros(len(values), dtype=np.int64)
    for _ in range(10):
        labels = np.argmin(np.sum((values[:, None]-centers[None])**2, axis=2), axis=1)
        counts = np.bincount(labels, minlength=2)
        if counts.min() == 0:
            break
        updated = np.stack([values[labels == i].mean(axis=0) for i in range(2)])
        if np.max(np.abs(updated-centers)) < 1e-5:
            centers = updated
            break
        centers = updated
    return labels, int(np.argmax(np.bincount(labels, minlength=2)))


def _mahalanobis(values, reference):
    delta = values[None]-reference.centers_lab8
    return np.sqrt(np.maximum(0, np.einsum("ni,nij,nj->n", delta, reference.inverse_covariance_lab8, delta)))


def apply_center_color_evidence(image_bgr, candidates, reference, *, timestamp_s,
                                visible_probability, sampling_radius_px=None,
                                cube_short_side_px=None):
    """Sample at most 16 local 13x13 disks, retaining unknown mass and provenance.

    The legacy blue-logo/white-surround check is retained using the two sampled
    clusters. Original-pixel localization uncertainty is never inferred from
    color confidence. Mask-unknown or distant colors retain a uniform identity.
    """
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("original BGR uint8 image required")
    if cube_short_side_px is not None and (not math.isfinite(cube_short_side_px) or cube_short_side_px <= 0):
        raise ValueError("current cube extent must be positive and finite")
    radius_source = "EXPLICIT_REFERENCE_RADIUS"
    if sampling_radius_px is None:
        sampling_radius_px = float(np.clip(cube_short_side_px/20, 2, 32)) if cube_short_side_px is not None else 10.0
        radius_source = "CURRENT_CUBE_EXTENT" if cube_short_side_px is not None else "UNCALIBRATED_RADIUS_WITHOUT_SCALE"
    if not math.isfinite(sampling_radius_px) or not 2 <= sampling_radius_px <= 32:
        raise ValueError("bounded sampling radius must be within 2..32 original pixels")
    if not math.isfinite(timestamp_s):
        raise ValueError("finite measurement timestamp required")
    candidates = tuple(candidates)
    if len({c.candidate_id for c in candidates}) != len(candidates) or any(c.timestamp_s != timestamp_s for c in candidates):
        raise ValueError("unique candidates at the current image measurement time required")
    centers = [c for c in candidates if c.kind is KeypointKind.CENTER]
    if len(centers) > 16:
        raise ValueError("center overflow must be resolved by spatial coverage first")
    if not centers:
        return candidates, ()
    mask = None if visible_probability is None else np.asarray(visible_probability, dtype=np.float32)
    if mask is not None and mask.shape != image_bgr.shape[:2]:
        raise ValueError("current mask must use original-image coordinates")
    grid = np.linspace(-1, 1, 13)
    xx, yy = np.meshgrid(grid, grid)
    offsets = np.column_stack((xx.ravel(), yy.ravel()))
    offsets = offsets[np.sum(offsets**2, axis=1) <= .85**2]*sampling_radius_px
    locations = np.array([c.xy_full_px for c in centers])[:, None]+offsets[None]
    pixels = cv2.remap(image_bgr, locations[..., 0].astype(np.float32), locations[..., 1].astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab = cv2.cvtColor(pixels.astype(np.float32)/255, cv2.COLOR_BGR2Lab).astype(np.float64)
    lab[..., 0] *= 255/100
    lab[..., 1:] += 128
    probabilities = None if mask is None else cv2.remap(mask, locations[..., 0].astype(np.float32),
        locations[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    changed, diagnostics = {}, []
    for row, candidate in enumerate(centers):
        evidence = np.zeros(14)
        evidence[:6] = 1/6
        record = {"candidate_id": candidate.candidate_id, "reference_sha256": reference.sha256,
                  "calibration_status": reference.calibration_status, "unknown_weight": 1.0,
                  "sampled_positions": len(offsets), "status": "NO_CURRENT_MASK",
                  "sampling_radius_px": sampling_radius_px, "radius_source": radius_source}
        valid = np.zeros(len(offsets), bool) if probabilities is None else (
            np.isfinite(probabilities[row]) & (probabilities[row] >= .6) & (probabilities[row] <= 1))
        record["retained_positions"] = int(valid.sum())
        if valid.sum() >= 12:
            values = lab[row, valid]
            labels, dominant = _two_clusters(values)
            median = np.median(values[labels == dominant], axis=0)
            other = labels != dominant
            logo_corrected = False
            distances = np.linalg.norm(offsets[valid], axis=1)
            if other.sum() >= 5:
                other_median = np.median(values[other], axis=0)
                other_is_white = other_median[0] > 60*255/100 and abs(other_median[1]-128) < 12 and abs(other_median[2]-128) < 12
                if int(np.argmin(_mahalanobis(median, reference))) == 3 and other_is_white and distances[other].mean() > distances[~other].mean():
                    median, logo_corrected = other_median, True
            cluster_ids = [dominant] if logo_corrected else [i for i in (0, 1) if np.any(labels == i)]
            medians = [median] if logo_corrected else [np.median(values[labels == i], axis=0) for i in cluster_ids]
            shares = np.array([1.0] if logo_corrected else [np.mean(labels == i) for i in cluster_ids])
            mahal = np.stack([_mahalanobis(value, reference) for value in medians])
            logits = -.5*mahal**2
            cluster_scores = np.exp(logits-logits.max(axis=1, keepdims=True))
            cluster_scores /= cluster_scores.sum(axis=1, keepdims=True)
            support = np.clip(3-2*np.min(mahal/reference.radius_95, axis=1), 0, 1)
            winners = np.argmax(cluster_scores, axis=1)
            separation = float(np.linalg.norm(medians[0]-medians[1])) if len(medians) == 2 else 0.0
            inner = distances <= .35*sampling_radius_px
            central_shares = ([float(np.mean(labels[inner] == i)) for i in cluster_ids]
                              if np.any(inner) and not logo_corrected else shares.tolist())
            center_disagreement = (len(medians) == 2 and max(central_shares) >= .6
                                   and int(np.argmax(central_shares)) != int(np.argmax(shares)))
            mixed = (len(medians) == 2 and (shares.min() >= .15 or center_disagreement) and support.min() >= .25
                     and winners[0] != winners[1] and separation >= 12.0)
            if mixed:
                # A narrow majority is not proof that the detected center lies
                # on that sticker. Preserve both supported colors for AP3P.
                shares = np.full(2, .5)
            sigma = float(np.sqrt(np.linalg.eigvalsh(candidate.covariance_full_px2).max()))
            unknown_floor = max(.2 if mixed else .1, min(.3, .2*sigma/sampling_radius_px))
            mixture = np.sum((shares*support)[:, None]*cluster_scores, axis=0)*(1-unknown_floor)
            known_weight = float(mixture.sum())
            evidence[:6] = (1-known_weight)/6
            evidence[list(COLOR_TO_CENTER)] += mixture
            record.update(status=("MIXED_COLOR_BOUNDARY" if mixed else "SOFT_COLOR_EVIDENCE") if known_weight else "OUTSIDE_REFERENCE_SUPPORT",
                          unknown_weight=1-known_weight, distance_by_cluster_legacy_color=mahal.tolist(),
                          cluster_fractions=[float(np.mean(labels == i)) for i in cluster_ids],
                          central_cluster_fractions=central_shares, cluster_separation_lab8=separation,
                          center_vs_disk_cluster_disagreement=center_disagreement,
                          localization_sigma_max_px=sigma,
                          blue_logo_white_surround_corrected=logo_corrected)
        elif probabilities is not None:
            record["status"] = "INSUFFICIENT_TRUSTED_COLOR_PIXELS"
        if candidate.hard_identity is None:
            combined = candidate.identity_probability*evidence
            if combined.sum() > 0:
                combined /= combined.sum()
                # The reference scores are not calibrated likelihoods. Keep
                # explicit unknown mass even after combining a soft prior.
                if record["status"] not in ("NO_CURRENT_MASK", "INSUFFICIENT_TRUSTED_COLOR_PIXELS"):
                    unknown = record["unknown_weight"]
                    combined *= 1-unknown
                    combined[:6] += unknown/6
                changed[candidate.candidate_id] = replace(candidate, identity_probability=combined)
        else:
            record["hard_identity_preserved"] = candidate.hard_identity
        diagnostics.append(record)
    return tuple(changed.get(c.candidate_id, c) for c in candidates), tuple(diagnostics)
