"""Discrete layer/grid contract after the unchanged CNN samples raw angles.

No candidate reranking, thresholds, inference budgets, or baseline files change.
For normalized grid j, source_index_for_normalized_grid[j] is the raw sampled
sticker at the same physical position and with the same outward normal.
"""
from itertools import product
import math
import numpy as np
from core.shared.cube_model import (
    BASE_POSITIONS, facelet_positions_with_morphology,
    facelet_outward_normals_with_morphology,
)

FACELET_FIELDS = (
    'colors_array', 'facelet_sample_pixels', 'facelet_lab',
    'facelet_confidences', 'facelet_vis_mask', 'facelet_mahal_dist',
    'facelet_locked', 'facelet_r90_mask',
)


def _make_source_indices(k1, k2):
    raw_positions = facelet_positions_with_morphology('z', 90*k1, 90*k2)
    distance = np.linalg.norm(raw_positions[:, None] - BASE_POSITIONS[None], axis=2)
    destination_for_raw = distance.argmin(axis=1)
    if len(set(destination_for_raw.tolist())) != 54 or np.max(
            distance[np.arange(54), destination_for_raw]) > 1e-12:
        raise AssertionError('Layer rotation must be a bijection of all 54 grids')
    source_for_normalized = np.argsort(destination_for_raw)
    raw_normals = facelet_outward_normals_with_morphology('z',90*k1,90*k2)
    normal_normals = facelet_outward_normals_with_morphology('z',0,0)
    if not np.allclose(raw_normals[source_for_normalized], normal_normals,
                       atol=1e-12, rtol=0):
        raise AssertionError('Position mapping must also preserve sticker normals')
    if not np.array_equal(source_for_normalized[np.arange(4,54,9)],np.arange(4,54,9)):
        raise AssertionError('Face centers must retain their grid indices')
    source_for_normalized.setflags(write=False)
    return source_for_normalized


# The frozen NN emits angles in [0,90]; all four combinations are explicit.
SOURCE_INDEX = {(k1,k2): _make_source_indices(k1,k2)
                for k1,k2 in product((0,1), repeat=2)}


def angle_contract(theta1_deg, theta2_deg, axis='z'):
    if axis != 'z':
        raise ValueError('This frozen two-layer contract is local z only')
    raw = np.asarray([theta1_deg,theta2_deg],dtype=float)
    if not np.isfinite(raw).all() or np.any(raw < -1e-8) or np.any(raw > 90+1e-8):
        raise ValueError('Frozen raw layer angles must be finite and within [0,90]')
    k = tuple(int(math.floor((float(a)+45)/90)) for a in raw)
    signed = raw - 90*np.asarray(k)
    return dict(axis=axis,raw_theta_deg=raw.tolist(),signed_theta_deg=signed.tolist(),
                discrete_layer_turn_degrees=[90*k[0],90*k[1]],
                source_index_for_normalized_grid=SOURCE_INDEX[k].tolist(),
                contract='raw_position[source[j]] == signed_position[j]; normals equal',
                applied_after_raw_cnn=True)


def _reindex(value, indices, field):
    if value is None:
        return None
    if len(value) != 54:
        raise ValueError(f'{field} must have exactly 54 grid entries')
    if isinstance(value,np.ndarray):
        return value[indices].copy()
    if isinstance(value,tuple):
        return tuple(value[i] for i in indices)
    if isinstance(value,list):
        return [value[i] for i in indices]
    raise TypeError(f'Unsupported grid field {field}: {type(value).__name__}')


class AngleGridSynthesizer:
    """Wrap an existing CNN synthesizer; sample once, then relabel grid entries."""
    def __init__(self, original):
        self.original=original
        self.last_contract=None

    def __getattr__(self,name):
        return getattr(self.original,name)

    def process(self,obs):
        self.last_contract=None
        if obs.theta1_deg is None or obs.theta2_deg is None:
            return self.original.process(obs)
        contract=angle_contract(obs.theta1_deg,obs.theta2_deg,obs.axis or 'z')
        # All CNN projection, pixel selection and prediction use original raw q.
        result=self.original.process(obs)
        indices=np.asarray(contract['source_index_for_normalized_grid'],dtype=int)
        raw_colors=None if obs.colors_array is None else list(obs.colors_array)
        raw_sigma=None if obs.sigma is None else np.asarray(obs.sigma).copy()
        for field in FACELET_FIELDS:
            if hasattr(obs,field):
                setattr(obs,field,_reindex(getattr(obs,field),indices,field))
        obs.theta1_deg,obs.theta2_deg=contract['signed_theta_deg']
        if obs.colors_array is not None:
            from core.module_d_state.cnn_synthesizer import physical_colors
            from core.module_d_state.bitboard_synthesizer import (
                find_correct_rotation_from_colors,build_bitboard,
            )
            match=find_correct_rotation_from_colors(obs.colors_array)
            obs.sigma=match[1] if match is not None else None
            if (raw_sigma is None) != (obs.sigma is None) or (
                    raw_sigma is not None and not np.array_equal(raw_sigma,obs.sigma)):
                raise AssertionError('Grid relabeling changed center-derived orientation')
            obs.cube_state=build_bitboard(physical_colors(obs.colors_array,obs.sigma),
                                          obs.theta1_deg,obs.theta2_deg)
        contract['raw_colors_array']=raw_colors
        contract['raw_sigma']=None if raw_sigma is None else raw_sigma.tolist()
        obs.angle_grid_contract=contract
        self.last_contract=contract
        return result


def source_proof():
    """Pure geometry proof of four bijections at interior and endpoint angles."""
    rows=[]
    for k1,k2 in product((0,1),repeat=2):
        index=SOURCE_INDEX[k1,k2]
        maximum_position_error=maximum_normal_error=0.
        # These angles keep raw values in the frozen [0,90] domain.
        s1s=(0.,.001,22.5,44.999) if k1==0 else (-45.,-22.5,-.001,0.)
        s2s=(0.,.001,22.5,44.999) if k2==0 else (-45.,-22.5,-.001,0.)
        for s1,s2 in product(s1s,s2s):
            raw=(s1+90*k1,s2+90*k2)
            contract=angle_contract(*raw)
            if contract['source_index_for_normalized_grid']!=index.tolist():
                raise AssertionError('Angle decomposition and explicit mapping disagree')
            p_raw=facelet_positions_with_morphology('z',*raw)
            p_signed=facelet_positions_with_morphology('z',s1,s2)
            n_raw=facelet_outward_normals_with_morphology('z',*raw)
            n_signed=facelet_outward_normals_with_morphology('z',s1,s2)
            pe=float(np.max(np.abs(p_raw[index]-p_signed)))
            ne=float(np.max(np.abs(n_raw[index]-n_signed)))
            maximum_position_error=max(maximum_position_error,pe)
            maximum_normal_error=max(maximum_normal_error,ne)
            if pe>1e-12 or ne>1e-12:
                raise AssertionError('Raw/normalized position or normal mismatch')
        rows.append(dict(discrete_layer_turn_degrees=[90*k1,90*k2],
                         source_index_for_normalized_grid=index.tolist(),
                         angle_pairs_checked=16,maximum_position_error=maximum_position_error,
                         maximum_normal_error=maximum_normal_error))
    return dict(status='passed',geometry_only=True,no_inference_or_search=True,
                four_bijections=rows)


if __name__=='__main__':
    import json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'angle_grid_sourceproof.json'
    proof=source_proof()
    path.write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=proof['status'],output=str(path),angle_pairs=64)))
