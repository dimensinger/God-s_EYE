"""Accepted frozen full-family runtime adapter with explicit portable paths."""
from pathlib import Path
import importlib.util
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize(source_root, prior_runtime, packed, angular, shared, output, native_scanline, dependency_patch):
    """Explicit paths replace the benchmark worker's Linux locations only."""
    source_root, prior_runtime, output = map(Path, (source_root, prior_runtime, output))
    import os
    if os.environ.get('YYF_LAYER_MODE')=='unwrapped':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'angle'))
        from install_unwrapped import install
        install(str(prior_runtime))
    if not output.is_dir(): raise ValueError('Host must create a fresh output directory')
    base = prior_runtime/'project/artifacts/learned_refinement_20261012'
    speed = base/'pose_speedup_20261013'
    expdir = source_root/'plans/baseline_top1_recall_gap_20261014/family_fusedprep_batchlift706_clean1024_20261014'
    families = source_root/'plans/family_seed_recovery_20261014'
    consistency = families/'final_observation_consistency_train128_20261014'
    reuse = families/'final_strict_groups_reuse_20261014'
    dummy = families/'zero_seed_two_dummy_20261014'
    sys.path[:0] = [str(p) for p in (speed,base/'single_outlier_rescue_20261013',
        base/'alignment_rescue_20261013',base,base/'evaluation',prior_runtime/'diagnostics/failure_causes_20261013/compensation_full1024',expdir,consistency)]
    from pipeline_batch_fit import SingleOutlierPipeline
    from adapter import FrozenAdapter
    import retrieval_candidates, retrieval_carry, compensation_geometry
    from packed_members import install_packed_base, verify_asset_content
    integrity = verify_asset_content(packed)
    install_packed_base(retrieval_candidates,packed)
    import hashlib
    patch_path=Path(dependency_patch)
    if hashlib.sha256(patch_path.read_bytes()).hexdigest()!='e1a67f65093ef4166b51d70b099b9ab384dc3710acaf8af007604540a515d964':
        raise ValueError('Dependency patch source identity mismatch')
    dependency=load_module('yyf_verified_deferred_hull',patch_path)
    dependency_receipt=dependency.install(retrieval_candidates.FastDilatedHullLookup,output)
    engine = SingleOutlierPipeline('spare')
    adapter = FrozenAdapter('both',diagnostics=False)
    from lift_no_trace import install as no_trace
    no_trace(compensation_geometry)
    from batch_fit_primitives import BatchFitFrame
    from batched_rescue_lift import install as rescue_lift
    rescue_lift(BatchFitFrame,compensation_geometry,adapter)
    from batched_direct_lift import install as direct_lift
    direct_lift(retrieval_carry,compensation_geometry)
    from scanline_lookup import install as scanline
    scanline(engine.compact.base.retrieval.lookup,shared,Path(native_scanline))
    experiment = load_module('yyf_frozen_experiment',expdir/'experiment.py')
    experiment.__file__ = str(output/'experiment.py')
    experiment.source_index_path = lambda: Path(angular)
    metadata = experiment.install(engine,'coverage_v1')
    final = load_module('yyf_final_consistency',families/'final_observation_consistency_integrated_20261014/install.py')
    patches = final.install(engine,output)
    sys.path.insert(0,str(dummy))
    two = load_module('yyf_zero_seed_two_dummy',dummy/'install.py')
    patches['two_dummy'] = two.install(engine,output)
    sys.path.insert(0,str(reuse))
    import install_reuse
    patches['groups_reuse'] = install_reuse.install(output)
    from batched_rank_members import install as rank_members
    rank_members(retrieval_carry)
    return engine, adapter, dict(integrity=integrity,metadata=metadata,patches=patches,dependency=dependency_receipt)


def make_query(record, original_K):
    """Same prior video bridge: selected highest-confidence ROI -> ROI320 query.

    record: frame_id, image_size, rois[{low,high,points[{kind,xy_full,confidence}]}].
    Host frontend must already sort cube boxes by unchanged locator confidence.
    Returns None for no ROI; the host must retain that frame as empty output.
    """
    import numpy as np
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(Path(__file__).parent))
    from geometry_bridge import bridge_matrix, K0
    # The geometry bridge already consumes the actual native image extent.
    # Landscape videos need no raster resizing or aspect-ratio conversion.
    image_size = np.asarray(record['image_size'], dtype=float)
    if image_size.shape != (2,) or not np.isfinite(image_size).all() or np.any(image_size <= 0):
        raise ValueError('Invalid native image dimensions')
    if not record['rois']: return None
    roi = record['rois'][0]
    low, high = np.asarray(roi['low'],float), np.asarray(roi['high'],float)
    if not np.isclose(high[0]-low[0],high[1]-low[1]): raise ValueError('Square ROI required')
    M = bridge_matrix(original_K,record['image_size'])
    corners = np.array([[low[0],low[1],1],[high[0],low[1],1],
                        [low[0],high[1],1],[high[0],high[1],1]]) @ M.T
    canonical_low = corners[:,:2].min(0)
    canonical_side = float(np.ptp(corners[:,0]))
    scale = 320/canonical_side
    H = np.array([[scale,0,-scale*canonical_low[0]],[0,scale,-scale*canonical_low[1]],[0,0,1.]])
    points=[]
    for point in roi['points']:
        xy = (H@M@np.r_[point['xy_full'],1.])[:2]
        points.append(dict(xy=xy.tolist(),type='corner' if point['kind']=='vertex' else 'center',confidence=point['confidence']))
    return dict(id=f"yyf_{record['frame_id']:05d}",K=K0.tolist(),image_size=[1920,1080],
                H_full_to_roi=H.tolist(),points=points)


def infer_frame(engine, adapter, query):
    adapter.reset()
    return engine.infer(query)
