"""Same-frame ROI versus full-frame LK diagnostics; never a GT accuracy test."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(path):
    report = json.loads(path.read_text())
    log = Path(report['frame_log']['path'])
    if hashlib.sha256(log.read_bytes()).hexdigest() != report['frame_log']['sha256']:
        raise ValueError('frame log hash mismatch')
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    keyed = {(r['video_id'], r['frame_index']): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError('duplicate frame')
    return report, keyed


def stats(values):
    return {'count': len(values), 'p50': float(np.percentile(values,50)),
            'p95': float(np.percentile(values,95)), 'max': float(max(values))} if values else {'count': 0}


def compare(reference, candidate):
    a, ar = load(reference)
    b, br = load(candidate)
    if set(ar) != set(br):
        raise ValueError('comparison requires exactly the same video/frame set')
    if a['manifest_sha256'] != b['manifest_sha256'] or a['detector'].get('models') != b['detector'].get('models'):
        raise ValueError('input or detector binding changed')
    videos = []
    for vid in sorted({k[0] for k in ar}):
        keys = sorted(k for k in ar if k[0] == vid)
        distances, missing, extra, changed_status = [], 0, 0, 0
        detector_mismatches = 0
        for key in keys:
            x, y = ar[key], br[key]
            if (x['observed_points'] != y['observed_points'] or any(
                    x['detector_details'].get(k) != y['detector_details'].get(k)
                    for k in ('rois', 'high_points', 'reserve_points'))):
                detector_mismatches += 1
            changed_status += x['flow_status'] != y['flow_status']
            xp = {p['point_id']: p['xy'] for p in x['flow_points']}
            yp = {p['point_id']: p['xy'] for p in y['flow_points']}
            missing += len(xp.keys()-yp.keys())
            extra += len(yp.keys()-xp.keys())
            distances.extend(float(np.linalg.norm(np.array(xp[k])-yp[k])) for k in xp.keys() & yp.keys())
        # Timing uses identical frame keys where the reference actually attempts
        # LK. Candidate-only activity is also reported separately, never hidden.
        active_keys = [k for k in keys if not ar[k]['warmup'] and ar[k]['attempted_points'] > 0]
        actual = [br[k] for k in keys if not br[k]['warmup'] and br[k]['attempted_points'] > 0]
        videos.append({'video_id': vid, 'frames': len(keys), 'detector_mismatch_frames': detector_mismatches,
            'flow_status_changed_frames': changed_status, 'reference_points_missing_in_candidate': missing,
            'candidate_extra_points': extra, 'common_point_distance_px': stats(distances),
            'reference_active_added_ms': stats([ar[k]['timing_ms']['added_tracking'] for k in active_keys]),
            'candidate_same_frames_added_ms': stats([br[k]['timing_ms']['added_tracking'] for k in active_keys]),
            'candidate_actual_active_added_ms': stats([r['timing_ms']['added_tracking'] for r in actual]),
            'candidate_region_paths': dict(Counter(r['flow_region_audit'].get('executed') for r in actual)),
            'candidate_fallback_reasons': dict(Counter(r['flow_region_audit'].get('fallback_reason') or 'NONE' for r in actual)),
            'candidate_roi_area_fraction': stats([r['flow_region_audit']['area_fraction'] for r in actual])})
    return {'scope': 'same-frame diagnostic, no independent GT or facelet IoU',
            'reference': str(reference), 'candidate': str(candidate),
            'reference_protocol_sha256': a['protocol_sha256'], 'candidate_protocol_sha256': b['protocol_sha256'],
            'videos': videos}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = compare(args.reference, args.candidate)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
