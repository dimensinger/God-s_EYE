"""Auditable video diagnostics. No pose/identity/facelet acceptance claim."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

from core.perception.sparse_cube_tracker_round7 import CausalSparseCubeTracker, SparseTrackerConfig, _gray_uint8


def run_lk_replay(manifest_path, video_root=None, max_frames=None, warmup_frames=10,
                  reseed_on_lost=False, semantic_bootstrap=None,
                  bootstrap_search_frames=30, refresh_every_frames=1,
                  only_video_id=None, disable_lk=False, flow_region='full'):
    from tools.evaluate_precision_video_round7 import assess, _resolve_video_path, _seed_texture_points, _sha256, _percentiles
    if max_frames is not None and max_frames < 1:
        raise ValueError('max_frames must be positive')
    if warmup_frames < 0 or refresh_every_frames < 0:
        raise ValueError('warmup and refresh interval must be nonnegative')
    if reseed_on_lost and semantic_bootstrap is not None:
        raise ValueError('texture reseeding cannot be mixed with semantic observations')
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    readiness = assess(Path(manifest_path), video_root)
    if readiness['decision'] != 'READY_FOR_EXECUTION':
        raise ValueError(readiness['reason'])
    selected = [v for v in manifest['videos'] if only_video_id is None or v['video_id'] == only_video_id]
    if not selected:
        raise ValueError('unknown video ID')
    cv2.setNumThreads(1)
    reports, all_records = [], []
    for video in selected:
        path = _resolve_video_path(manifest, video, Path(manifest_path), video_root)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise OSError(f'cannot open video: {path}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError('video has no valid FPS; explicit timestamp source required')
        tracker = CausalSparseCubeTracker(SparseTrackerConfig(flow_region=flow_region))
        records, frame_index = [], 0
        try:
            while max_frames is None or frame_index < max_frames:
                started = time.perf_counter_ns()
                ok, frame = capture.read()
                decoded = time.perf_counter_ns()
                if not ok or frame is None:
                    if frame_index < int(video['frame_count']):
                        raise OSError(f'early decode termination at {frame_index}: {path}')
                    break
                timestamp = frame_index / fps
                # One current grayscale image shared by propagation and detector
                # ingestion. Its conversion is inside the added-stage timer.
                tracking_frame = _gray_uint8(frame) if not disable_lk else frame
                flow = tracker.track(tracking_frame, timestamp) if frame_index > 0 and not disable_lk else None
                tracked = time.perf_counter_ns()
                detector_ms, ingest_ms, reseed_ms = 0., 0., 0.
                observed, details = (), {}
                output_status = flow.status if flow else 'NO_MEASUREMENT'
                due = frame_index == 0 or (refresh_every_frames > 0 and frame_index % refresh_every_frames == 0)
                if semantic_bootstrap is not None and due:
                    t = time.perf_counter_ns()
                    observed = semantic_bootstrap.detect(frame, frame_index)
                    detector_ms = (time.perf_counter_ns()-t)/1e6
                    details = getattr(semantic_bootstrap, 'last_details', {})
                    if len(observed) >= tracker.config.minimum_points:
                        t = time.perf_counter_ns()
                        if not disable_lk:
                            tracker.ingest_measurement(tracking_frame, timestamp, observed, replace_current=True)
                        ingest_ms = (time.perf_counter_ns()-t)/1e6
                        output_status = 'MEASURED'
                    else:
                        # Detector absence is an inference outcome, not a decode failure.
                        output_status = 'DETECTOR_INSUFFICIENT_POINTS'
                elif semantic_bootstrap is None and (frame_index == 0 or (reseed_on_lost and flow and flow.status != 'TRACKED')):
                    t = time.perf_counter_ns()
                    observed = _seed_texture_points(frame)
                    if observed:
                        tracker.ingest_measurement(tracking_frame, timestamp, observed, replace_current=True)
                        output_status = 'TEXTURE_RESEEDED'
                    reseed_ms = (time.perf_counter_ns()-t)/1e6
                completed = time.perf_counter_ns()
                # Wall-clock endpoints include all online reseeding and ingestion.
                timing = {'decode': (decoded-started)/1e6, 'lk_and_checks': (tracked-decoded)/1e6,
                          'detector': detector_ms, 'ingest': ingest_ms, 'texture_reseed': reseed_ms,
                          'added_tracking': (tracked-decoded)/1e6 + ingest_ms + reseed_ms,
                          'online_without_decode': (completed-decoded)/1e6,
                          'complete_frame': (completed-started)/1e6}
                record = {'video_id': video['video_id'], 'frame_index': frame_index,
                          'timestamp_s': timestamp, 'timestamp_source': 'frame_index / container_fps',
                          'warmup': frame_index < warmup_frames, 'output_status': output_status,
                          'flow_status': flow.status if flow else 'NOT_RUN',
                          'flow_reason': flow.reason if flow else 'NOT_RUN',
                          'flow_region_audit': dict(tracker.last_flow_audit) if flow else {},
                          'attempted_points': flow.attempted_count if flow else 0,
                          'tracked_points': flow.tracked_count if flow else 0,
                          'measurement_age_ms': flow.measurement_age_ms if flow else None,
                          'flow_points': [asdict(p) for p in flow.points] if flow else [],
                          'detector_ran': semantic_bootstrap is not None and due,
                          'observed_points': [asdict(p) for p in observed],
                          'detector_details': details, 'timing_ms': timing}
                records.append(record)
                frame_index += 1
        finally:
            capture.release()
        warm = [r for r in records if not r['warmup']]
        active = [r for r in warm if r['attempted_points'] > 0]
        reports.append({'video_id': video['video_id'], 'sha256': _sha256(path), 'frames_decoded': len(records),
                        'continuous_decode_verified': len(records) == int(video['frame_count']),
                        'flow_reason_counts': dict(Counter(r['flow_reason'] for r in records)),
                        'output_status_counts': dict(Counter(r['output_status'] for r in records)),
                        'active_flow_frames': len(active),
                        'timing_ms': {k: _percentiles([r['timing_ms'][k] for r in warm]) for k in records[0]['timing_ms']},
                        'active_flow_ms': _percentiles([r['timing_ms']['lk_and_checks'] for r in active]),
                        'mean_points_when_attempted': float(np.mean([r['tracked_points'] for r in active])) if active else None})
        all_records.extend(records)
        print(json.dumps({'video': video['video_id'], 'frames': len(records), 'active_flow': len(active)}), flush=True)
    warm = [r for r in all_records if not r['warmup']]
    return {'schema': 'precision-round7-p3-real-video-v2', 'decision': 'DIAGNOSTIC_COMPLETE',
            'video_count': len(reports), 'videos': reports, 'frame_records': all_records,
            'manifest_sha256': _sha256(Path(manifest_path)),
            'source_sha256': {str(p.relative_to(Path(__file__).resolve().parents[1])): _sha256(p) for p in (
                Path(__file__), Path(__file__).with_name('evaluate_precision_video_round7.py'),
                Path(__file__).with_name('precision_video_cascade.py'),
                Path(__file__).resolve().parents[1] / 'core/perception/sparse_cube_tracker_round7.py')},
            'config': {'refresh_every_frames': refresh_every_frames, 'warmup_frames': warmup_frames,
                       'max_frames': max_frames, 'disable_lk': disable_lk, 'reseed_on_lost': reseed_on_lost,
                       'no_refresh_is_diagnostic_only': refresh_every_frames == 0,
                       'tracker': asdict(tracker.config)},
            'environment': {'python': sys.version, 'platform': platform.platform(), 'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads()},
            'detector': getattr(semantic_bootstrap, 'provenance', {'kind': 'texture_only' if semantic_bootstrap is None else 'legacy_yolo'}),
            'pooled_timing_ms': {k: _percentiles([r['timing_ms'][k] for r in warm]) for k in all_records[0]['timing_ms']},
            'quality': 'UNVERIFIED_NO_INDEPENDENT_GT',
            'evidence_scope': 'locator+ROI point observations and optional LK' if semantic_bootstrap else 'texture-only LK diagnostic',
            'excluded': ['mask inference', 'pose solving', 'physical identity association', 'facelet IoU', 'JSON serialization and disk output'],
            'latency_gate': 'NOT_EVALUATED_FOR_COMPLETE_NEW_PROCESSING',
            'warning': 'flow agreement is not keypoint accuracy; observation IDs are not physical identities'}


def main():
    from tools.evaluate_precision_video_round7 import assess, _sha256
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video-root', type=Path)
    parser.add_argument('--mode', choices=('readiness', 'execute'), default='readiness')
    parser.add_argument('--detector', choices=('cascade', 'texture'), default='cascade')
    parser.add_argument('--threads', type=int, choices=(1, 2, 4), default=4)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--warmup-frames', type=int, default=10)
    parser.add_argument('--refresh-every-frames', type=int, default=1)
    parser.add_argument('--video-id')
    parser.add_argument('--disable-lk', action='store_true')
    parser.add_argument('--flow-region', choices=('full', 'local'), default='full')
    parser.add_argument('--reseed-on-lost', action='store_true')
    args = parser.parse_args()
    frame_path = args.output.with_suffix('.frames.jsonl')
    protocol_path = args.output.with_suffix('.protocol.json')
    if args.output.exists() or frame_path.exists() or protocol_path.exists():
        raise SystemExit('refusing to overwrite diagnostic artifacts')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sources = ['tools/precision_video_replay_v2.py', 'tools/precision_video_cascade.py',
               'tools/evaluate_precision_video_round7.py', 'core/perception/sparse_cube_tracker_round7.py',
               'core/perception/yolo_detector_cpu.py', 'tools/evaluate_cube_cascade.py',
               'tools/evaluate_cube_points_openvino.py']
    protocol = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'source_sha256': {p: _sha256(root/p) for p in sources},
                'manifest_sha256': _sha256(args.video_manifest),
                'comparison': 'same sequential frame prefix; no independent GT; LK may not change detector observations',
                'timing': 'serial CPU execution; startup and warmup separate; all online work timed; disk diagnostics excluded'}
    protocol_path.write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    try:
        if args.mode == 'readiness':
            result = assess(args.video_manifest, args.video_root)
        else:
            startup = time.perf_counter_ns()
            detector = None
            if args.detector == 'cascade':
                from tools.precision_video_cascade import CascadePointsCPU
                detector = CascadePointsCPU(args.threads)
            startup_ms = (time.perf_counter_ns()-startup)/1e6
            result = run_lk_replay(args.video_manifest, args.video_root, args.max_frames,
                args.warmup_frames, args.reseed_on_lost, detector,
                refresh_every_frames=args.refresh_every_frames, only_video_id=args.video_id,
                disable_lk=args.disable_lk, flow_region=args.flow_region)
            result['startup_model_load_and_warmup_ms'] = startup_ms
            with frame_path.open('x', encoding='utf-8') as f:
                for row in result.pop('frame_records'):
                    f.write(json.dumps(row, allow_nan=False) + '\n')
            result['frame_log'] = {'path': str(frame_path.resolve()), 'sha256': _sha256(frame_path)}
    except OSError as error:
        result = {'decision': 'IO_OR_DECODE_FAILED', 'reason': str(error)}
    except (ValueError, RuntimeError) as error:
        result = {'decision': 'EXECUTION_CONTRACT_FAILED', 'reason': str(error)}
    result['protocol_sha256'] = _sha256(protocol_path)
    if any(_sha256(root/p) != sha for p, sha in protocol['source_sha256'].items()):
        result['decision'] = 'SOURCE_CHANGED_DURING_RUN'
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'decision': result['decision'], 'output': str(args.output)}), flush=True)
    return 0 if result['decision'] in ('DIAGNOSTIC_COMPLETE', 'READY_FOR_EXECUTION') else 3
