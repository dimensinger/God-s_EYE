"""Offline recoverability of archived roots; no network execution or training."""
from pathlib import Path
import hashlib
import json
import time
import cv2
import numpy as np
from tools.pose_speedup_v031.phase01_eval import predict_traced, judge
from tools.pose_speedup_v031.phase01 import write
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'artifacts/pose_speedup_v031/20260926_run001'
RUN = ROOT / 'artifacts/pose_speedup_v032/20260926_run001'
OUT = RUN / 'phase01/offline_oracle/unselected_refinement'

def records(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class SingleArchivedRoot:
    def __init__(self, root):
        self.root = root
    def propose(self, record, top=4):
        q = np.asarray(self.root['q'], float)
        return [dict(rank=1, candidate_id=hashlib.sha1(q.tobytes()).hexdigest()[:16],
                     rvec=q[:3].tolist(), tvec=q[3:6].tolist(), axis='z',
                     theta1_deg=float(np.degrees(q[6])), theta2_deg=float(np.degrees(q[7])),
                     source='OFFLINE_ARCHIVED_ROOT', source_key=f"C0_group{self.root['group']}")]

def main():
    cv2.setNumThreads(1)
    manifest = json.loads((RUN/'phase00/baseline_manifest.json').read_text(encoding='utf-8'))
    for rel, expected in manifest['source_versions'].items():
        if digest(ROOT/rel) != expected:
            raise RuntimeError('Parent source or data changed: ' + rel)
    protocol = RUN/'phase01/offline_oracle/unselected_refinement_protocol.json'
    cfg = json.loads(protocol.read_text(encoding='utf-8'))
    flow = records(RUN/'phase01/candidate_flow.jsonl')
    obs = records(OLD/'phase03/tune256/observations.jsonl')
    truths = {r['frame_key']: r for r in records(OLD/'phase03/tune256/hidden_gt.jsonl')}
    versions = {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), protocol,
        RUN/'phase01/candidate_flow.jsonl', OLD/'phase03/tune256/observations.jsonl',
        OLD/'phase03/tune256/hidden_gt.jsonl']}
    results = []
    for i in cfg['frame_indices']:
        frame = flow[i]
        assert frame['frame_index'] == i and frame['frame_key'] == obs[i]['frame_key']
        assert len(frame['root_checks']) <= cfg['max_roots_examined_per_frame']
        for root in frame['root_checks']:
            if root['selected']:
                continue
            path = OUT/f"{i:04d}_{root['group']}_{root['root']}.json"
            if path.is_file():
                row = json.loads(path.read_text(encoding='utf-8'))
                if row['versions'] != versions or row['root']['q'] != root['q']:
                    raise RuntimeError('Existing diagnostic version differs: ' + str(path))
                results.append(row)
                continue
            started = time.perf_counter()
            row = dict(frame_index=i, frame_key=obs[i]['frame_key'], variant='OFFLINE_ROOT',
                       offline_oracle=True, root=root, versions=versions, error=None)
            try:
                pred, trace, stages = predict_traced(obs[i], SingleArchivedRoot(root))
                row.update(prediction=pred, candidate_trace=trace, stage_ms=stages)
                assert pred.get('work_counts', {}).get('refined_starts', 0) <= 1
                row['judgment'] = judge((row, truths[row['frame_key']]))
            except Exception as exc:
                row.update(error=dict(type=type(exc).__name__, message=str(exc)))
            row['offline_elapsed_s'] = time.perf_counter() - started
            write(path, row)
            results.append(row)
            print('ROOT_DONE', i, root['group'], root['root'],
                  row.get('judgment', {}).get('top16'), row['error'], flush=True)
    recovered = sorted({r['frame_index'] for r in results if r.get('judgment', {}).get('top16')})
    summary = dict(frames=cfg['frame_indices'], extra_root_trials=len(results),
        recovered_frames=recovered,
        newly_recoverable_parent_failures=[i for i in recovered if not flow[i]['parent_judgment']['top16']],
        exceptions=[r for r in results if r['error']],
        extra_refinements=sum(r.get('prediction', {}).get('work_counts', {}).get('refined_starts', 0) for r in results),
        offline_oracle=True, online_improvement_claim=False, holdout192_read=False)
    write(OUT/'summary.json', summary)
    print('COMPLETE', json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
