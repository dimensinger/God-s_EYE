"""Confirm that the fixed judge accepts exact synthetic GT on the sampled frames."""
import json
import argparse
from pathlib import Path
import numpy as np

from tools.pose_mixed_joint.judge_cache import MemoJudge

from .common import WORK


def main():
    results = WORK / "artifacts/pose_speedup_v041/20260927_size_matched_f2400_ab100"
    data = WORK / "inputs/size_matched500_d5_20_57mm_f2400"
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=data)
    parser.add_argument('--output', type=Path, default=results)
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    data, results = args.data, args.output
    results.mkdir(parents=True, exist_ok=True)
    indices = list(range(500)) if args.all else json.loads((results / "sample.json").read_text(encoding="utf-8"))["indices"]
    with (data / "hidden_gt.jsonl").open(encoding="utf-8") as handle:
        truths = [json.loads(line) for line in handle]
    keys = [r['frame_key'] for r in truths]
    assert len(keys) == len(set(keys)) == 500
    for name in ('observations.jsonl', 'error_lineage.jsonl'):
        records = [json.loads(x) for x in (data/name).read_text(encoding='utf-8').splitlines()]
        assert keys == [r['frame_key'] for r in records], name
    distances = [np.linalg.norm(t['scene']['tvec_gt'])/3 for t in truths]
    assert min(distances) >= 5 and max(distances) <= 20
    assert all(t['scene']['cube_side_mm'] == 57 for t in truths)
    failed = []
    for index in indices:
        truth = truths[index]
        scene = truth["scene"]
        candidate = {
            "candidate_id": "exact_gt", "rank": 1,
            "axis": scene["axis"],
            "rvec": scene["rvec_gt"], "tvec": scene["tvec_gt"],
            "theta1_deg": scene["theta1_deg"],
            "theta2_deg": scene["theta2_deg"],
        }
        if not MemoJudge(truth)({"candidates": [candidate]})["top16_hit"]:
            failed.append(index)
        if (index+1)%50 == 0: print('GT_CHECK',index+1, 'failures',len(failed),flush=True)
    report = {"sample_count": len(indices), "exact_gt_pass": len(indices) - len(failed),
              "failed_indices": failed, 'frame_keys_aligned': True,
              'dataset': str(data), 'distance_sides_minmax': [float(min(distances)),float(max(distances))]}
    (results / "gt_self_check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(report)
    assert not failed


if __name__ == "__main__":
    main()
