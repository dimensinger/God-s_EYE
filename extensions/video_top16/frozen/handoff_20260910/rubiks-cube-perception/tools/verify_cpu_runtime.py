"""Capture student outputs in a runtime for an explicit cross-environment diff."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, default=ROOT/'external/evaluation_dev/evaluation_manifest.jsonl')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("new output directory required")
    import cv2
    import numpy as np
    import scipy
    import psutil
    from core.perception.cpu_model import CubePerceptionCPU
    model = CubePerceptionCPU(args.manifest, backend="openvino", threads=2)
    cv2.setNumThreads(1)
    records = [json.loads(line) for line in args.evaluation_manifest.read_text(encoding='utf-8').splitlines()][:6]
    captured, masks = [], {}
    for index, record in enumerate(records):
        image = cv2.imread(record['image']['local_path'])
        result = model.infer(image, frame_id=index, timestamp_s=index/30)
        captured.append({'sample_id':record['sample_id'],'points':result['candidates'],'overflow':result['overflow']})
        masks[str(index)] = result['mask'].probability
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'masks.npz', **masks)
    (args.output/'points.json').write_text(json.dumps(captured,indent=2),encoding='utf-8')
    parity = None
    if args.reference:
        reference = json.loads((args.reference/'points.json').read_text(encoding='utf-8'))
        errors = []
        count_mismatch = 0
        for before, after in zip(reference, captured):
            a = {point['candidate_id']:point for point in before['points']}
            b = {point['candidate_id']:point for point in after['points']}
            if a.keys() != b.keys():
                count_mismatch += 1
            for key in a.keys() & b.keys():
                errors.append(float(np.linalg.norm(np.array(a[key]['xy_full'])-b[key]['xy_full'])))
        with np.load(args.reference/'masks.npz') as original:
            mask_error = max(float(np.max(np.abs(original[key]-masks[key]))) for key in masks)
        parity = {'matched_point_max_drift_px':max(errors,default=None),'candidate_set_mismatch_frames':count_mismatch,
                  'mask_probability_max_abs_error':mask_error,'compared_point_count':len(errors)}
        if count_mismatch or not errors or max(errors) > 1e-3 or mask_error > 1e-4:
            parity['passed'] = False
        else:
            parity['passed'] = True
    summary = {'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__,
               'torch_imported':'torch' in sys.modules,'ultralytics_imported':'ultralytics' in sys.modules,
               'device':'CPU','rss_observed_mb':psutil.Process().memory_info().rss/1024**2,
               'samples':len(records),'parity':parity,'quality':'CROSS_RUNTIME_PARITY_NOT_ACCURACY_ACCEPTANCE'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))
    if summary['torch_imported'] or summary['ultralytics_imported'] or (parity and not parity['passed']):
        raise SystemExit('runtime isolation/parity failed')


if __name__ == '__main__':
    main()
