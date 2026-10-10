"""Produce transparent summaries of saved v0.6.3 paired timings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8'))
    rows = data['rows']
    summary = dict(mode=data['mode'], records=len(rows), equal=sum(r['same'] for r in rows),
                   all_pairs_faster=all(r['new_ms'] < r['old_ms'] for r in rows),
                   rounds=[])
    for round_no in sorted(set(r['repeat'] for r in rows)):
        subset = [r for r in rows if r['repeat'] == round_no]
        old = np.asarray([r['old_ms'] for r in subset])
        new = np.asarray([r['new_ms'] for r in subset])
        summary['rounds'].append(dict(round=round_no,
                                      old_p50_ms=float(np.percentile(old, 50)),
                                      new_p50_ms=float(np.percentile(new, 50)),
                                      old_p95_ms=float(np.percentile(old, 95)),
                                      new_p95_ms=float(np.percentile(new, 95)),
                                      median_paired_ratio=float(np.median(new/old))))
    args.out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
