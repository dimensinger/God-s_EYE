"""完整重跑 yyf；参考序列只用于进程结束后的回归验收。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_latest_macos import verify
from scripts.yyf_acceptance import check_seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--default-colors', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = ROOT / 'test/latest_integration/yyf_frozen'
    check_seal(frozen)
    source = json.loads((frozen / 'input.json').read_text())
    video = ROOT / source['video']
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    assert digest == source['video_sha256']
    command = [sys.executable, str(ROOT / 'run.py'), str(video),
               '--assets', str(ROOT / 'output/latest_original_assets_20261021'),
               '--pose-python', str(ROOT / '.venv-latest-mac-pose/bin/python'),
               '--output', str(out / 'run'), '--scramble', source['scramble'],
               '--s0-frame', '0', '--focal-mm', '14', '--sensor-h-mm', '24',
               '--execution', 'pipeline', '--queue-capacity', '4',
               '--threads', '4', '--color-conversion', 'lut']
    if not args.default_colors:
        command += ['--experimental-color', 'blue-guard-ro', '--experimental-action-cost', '2']
    report = dict(command=command, video_sha256=digest,
                  git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    start = time.perf_counter()
    with (out / 'run.log').open('w') as log:
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    report.update(exit_code=proc.returncode, wall_seconds=time.perf_counter() - start)
    if proc.returncode == 0:
        result = json.loads((out / 'run/search_result.json').read_text())
        rows = [json.loads(line) for line in (out / 'run/frame_timings.jsonl').read_text().splitlines()]
        expected = json.loads((frozen / 'expected.json').read_text())
        bgr = json.loads((frozen / 'bgr.json').read_text())
        report.update(verification=verify(source, result), decoded_frames=len(rows),
                      accepted_frames=sum(r['accepted'] for r in rows),
                      frame_identity_matches=[(r['frame_id'], r['pts']) for r in rows] ==
                          [(r['frame_id'], r['pts']) for r in expected['frames']],
                      bgr_hashes_match=[r['bgr_sha256'] for r in rows] == bgr,
                      raw_path_matches_frozen=result['candidates'][0]['path'] == expected['path'],
                      timing=json.loads((out / 'run/timing_summary.json').read_text()))
        (out / 'solution.txt').write_text(' '.join(result['candidates'][0]['path']) + '\n')
    check_seal(frozen)
    (out / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'timing'}, ensure_ascii=False), flush=True)
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())
