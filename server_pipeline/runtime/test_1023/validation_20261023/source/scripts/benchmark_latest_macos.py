"""串行运行完整新版视频；事后重放验证，并记录失败与真实墙钟时间。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def normalized(moves):
    result = []
    for move in moves:
        face = move[0]
        turns = 2 if move.endswith('2') else 3 if move.endswith("'") else 1
        if result and result[-1][0] == face:
            turns = (result.pop()[1] + turns) % 4
        if turns:
            result.append((face, turns))
    return result


def verify(input_data, result):
    from core.temporal.engine.cube_state import CubeStateEngine
    engine = CubeStateEngine.solved()
    for move in input_data['scramble'].split():
        engine.apply_move(move)
    candidate = result['candidates'][0]
    for move in candidate['path']:
        engine.apply_move(move)
    colors = list(engine.get_all_facelets())
    solved = list(CubeStateEngine.solved().get_all_facelets())
    return dict(solved_facelets=sum(a == b for a, b in zip(colors, solved)),
        replay_matches_returned_colors=colors == candidate['colors'],
        normalized_reference_equal=normalized(candidate['path']) == normalized(' '.join(input_data['reference_lines']).split()),
        raw_moves=len(candidate['path']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--pose-python', type=Path, default=Path(sys.executable),
                   help='独立姿态环境解释器；默认与主进程相同')
    p.add_argument('--input', type=Path, default=ROOT/'test/latest_integration/yyf7_5_input.json')
    args = p.parse_args()
    if args.runs < 1:
        p.error('--runs must be positive')
    source = json.loads(args.input.read_text())
    video = ROOT/source['video']
    if hashlib.sha256(video.read_bytes()).hexdigest() != source['video_sha256']:
        raise ValueError('Video identity changed')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(platform=platform.platform(), machine=platform.machine(),
        python=sys.version, pose_python=str(args.pose_python.absolute()), video_sha256=source['video_sha256'],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        timing_scope='fresh process, fresh copied source and JIT cache, includes validation/build; OS file cache uncontrolled',
        runs=[])
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=(args.output/'environment.txt').open('w'), check=True)
    for i in range(args.runs):
        dest = args.output/f'run_{i+1}'
        command = [sys.executable, str(ROOT/'run.py'), str(video), '--assets', str(args.assets.resolve()),
            '--pose-python', str(args.pose_python.absolute()), '--scramble', source['scramble'], '--s0-frame', '0',
            '--focal-mm', '14', '--sensor-h-mm', '24', '--output', str(dest.resolve())]
        start = time.perf_counter()
        with (args.output/f'run_{i+1}.log').open('w') as log:
            proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        row = dict(exit_code=proc.returncode, wall_seconds=time.perf_counter()-start, output=str(dest), fps=None)
        if proc.returncode == 0:
            timing = json.loads((dest/'timing_summary.json').read_text())
            result = json.loads((dest/'search_result.json').read_text())
            row.update(verification=verify(source, result), frames=timing['source_frames'],
                accepted_frames=timing['accepted_frames'], stages=timing['stages'],
                loading_seconds=timing['loading_seconds'], inference_seconds=timing['video_inference_wall_seconds'],
                search_seconds=timing['search_seconds'])
            row['correct'] = row['frames'] == source['decoded_video']['frames'] and row['verification']['solved_facelets'] == 54 and row['verification']['replay_matches_returned_colors']
            row['fps'] = row['frames']/row['wall_seconds']
        report['runs'].append(row)
        report['status'] = 'PASS' if all(r.get('correct', False) for r in report['runs']) else 'FAIL'
        completed = [r['wall_seconds'] for r in report['runs'] if r['exit_code'] == 0]
        report['median_wall_seconds'] = statistics.median(completed) if completed else None
        (args.output/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k != 'stages'}), flush=True)
        if proc.returncode != 0:
            return 1
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
