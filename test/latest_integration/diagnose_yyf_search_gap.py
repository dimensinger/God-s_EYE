"""用原始缓存检查 yyf 搜索断点；参考仅用于事后距离验证。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.temporal.beam_core.noise_tolerant_search import (
    NoiseSearchConfig, Observation, load_transition_tables, replay_moves,
    search_observations,
)
from core.temporal.beam_core.solver import load_observation, scramble_to_s0
from scripts.benchmark_latest_macos import verify


def plain(value):
    return json.loads(json.dumps(value, default=lambda x: x.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads((ROOT/'test/latest_integration/yyf7_5_input.json').read_text())
    base = json.loads((args.run/'search_result.json').read_text())
    runtime = json.loads((args.run/'private_runtime_paths.json').read_text())
    frame_ids = [int(x) for x in (args.run/'frame_index.txt').read_text().split(',')]
    if list(args.run.glob('*_data_user.pkl')):
        raise ValueError('禁止使用手工修正缓存')
    observations = [Observation(i, load_observation(args.run, i)[0]) for i in frame_ids]
    tables = load_transition_tables(Path(runtime['table_dir']))
    initial = scramble_to_s0(fixture['scramble'])
    # 只用截至430帧的自动观测计算前缀；不使用最终轨迹或参考初始化。
    prefix = search_observations(initial, 0, [o for o in observations if o.frame_id <= 430],
                                 tables=tables, config=NoiseSearchConfig(**base['config']))
    top = prefix['candidates'][0]
    tail = [o for o in observations if o.frame_id > 430]
    experiments = []
    for name, changes in [('original', {}), ('recovery', {'max_depth': 6, 'steps_per_move': 3})]:
        result = search_observations(top['colors'], 430, tail, tables=tables,
                                     config=NoiseSearchConfig(**(base['config'] | changes)))
        candidate = plain(result['candidates'][0])
        full = dict(candidate, path=list(top['path']) + candidate['path'])
        exceptions = []
        for trace in candidate['trace']:
            old = min(int(trace['gap']//base['config']['steps_per_move'])+1, base['config']['max_depth'])
            if trace['table_depth'] > old:
                exceptions.append(dict(frame=trace['frame'], from_frame=trace['from_frame'],
                    original_depth=old, used_depth=trace['table_depth'], moves=trace['moves']))
        experiments.append(dict(name=name, config=plain(result['config']),
            verification=plain(verify(fixture, {'candidates': [full]})),
            prefix_score=float(top['score']), tail_score=candidate['score'],
            full_path=full['path'], required_extra_depth=exceptions))
    # 参考在搜索完成后才重放；检查67->73四分之一转状态间真实表距离。
    reference = []
    for move in ' '.join(fixture['reference_lines']).split():
        reference.extend([move[0]]*2 if move.endswith('2') else [move])
    states = [initial]
    for move in reference:
        states.append(replay_moves(states[-1], [move]))
    matches = []
    for offset in range(0, len(tables.c6.states), 8192):
        block = tables.c6.states[offset:offset+8192]
        hits = np.flatnonzero(np.all(states[67][block] == states[73], axis=1))
        matches.extend((offset + hits).tolist())
    distances = [dict(depth=int(tables.c6.depths[i]), moves=list(tables.c6.path(i))) for i in matches]
    timings = [json.loads(x) for x in (args.run/'frame_timings.jsonl').read_text().splitlines()]
    report = dict(source_run=str(args.run.resolve()),
        note='诊断性前缀top1续跑；不是修改配置后的完整512候选端到端复测；参考不输入搜索',
        prefix430_top1_matches_reference67=bool(np.array_equal(top['colors'], states[67])),
        rejected_431_445=dict(Counter(x['failure_reason'] for x in timings if 431 <= x['frame_id'] <= 445)),
        exact_reference_bridge=distances, experiments=experiments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
