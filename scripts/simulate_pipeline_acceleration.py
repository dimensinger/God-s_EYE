"""按成功运行的逐帧服务时间模拟 FIFO 流水线；不执行或修改识别算法。"""
import argparse
import hashlib
import json
from pathlib import Path


def pipeline(rows, capacity=4):
    """单工位、阻塞后服务模型，capacity 是每条边的等待槽位数（不含执行中）。"""
    if capacity < 1:
        raise ValueError('capacity must be >= 1')
    if not rows:
        return 0.0
    width = len(rows[0])
    starts, departures = [], []
    for i, services in enumerate(rows):
        if len(services) != width or any(t < 0 for t in services):
            raise ValueError('invalid services')
        start, leave = [], []
        for j, duration in enumerate(services):
            s = max(departures[i-1][j] if i else 0, leave[j-1] if j else 0)
            d = s + duration
            if j < width-1 and i >= capacity:
                d = max(d, starts[i-capacity][j+1])
            start.append(s)
            leave.append(d)
        starts.append(start)
        departures.append(leave)
    return departures[-1][-1]


def evaluate(trace):
    rows = trace['frames']
    serial = sum(sum(r['services']) for r in rows)
    fixed = trace['wall_seconds'] - serial
    results = []
    def scenario(name, factors=(1, 1, 1), capacity=4, split=False):
        services = []
        for r in rows:
            d, p, c = r['services']
            if split:
                services.append([d*factors[0], r['detector'], (p-r['detector'])*factors[1], c*factors[2]])
            else:
                services.append([d*factors[0], p*factors[1], c*factors[2]])
        work = pipeline(services, capacity)
        wall = fixed + work
        results.append(dict(name=name, capacity=capacity, service_factors=factors,
                            pipeline_seconds=work, estimated_wall_seconds=wall,
                            speedup=trace['wall_seconds']/wall, input_fps=len(rows)/work))
    for b in [1, 2, 4, 8, 527]:
        scenario(f'three_heads_buffer_{b}', capacity=b)
    for f in [1.1, 1.25, 1.5, 2.0]:
        scenario(f'contention_{f}', (f, f, f))
    scenario('decode_2x', (.5, 1, 1))
    scenario('decode_4x', (.25, 1, 1))
    scenario('pose_head_2x_only', (1, .5, 1))
    scenario('color_head_2x_only', (1, 1, .5))
    scenario('split_detection_pose', split=True)
    scenario('decode_4x_split_detection_pose', (.25, 1, 1), split=True)
    scenario('decode_4x_split_detection_pose_color_2x', (.25, 1, .5), split=True)
    return dict(model='FIFO single worker per head; blocking after service; no frame dropping',
                timing_scope='Trace simulation, not measured concurrent execution',
                frames=len(rows), baseline_wall_seconds=trace['wall_seconds'],
                serial_service_seconds=serial, fixed_residual_seconds=fixed,
                head_work_seconds=[sum(r['services'][i] for r in rows) for i in range(3)],
                scenarios=results)


def extract(run):
    raw = run/'frame_timings.jsonl'
    original = [json.loads(line) for line in raw.read_text().splitlines()]
    summary = json.loads((run/'timing_summary.json').read_text())
    benchmark = json.loads((run.parent/'benchmark.json').read_text())
    frames = []
    for r in original:
        d = r['decode']
        p = r.get('detector', 0) + r.get('pose', 0)
        c = sum(r.get(k, 0) for k in ['segmenter', 'bitboard', 'quality', 'pkl_write'])
        residual = r['frame_total']-d-p-c
        if residual < -1e-6:
            raise ValueError('Overlapping timers: revise stage attribution')
        # 小量逐帧管理开销归入末端；帧外日志、启动、搜索保持固定项。
        frames.append(dict(frame_id=r['frame_id'], accepted=r['accepted'],
                           services=[d, p, c+max(0, residual)], detector=r.get('detector', 0)))
    return dict(source=str(run), trace_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                video_sha256=benchmark['video_sha256'], source_git_commit=benchmark['git_commit'],
                source_note='Source benchmark records pre-commit HEAD; working tree was subsequently committed to c6ba72b and merged as 1f22544.',
                verification=benchmark['runs'][0]['verification'],
                wall_seconds=benchmark['runs'][0]['wall_seconds'],
                inference_wall_seconds=summary['video_inference_wall_seconds'],
                search_seconds=summary['search_seconds'], frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.run:
        trace = extract(args.run)
        args.trace.write_text(json.dumps(trace, ensure_ascii=False, indent=2)+'\n')
    else:
        trace = json.loads(args.trace.read_text())
    result = evaluate(trace)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
