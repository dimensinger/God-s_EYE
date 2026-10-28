#!/usr/bin/env python3
"""Run optional noise-tolerant search on original cached video observations.

Generate observations first with the existing run.py --skip-beam-search entry.
This script neither reads manual reconstructions nor evaluates a solved endpoint.
It saves the score-ranked beam unchanged and exports only its rank-zero path.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser():
    result = argparse.ArgumentParser(
        description='Search original cached video observations with a bounded, noise-tolerant beam.',
        epilog=('Generate the cache first with run.py --skip-beam-search. No endpoint is scored, '
                'no solved candidate is selected, and no completion moves are appended. '
                'Outputs: result.json, rank0_moves.txt, frames.jsonl, summary.log, '
                'run_metadata.json; errors after output creation also produce failure.txt.'),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    result.add_argument('--pkl-dir', type=Path, required=True,
                        help='Original observation cache containing frame_index.txt and fN_data.pkl')
    result.add_argument('--table-dir', type=Path, required=True,
                        help='Existing C3/C6 .npy table directory; no index pickle is loaded')
    result.add_argument('--scramble', required=True, help='Initial-state scramble, quoted as one argument')
    result.add_argument('--s0-frame', type=int, required=True, help='Initial-state frame; include indexed frames >= this')
    result.add_argument('--output', type=Path, required=True, help='New output directory; existing paths are rejected')
    result.add_argument('--beam-width', type=int, default=64, help='Maximum retained distinct states')
    result.add_argument('--max-depth', type=int, default=3, help='Maximum table edges per observation gap, 0..6')
    result.add_argument('--steps-per-move', type=float, default=5.0, help='Frame spacing used in floor(gap / spacing) + 1')
    result.add_argument('--action-cost', type=float, default=0.15, help='Cost per basic outer-face quarter turn')
    result.add_argument('--outlier-budget', type=int, default=2,
                        help='Mismatches charged at reduced cost, not discarded or made free')
    result.add_argument('--fps', type=float, default=None, help='Actual video frame rate for timestamp diagnostics')
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    # Lazy use keeps --help functional even before optional perception imports.
    if hasattr(value, 'tolist'):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2,
                  default=json_default, allow_nan=False)
        handle.write('\n')
    temporary.replace(path)


def read_frames(path, s0_frame):
    tokens = [token for token in re.split(r'[,\s]+', path.read_text(encoding='utf-8').strip()) if token]
    if not tokens or any(re.fullmatch(r'\d+', token) is None for token in tokens):
        raise ValueError('frame_index.txt must contain comma/whitespace-separated nonnegative integers')
    frames = [int(token) for token in tokens]
    if any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError('frame_index.txt must be strictly increasing without duplicate frame IDs')
    selected = [frame for frame in frames if frame >= s0_frame]
    if not selected:
        raise ValueError('frame_index.txt contains no frames at or after s0')
    return selected


def source_hashes():
    paths = ['scripts/search_video_observations.py',
             'core/temporal/beam_core/noise_tolerant_search.py',
             'core/temporal/beam_core/solver.py',
             'core/temporal/beam_core/observation_alignment.py',
             'core/temporal/beam_core/table_store.py',
             'core/temporal/beam_core/beam_search.py',
             'core/temporal/engine/move_tables.py',
             'core/temporal/engine/cube_state.py',
             'core/shared/cube_model.py']
    return {name: sha256(ROOT / name) for name in paths}


def main(argv=None):
    args = parser().parse_args(argv)
    output = args.output.expanduser().absolute()
    # Do not write even a failure log into an existing directory or symlink.
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f'Refusing output path {output}: {error}', file=sys.stderr)
        return 2
    started = time.perf_counter()
    metadata = dict(
        schema_version=1, started_utc=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, str(Path(__file__).resolve())] +
                (list(argv) if argv is not None else sys.argv[1:]),
        arguments=vars(args).copy(), selection='score_rank_0',
        endpoint_evaluated=False, status='starting')
    try:
        if args.s0_frame < 0:
            raise ValueError('--s0-frame must be nonnegative')
        from dataclasses import asdict
        from core.temporal.beam_core.noise_tolerant_search import (
            NoiseSearchConfig, run_noise_tolerant_search)

        config = NoiseSearchConfig(
            beam_width=args.beam_width, max_depth=args.max_depth,
            steps_per_move=args.steps_per_move, action_cost=args.action_cost,
            outlier_budget=args.outlier_budget, fps=args.fps)
        pkl_dir = args.pkl_dir.expanduser().resolve()
        table_dir = args.table_dir.expanduser().resolve()
        index = pkl_dir / 'frame_index.txt'
        frames = read_frames(index, args.s0_frame)
        metadata.update(
            config=asdict(config), source_sha256=source_hashes(),
            frame_index=dict(path=str(index), sha256=sha256(index)),
            frames=frames, input_observations={}, table_arrays={})
        for frame in frames:
            path = pkl_dir / f'f{frame}_data.pkl'
            metadata['input_observations'][str(frame)] = dict(path=str(path), sha256=sha256(path))
        # Hash only the existing six arrays actually used by this search. The
        # large pickle index is neither loaded nor read for metadata purposes.
        for prefix in ('bfs_c3', 'bfs'):
            for suffix in ('states', 'parents', 'depth'):
                path = table_dir / f'{prefix}_{suffix}.npy'
                metadata['table_arrays'][path.name] = dict(
                    path=str(path), bytes=path.stat().st_size, sha256=sha256(path))
        metadata['status'] = 'running'
        write_json(output / 'run_metadata.json', metadata)
        with (output / 'summary.log').open('x', encoding='utf-8', buffering=1) as log, \
                (output / 'frames.jsonl').open('x', encoding='utf-8', buffering=1) as jsonl:
            def report(message):
                print(message, flush=True)
                print(message, file=log, flush=True)

            def progress(stat):
                print(json.dumps(stat, ensure_ascii=False, default=json_default, allow_nan=False),
                      file=jsonl, flush=True)
                score = stat.get('best_score')
                report('frame={frame} known={known}/54 gap={gap} depth={depth_limit}/{raw_depth_limit} '
                       'capped={depth_capped} candidates={candidates} status={status} '
                       'tracking={tracking_status} residual={residual} score={score} seconds={time:.4f}'.format(
                           **stat, residual=stat.get('best_mismatches', 'n/a'),
                           score='n/a' if score is None else f'{score:.6f}'))

            report(f'Cached observations: {len(frames)} frames [{frames[0]}, {frames[-1]}]; '
                   f'beam={config.beam_width}, max_depth={config.max_depth}, '
                   f'action_cost={config.action_cost}, output={output}')
            result = run_noise_tolerant_search(
                pkl_dir, table_dir, args.scramble, args.s0_frame, frames,
                config=config, progress_callback=progress)
            metadata.update(status='completed', completed_utc=datetime.now(timezone.utc).isoformat(),
                            elapsed_seconds=time.perf_counter() - started)
            result['run_metadata'] = metadata
            write_json(output / 'result.json', result)
            # Never scan for a solved candidate or change the cost-ranked order.
            best = result['candidates'][0]
            with (output / 'rank0_moves.txt').open('x', encoding='utf-8') as handle:
                handle.write(' '.join(best['path']) + '\n')
            write_json(output / 'run_metadata.json', metadata)
            report(f'Completed: rank0 score={best["score"]:.6f}, '
                   f'quarter_turns={best["quarter_turns"]}, '
                   f'scored_frames={result["n_scored"]}, skipped_frames={result["n_skip"]}, '
                   f'last_frame={result["last_frame_id"]}, endpoint_evaluated=False')
            report(f'Results: {output / "result.json"}; moves: {output / "rank0_moves.txt"}')
        return 0
    except (Exception, KeyboardInterrupt):
        failure = traceback.format_exc()
        (output / 'failure.txt').write_text(failure, encoding='utf-8')
        metadata.update(status='failed', elapsed_seconds=time.perf_counter() - started,
                        failed_utc=datetime.now(timezone.utc).isoformat())
        try:
            # Preserve an interrupted .tmp file, and use a different temporary
            # name for the final failure metadata if atomic output was interrupted.
            failure_meta = output / 'failure_metadata.json'
            write_json(failure_meta, metadata)
        except Exception:
            pass
        print(f'Search failed; details saved to {output / "failure.txt"}\n{failure}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
