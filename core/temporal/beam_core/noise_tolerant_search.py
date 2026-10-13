"""Optional, observation-only temporal beam search with explicit color noise.

This module does not change the strict solver. It never evaluates a solved
endpoint, constructs an endpoint prior, or supplies moves after the last observed
frame. Every proposed transition comes from an existing C3/C6 row. Table macros
are expanded to replayable outer-face quarter turns and checked against that row.

Typical use (use an original, automatically produced PKL directory)::

    result = run_noise_tolerant_search(
        pkl_dir, table_dir, scramble_str, s0_frame_id, frame_list,
        config=NoiseSearchConfig(beam_width=64, max_depth=3))
    moves = result['candidates'][0]['path']

``search_observations`` also accepts already aligned ``Observation`` objects.
The caller supplies the initial state; there is no initial-state solution search.
Scores are *costs*, not probabilities. All known facelets contribute: the first
``outlier_budget`` mismatches in a frame cost ``outlier_cost`` each and additional
mismatches cost ``mismatch_cost`` each. Unknown facelets cost zero. The action prior
costs ``action_cost`` per replayed quarter turn (two for a table macro). The time
limit is in *table edges*, which can each represent one or two quarter turns.

A bounded beam can lose the correct trajectory. ``solved`` is deliberately None;
score margins, residuals, truncation, unobserved tails and capped time gaps are
reported, rather than turned into claims of recovery or calibrated confidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
import pickle
import time
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .solver import _build_single_perm, load_observation, scramble_to_s0
from .table_store import TABLE_ACTIONS, reconstruct_path

UNKNOWN = 7
# These are the persisted tables' verified permutation semantics, NOT textbook
# slice moves. M' (code 13) is absent and must never be guessed to be M's inverse.
TABLE_MACROS = {
    'M': ('R', "L'"), 'E': ('U', "D'"), "E'": ("U'", 'D'),
    'S': ("F'", 'B'), "S'": ('F', "B'"),
}
BASIC_MOVES = tuple(TABLE_ACTIONS[:12])
_BASIC_PERMS = {move: np.asarray(_build_single_perm(move), dtype=np.uint8)
                for move in BASIC_MOVES}


@dataclass(frozen=True)
class NoiseSearchConfig:
    beam_width: int = 64
    max_depth: int = 3
    steps_per_move: float = 5.0
    outlier_budget: int = 2
    outlier_cost: float = 0.25
    mismatch_cost: float = 1.0
    action_cost: float = 0.15
    chunk_rows: int = 8192
    ambiguity_margin: float = 0.25
    min_known_for_tracking: int = 8
    fps: Optional[float] = None

    def __post_init__(self):
        for name in ('beam_width', 'max_depth', 'outlier_budget', 'chunk_rows', 'min_known_for_tracking'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f'{name} must be an integer')
        if self.beam_width < 1 or self.chunk_rows < 1:
            raise ValueError('beam_width and chunk_rows must be positive')
        if not 0 <= self.max_depth <= 6 or not 0 <= self.outlier_budget <= 54:
            raise ValueError('max_depth must be 0..6; outlier_budget must be 0..54')
        for name in ('steps_per_move', 'outlier_cost', 'mismatch_cost',
                     'action_cost', 'ambiguity_margin'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.steps_per_move <= 0 or self.mismatch_cost <= 0:
            raise ValueError('steps_per_move and mismatch_cost must be positive')
        if not 1 <= self.min_known_for_tracking <= 54:
            raise ValueError('min_known_for_tracking must be 1..54')
        if self.outlier_cost > self.mismatch_cost:
            raise ValueError('outlier_cost must not exceed mismatch_cost')
        if self.fps is not None and (not np.isfinite(self.fps) or self.fps <= 0):
            raise ValueError('fps must be finite and positive')


@dataclass(frozen=True)
class Observation:
    frame_id: int
    target: np.ndarray
    source: Optional[str] = None


def _colors(value, *, observation=False):
    array = np.asarray(value)
    if array.shape == (54,) and array.dtype == np.uint8 and not observation:
        # uint8 has no negative or fractional values; the maximum proves that
        # every color is in 0..5 without constructing a membership mask.
        valid = array.max() <= 5
    else:
        allowed = (0, 1, 2, 3, 4, 5, UNKNOWN) if observation else (0, 1, 2, 3, 4, 5)
        valid = array.shape == (54,) and np.all(np.isin(array, allowed))
    if not valid:
        raise ValueError('expected 54 colors in 0..5' + (' or UNKNOWN=7' if observation else ''))
    return array.astype(np.uint8, copy=True)


def expand_table_path(path: Sequence[str]) -> tuple[str, ...]:
    """Expand verified table labels; refuse the undefined persisted code 13."""
    moves = []
    for action in path:
        if action in BASIC_MOVES:
            moves.append(action)
        elif action in TABLE_MACROS:
            moves.extend(TABLE_MACROS[action])
        elif action in ('None', None):
            continue
        else:
            raise ValueError(f'unsupported/unverified table action: {action!r}')
    return tuple(moves)


def replay_moves(initial_colors, moves: Sequence[str]) -> np.ndarray:
    """Replay only concrete U/D/L/R/F/B quarter turns; no slice interpretation."""
    state = _colors(initial_colors)
    for move in moves:
        if move not in _BASIC_PERMS:
            raise ValueError(f'expected a basic quarter turn, got {move!r}')
        state = state[_BASIC_PERMS[move]]
    return state


@dataclass
class TransitionTable:
    """Read-only existing table plus small, reusable derived metadata.

    ``states`` rows are destination-to-source permutations, rooted at row zero.
    No pickle index or newly constructed BFS is needed. Test fixtures may supply
    arrays directly. Breadth-first parent/depth structure is validated once.
    """
    states: np.ndarray
    parents: np.ndarray
    depths: np.ndarray
    name: str = 'table'
    quarter_turns: np.ndarray = field(init=False, repr=False)
    _depth_rows: dict = field(default_factory=dict, init=False, repr=False)
    _paths: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        n = len(self.states)
        if (n < 1 or self.states.shape != (n, 54)
                or self.parents.shape != (n, 2) or self.depths.shape != (n,)):
            raise ValueError('invalid states/parents/depths shapes')
        if any(not np.issubdtype(a.dtype, np.integer)
               for a in (self.states, self.parents, self.depths)):
            raise ValueError('table arrays must contain integers')
        if (not np.array_equal(self.states[0], np.arange(54))
                or self.depths[0] != 0 or self.parents[0, 0] != -1):
            raise ValueError('row zero must be the identity/root')
        if np.any(self.states < 0) or np.any(self.states >= 54):
            raise ValueError('table permutation indices must be 0..53')
        if np.any(self.depths[1:] < 1) or np.any(self.depths[1:] > 6):
            raise ValueError('table depths must be 1..6 after the root')
        p = self.parents[1:, 0]
        if np.any(p < 0) or np.any(p >= np.arange(1, n)):
            raise ValueError('each table parent must precede its child')
        if np.any(self.depths[1:] != self.depths[p] + 1):
            raise ValueError('table depths do not agree with parents')
        actions = self.parents[1:, 1]
        if np.any(~np.isin(actions, tuple(range(13)) + tuple(range(14, 19)))):
            raise ValueError("table contains an unsupported action (including undefined M')")
        costs = np.array([len(expand_table_path([action])) if i != 13 else 0
                          for i, action in enumerate(TABLE_ACTIONS)], dtype=np.uint16)
        self.quarter_turns = np.zeros(n, dtype=np.uint16)
        for depth in range(1, int(self.depths.max()) + 1):
            rows = np.flatnonzero(self.depths == depth)
            self.quarter_turns[rows] = (self.quarter_turns[self.parents[rows, 0]]
                                       + costs[self.parents[rows, 1]])
        self._paths[0] = ()

    def rows(self, depth: int) -> np.ndarray:
        if depth not in self._depth_rows:
            self._depth_rows[depth] = np.flatnonzero(self.depths <= depth)
        return self._depth_rows[depth]

    def path(self, row: int) -> tuple[str, ...]:
        if row not in self._paths:
            moves = expand_table_path(reconstruct_path(row, self.parents))
            permutation = np.arange(54, dtype=np.uint8)
            for move in moves:
                permutation = permutation[_BASIC_PERMS[move]]
            if not np.array_equal(permutation, self.states[row]):
                raise ValueError(f'{self.name} row {row}: basic path/table permutation mismatch')
            if len(moves) != int(self.quarter_turns[row]):
                raise ValueError(f'{self.name} row {row}: inconsistent action cost')
            self._paths[row] = moves
        return self._paths[row]


@dataclass
class TransitionTables:
    c3: TransitionTable
    c6: Optional[TransitionTable] = None

    def choose(self, depth: int) -> TransitionTable:
        table = self.c3 if depth <= 3 else self.c6
        if table is None or (depth > int(table.depths.max()) and depth != 0):
            raise ValueError(f'loaded tables do not support requested depth {depth}')
        return table


@lru_cache(maxsize=2)
def _load_cached_tables(directory: str, fingerprints: tuple) -> TransitionTables:
    # fingerprints invalidate the cache if an array file was replaced in place.
    def load(prefix, name):
        arrays = [np.load(Path(directory) / f'{prefix}_{suffix}.npy', mmap_mode='r')
                  for suffix in ('states', 'parents', 'depth')]
        return TransitionTable(*arrays, name=name)
    return TransitionTables(load('bfs_c3', 'C3'), load('bfs', 'C6'))


def load_transition_tables(table_dir: Path) -> TransitionTables:
    """Reuse mmap C3/C6 arrays across runs; never deserialize bfs_index.pkl."""
    directory = Path(table_dir).resolve()
    paths = [directory / f'{prefix}_{suffix}.npy'
             for prefix in ('bfs_c3', 'bfs') for suffix in ('states', 'parents', 'depth')]
    fingerprints = tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    return _load_cached_tables(str(directory), fingerprints)


def observation_loss(mismatches, config: NoiseSearchConfig):
    """Nonnegative, monotone, explicit count loss; no zero-cost error trimming."""
    mismatches = np.asarray(mismatches)
    return (np.minimum(mismatches, config.outlier_budget) * config.outlier_cost
            + np.maximum(mismatches - config.outlier_budget, 0) * config.mismatch_cost)


@dataclass
class _Candidate:
    colors: np.ndarray
    path: tuple = ()
    score: float = 0.0
    observation_cost: float = 0.0
    action_cost: float = 0.0
    raw_mismatches: int = 0
    trace: tuple = ()


def _expand(beam, table, rows, target, config):
    """Streaming exact top-B *distinct states* among this frame's expansions.

    Memory is bounded by chunk_rows x known-facelets plus B full states. Sorting
    a chunk and stopping at the current global worst rank does not discard a
    state that could enter the beam. Equal states retain their lowest-cost path.
    A reverse-rank heap tracks the worst retained state without rescanning B
    proposals on each insertion. Stale entries contain no full state and are
    periodically compacted to keep heap metadata bounded by O(B).
    Paths/long traces are materialized only for final retained proposals.
    """
    from heapq import heapify, heappop, heappush, heapreplace

    visible = np.flatnonzero(target != UNKNOWN)
    pool = {}
    heap = []
    worst_rank = None
    evaluated = 0
    for predecessor, candidate in enumerate(beam):
        for start in range(0, len(rows), config.chunk_rows):
            chunk = rows[start:start + config.chunk_rows]
            # Avoid allocating a chunk_rows x 54 color projection unnecessarily.
            projection = candidate.colors[table.states[chunk[:, None], visible]]
            mismatches = np.count_nonzero(projection != target[visible], axis=1)
            losses = observation_loss(mismatches, config)
            turns = len(candidate.path) + table.quarter_turns[chunk].astype(np.int64)
            scores = (candidate.score + losses
                      + config.action_cost * table.quarter_turns[chunk])
            order = np.lexsort((chunk, turns, scores))
            evaluated += len(chunk)
            for local in order:
                row = int(chunk[local])
                rank = (float(scores[local]), int(turns[local]), predecessor, row)
                if worst_rank is not None and rank >= worst_rank:
                    break
                colors = candidate.colors[table.states[row]]
                key = colors.tobytes()
                previous = pool.get(key)
                if previous is not None and previous[0] <= rank:
                    continue
                pool[key] = (rank, colors.copy(), predecessor, row,
                             int(mismatches[local]), float(losses[local]))
                entry = ((-rank[0], -rank[1], -rank[2], -rank[3]), key, rank)
                if len(pool) > config.beam_width:
                    # The root is always live here, and rank < worst_rank.
                    # This new distinct state therefore replaces that root.
                    removed = heapreplace(heap, entry)
                    del pool[removed[1]]
                else:
                    # A better path to an existing state invalidates its old
                    # rank. Keep only the current proposal in the state pool.
                    heappush(heap, entry)
                while heap:
                    current = pool.get(heap[0][1])
                    if current is not None and current[0] == heap[0][2]:
                        break
                    heappop(heap)
                if len(heap) > 2 * config.beam_width:
                    # Duplicate improvements can bury stale ranks below a
                    # live worst state. Rebuild only after O(B) such updates.
                    heap = [((-p[0][0], -p[0][1], -p[0][2], -p[0][3]), k, p[0])
                            for k, p in pool.items()]
                    heapify(heap)
                if len(pool) == config.beam_width:
                    worst_rank = heap[0][2]
    return sorted(pool.values(), key=lambda p: p[0]), evaluated


def search_observations(
    initial_colors, s0_frame_id: int, observations: Iterable[Observation], *,
    tables: TransitionTables, config: Optional[NoiseSearchConfig] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Infer a scored trajectory from monotonically increasing observed frames.

    An optional observation at s0 is scored against the supplied initial state
    without allowing a move. No-known-color frames leave the beam and last
    evidence time unchanged, so the next observation receives the elapsed gap.
    An over-budget observation is still scored, never silently discarded.
    """
    config = config or NoiseSearchConfig()
    if isinstance(s0_frame_id, bool) or not isinstance(s0_frame_id, (int, np.integer)):
        raise ValueError('s0_frame_id must be an integer')
    started = time.perf_counter()
    beam = [_Candidate(_colors(initial_colors))]
    stats = []
    last_frame = int(s0_frame_id)
    previous_input_frame = None
    n_scored = 0
    n_skipped = 0
    tracking_lost = False
    total_known = 0
    for observation in observations:
        t_step = time.perf_counter()
        frame = observation.frame_id
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise ValueError('observation frame_id must be an integer')
        frame = int(frame)
        if frame < s0_frame_id or (previous_input_frame is not None and frame <= previous_input_frame):
            raise ValueError('observation frames must increase strictly and begin at/after s0')
        previous_input_frame = frame
        target = _colors(observation.target, observation=True)
        known = int(np.count_nonzero(target != UNKNOWN))
        total_known += known
        gap = frame - last_frame
        raw_depth = 0 if gap == 0 else int(gap // config.steps_per_move) + 1
        depth = min(raw_depth, config.max_depth)
        stat = dict(frame=frame, source=observation.source, from_frame=last_frame,
                    gap=gap, known=known, observed_fraction=known / 54,
                    known_by_face=[int(np.count_nonzero(face != UNKNOWN))
                                   for face in target.reshape(6, 9)], depth_limit=depth,
                    raw_depth_limit=raw_depth, depth_capped=raw_depth > depth)
        if not known:
            n_skipped += 1
            tracking_lost = True
            stat.update(status='no_observation', hit=False, candidates=len(beam),
                        tracking_status='lost', tracking_reasons=['no_known_facelets'],
                        evaluated_transitions=0, time=time.perf_counter() - t_step)
            stats.append(stat)
            if progress_callback is not None:
                progress_callback(dict(stat))
            continue
        table = tables.choose(depth)
        proposals, evaluated = _expand(beam, table, table.rows(depth), target, config)
        new_beam = []
        for rank, colors, predecessor, row, mismatches, loss in proposals:
            previous = beam[predecessor]
            moves = table.path(row)  # verifies the full 54-position permutation
            if not np.array_equal(replay_moves(previous.colors, moves), colors):
                raise ValueError(f'{table.name} row {row}: replayed colors differ')
            action_cost = config.action_cost * len(moves)
            mismatch_indices = np.flatnonzero((target != UNKNOWN) & (colors != target)).tolist()
            trace = dict(frame=frame, source=observation.source, from_frame=last_frame,
                         gap=gap, table=table.name, table_row=row,
                         table_depth=int(table.depths[row]), depth_limit=depth,
                         depth_capped=raw_depth > depth, moves=list(moves),
                         quarter_turns=len(moves), known=known, mismatches=mismatches,
                         mismatch_indices=mismatch_indices,
                         observation_cost=loss, action_cost=action_cost,
                         cumulative_score=rank[0],
                         within_noise_budget=mismatches <= config.outlier_budget)
            if config.fps is not None:
                trace.update(start_seconds=last_frame / config.fps,
                             end_seconds=frame / config.fps,
                             span_seconds=gap / config.fps)
            new_beam.append(_Candidate(
                colors, previous.path + moves, rank[0],
                previous.observation_cost + loss, previous.action_cost + action_cost,
                previous.raw_mismatches + mismatches, previous.trace + (trace,)))
        beam = new_beam
        best_trace = beam[0].trace[-1]
        n_scored += 1
        last_frame = frame
        score_gap = beam[1].score - beam[0].score if len(beam) > 1 else None
        # Saturation is deliberately conservative: same-state duplicates may
        # mean fewer than B genuine alternatives even if B proposals were seen.
        tracking_reasons = []
        if known < config.min_known_for_tracking:
            tracking_reasons.append('insufficient_known_facelets')
        if not best_trace['within_noise_budget']:
            tracking_reasons.append('residual_exceeds_noise_budget')
        if raw_depth > depth:
            tracking_reasons.append('time_budget_capped')
        tracking_status = ('lost' if tracking_reasons else
                           'reacquired' if tracking_lost else 'tracking')
        tracking_lost = bool(tracking_reasons)
        stat.update(status='scored', hit=True, table=table.name,
                    tracking_status=tracking_status, tracking_reasons=tracking_reasons,
                    table_rows=len(table.rows(depth)), candidates=len(beam),
                    beam_saturated=len(beam) == config.beam_width,
                    evaluated_transitions=evaluated,
                    best_score=beam[0].score, score_gap=score_gap,
                    best_mismatches=best_trace['mismatches'],
                    best_observation_cost=best_trace['observation_cost'],
                    within_noise_budget=best_trace['within_noise_budget'],
                    time=time.perf_counter() - t_step)
        stats.append(stat)
        if progress_callback is not None:
            progress_callback(dict(stat))
    final_candidates = []
    for candidate in beam:
        # Verify the entire returned concrete path, not just its last edge.
        if not np.array_equal(replay_moves(initial_colors, candidate.path), candidate.colors):
            raise ValueError('complete candidate path does not replay to its final colors')
        final_candidates.append(dict(
            colors=candidate.colors.copy(), path=list(candidate.path),
            depth=len(candidate.path), quarter_turns=len(candidate.path),
            table_steps=sum(step['table_depth'] for step in candidate.trace),
            score=candidate.score, observation_cost=candidate.observation_cost,
            action_cost=candidate.action_cost, raw_mismatches=candidate.raw_mismatches,
            trace=list(candidate.trace), replay_verified=True,
            over_budget_frames=[step['frame'] for step in candidate.trace
                                if not step['within_noise_budget']]))
    score_gap = beam[1].score - beam[0].score if len(beam) > 1 else None
    tail_unobserved = previous_input_frame is not None and previous_input_frame > last_frame
    return dict(
        candidates=final_candidates, stats=stats, config=asdict(config),
        status='observations_exhausted' if n_scored else 'no_observations',
        last_frame_id=last_frame, last_input_frame_id=previous_input_frame,
        n_hit=n_scored, n_scored=n_scored, n_skip=n_skipped, solved=None,
        observation_coverage=dict(input_frames=len(stats), scored_frames=n_scored,
                                  skipped_frames=n_skipped, known_facelets=total_known,
                                  mean_known_facelets=total_known / len(stats) if stats else 0.0),
        tracking_status=stats[-1]['tracking_status'] if stats else 'unobserved',
        score_gap=score_gap,
        ambiguous=(not n_scored or score_gap is None
                   or score_gap <= config.ambiguity_margin or tail_unobserved),
        unobserved_tail=tail_unobserved,
        any_depth_capped=any(stat['depth_capped'] for stat in stats),
        beam_saturated=any(stat.get('beam_saturated', False) for stat in stats),
        endpoint_evaluated=False, time=time.perf_counter() - started,
    )


def run_noise_tolerant_search(
    pkl_dir: Path, table_dir: Path, scramble_str: str, s0_frame_id: int,
    frame_list: Sequence[int], *, config: Optional[NoiseSearchConfig] = None,
    tables: Optional[TransitionTables] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Load only original cached observations through the corrected loader.

    Fail closed if a selected frame has a user-corrected override or is marked
    ``user_modified``. This prevents the strict loader's override preference
    from accidentally introducing manual evidence into an automatic experiment.
    There are no user-edit, endpoint, review, or synthetic-completion hooks.
    """
    directory = Path(pkl_dir)

    def observations():
        for frame in frame_list:
            original = directory / f'f{frame}_data.pkl'
            if (directory / f'f{frame}_data_user.pkl').exists():
                raise ValueError(f'frame {frame} has a manually corrected override')
            with original.open('rb') as handle:
                raw = pickle.load(handle)
            if raw.get('user_modified'):
                raise ValueError(f'frame {frame} is marked user_modified')
            target, visible = load_observation(directory, frame)
            if visible != np.flatnonzero(target != UNKNOWN).tolist():
                raise ValueError(f'frame {frame}: loader known-color mask is inconsistent')
            yield Observation(frame, target, str(original))

    return search_observations(
        scramble_to_s0(scramble_str), s0_frame_id, observations(),
        tables=tables or load_transition_tables(table_dir), config=config,
        progress_callback=progress_callback)
