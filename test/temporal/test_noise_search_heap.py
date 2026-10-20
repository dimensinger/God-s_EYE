"""Synthetic exact-ranking checks; no videos, endpoints, or model runtimes."""
import heapq
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.temporal.beam_core import noise_tolerant_search as noise


def brute_force(beam, table, rows, target, config):
    """Independent all-expansions oracle, with no streaming pruning or heap."""
    best = {}
    for predecessor, candidate in enumerate(beam):
        for raw_row in rows:
            row = int(raw_row)
            colors = candidate.colors[table.states[row]]
            mismatches = int(np.count_nonzero(
                (colors != target) & (target != noise.UNKNOWN)))
            loss = (min(mismatches, config.outlier_budget) * config.outlier_cost
                    + max(mismatches - config.outlier_budget, 0) * config.mismatch_cost)
            quarter_turns = int(table.quarter_turns[row])
            rank = (float(candidate.score + loss + config.action_cost * quarter_turns),
                    len(candidate.path) + quarter_turns, predecessor, row)
            key = colors.tobytes()
            if key not in best or rank < best[key][0]:
                best[key] = (rank, key, predecessor, row, mismatches, float(loss))
    return sorted(best.values(), key=lambda proposal: proposal[0])[:config.beam_width]


def normalized(proposals):
    return [(rank, colors.tobytes(), predecessor, row, mismatches, loss)
            for rank, colors, predecessor, row, mismatches, loss in proposals]


def identity_table():
    return SimpleNamespace(states=np.arange(54, dtype=np.uint8)[None, :],
                           quarter_turns=np.zeros(1, dtype=np.uint16))


class NoiseSearchHeapTests(unittest.TestCase):
    def assert_matches_oracle(self, beam, table, rows, target, config):
        expected = brute_force(beam, table, rows, target, config)
        proposals, evaluated = noise._expand(beam, table, rows, target, config)
        self.assertEqual(normalized(proposals), expected)
        self.assertEqual(evaluated, len(beam) * len(rows))
        self.assertEqual(len({proposal[1].tobytes() for proposal in proposals}), len(proposals))
        return proposals

    def test_randomized_distinct_state_oracle_across_chunk_and_beam_sizes(self):
        for seed in range(8):
            rng = np.random.default_rng(20261013 + seed)
            # Deliberately duplicate table rows and predecessor colors. These
            # arbitrary permutations isolate selection from cube path logic.
            permutations = np.array([rng.permutation(54) for _ in range(31)], dtype=np.uint8)
            permutations = np.concatenate((permutations, permutations[:9]))
            table = SimpleNamespace(states=permutations,
                                    quarter_turns=rng.integers(0, 7, 40, dtype=np.uint16))
            colors = [rng.integers(0, 6, 54, dtype=np.uint8) for _ in range(4)]
            beam = [noise._Candidate(colors[i % 4].copy(), ('R',) * (i % 5),
                                     float(rng.integers(0, 12)) / 4)
                    for i in range(9)]
            target = rng.integers(0, 6, 54, dtype=np.uint8)
            target[rng.random(54) < seed / 8] = noise.UNKNOWN
            rows = rng.permutation(40).astype(np.int64)
            for width in (1, 3, 16, 512):
                for chunk_rows in (1, 7, 64):
                    with self.subTest(seed=seed, width=width, chunk_rows=chunk_rows):
                        config = noise.NoiseSearchConfig(
                            beam_width=width, chunk_rows=chunk_rows,
                            action_cost=(0, .15)[seed % 2],
                            outlier_budget=seed, outlier_cost=(0, .25)[seed % 2])
                        self.assert_matches_oracle(beam, table, rows, target, config)

    def test_equal_scores_preserve_turn_predecessor_and_row_tiebreaks(self):
        rng = np.random.default_rng(24)
        colors = rng.integers(0, 6, 54, dtype=np.uint8)
        table = SimpleNamespace(
            states=np.array([np.arange(54), np.roll(np.arange(54), 1),
                             np.arange(54), np.roll(np.arange(54), 1)], dtype=np.uint8),
            quarter_turns=np.array([2, 0, 0, 0], dtype=np.uint16))
        beam = [noise._Candidate(colors, ('R',), 0),
                noise._Candidate(colors, (), 0), noise._Candidate(colors, (), 0)]
        target = np.full(54, noise.UNKNOWN, dtype=np.uint8)
        for width in (1, 2, 3):
            config = noise.NoiseSearchConfig(beam_width=width, chunk_rows=1, action_cost=0)
            proposals = self.assert_matches_oracle(
                beam, table, np.array([3, 2, 1, 0]), target, config)
            self.assertEqual(proposals[0][0], (0.0, 0, 1, 1))
            if width > 1:
                self.assertEqual(proposals[1][0], (0.0, 0, 1, 2))

    def test_evicted_state_can_reenter_with_a_better_path(self):
        rng = np.random.default_rng(13)
        colors = [rng.integers(0, 6, 54, dtype=np.uint8) for _ in range(4)]
        beam = [noise._Candidate(colors[index], (), score)
                for index, score in [(0, 10), (1, 9), (2, 8), (3, 7),
                                     (0, 1), (1, 0), (0, 2)]]
        config = noise.NoiseSearchConfig(beam_width=2, chunk_rows=1)
        proposals = self.assert_matches_oracle(
            beam, identity_table(), np.array([0]),
            np.full(54, noise.UNKNOWN, dtype=np.uint8), config)
        self.assertEqual([proposal[2] for proposal in proposals], [5, 4])

    def test_lowest_score_wins_even_when_its_path_is_longer(self):
        colors = np.arange(54, dtype=np.uint8) % 6
        beam = [noise._Candidate(colors, (), 4),
                noise._Candidate(colors, ('R',) * 12, 1),
                noise._Candidate(colors, (), 2)]
        proposals = self.assert_matches_oracle(
            beam, identity_table(), np.array([0]),
            np.full(54, noise.UNKNOWN, dtype=np.uint8),
            noise.NoiseSearchConfig(beam_width=1))
        self.assertEqual(proposals[0][0], (1.0, 12, 1, 0))

    def test_lazy_heap_entries_are_compacted_while_worst_state_stays_live(self):
        rng = np.random.default_rng(91)
        colors = [rng.integers(0, 6, 54, dtype=np.uint8) for _ in range(5)]
        # The unchanged, expensive first state stays at the heap root while
        # improvements to the other four bury stale entries below that root.
        beam = [noise._Candidate(colors[0], (), 1000)]
        for score in range(60, 0, -1):
            beam.extend(noise._Candidate(state, (), score) for state in colors[1:])
        for width in (5, 8):  # both a full and a not-yet-full pool
            with self.subTest(width=width):
                sizes = []
                rebuilt_sizes = []
                original_push = heapq.heappush
                original_heapify = heapq.heapify

                def record_push(heap, entry):
                    original_push(heap, entry)
                    sizes.append(len(heap))

                def record_heapify(heap):
                    original_heapify(heap)
                    rebuilt_sizes.append(len(heap))

                with patch.object(heapq, 'heappush', side_effect=record_push), \
                        patch.object(heapq, 'heapify', side_effect=record_heapify):
                    self.assert_matches_oracle(
                        beam, identity_table(), np.array([0]),
                        np.full(54, noise.UNKNOWN, dtype=np.uint8),
                        noise.NoiseSearchConfig(beam_width=width))
                self.assertTrue(rebuilt_sizes)
                self.assertLessEqual(max(sizes), 2 * width + 1)
                self.assertLessEqual(max(rebuilt_sizes), width)

    def test_empty_inputs_and_all_states_fit(self):
        colors = np.arange(54, dtype=np.uint8) % 6
        target = np.full(54, noise.UNKNOWN, dtype=np.uint8)
        config = noise.NoiseSearchConfig(beam_width=512)
        for beam, rows in [([], np.array([0])),
                           ([noise._Candidate(colors)], np.array([], dtype=np.int64)),
                           ([noise._Candidate(colors)], np.array([0, 0]))]:
            with self.subTest(candidates=len(beam), rows=len(rows)):
                self.assert_matches_oracle(beam, identity_table(), rows, target, config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
