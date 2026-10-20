"""Synthetic-only regressions: no evaluation video, annotations, or endpoint data."""
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.temporal.engine.cube_state import CubeStateEngine
from core.temporal.beam_core.observation_alignment import body_to_engine_permutation
from core.temporal.beam_core import noise_tolerant_search as noise


def initial_state():
    engine = CubeStateEngine.solved()
    for move in ('R', 'U', "F'", 'L', 'D'):
        engine.apply_move(move)
    return np.asarray(engine.get_all_facelets(), dtype=np.uint8)


def independent_replay(initial, moves):
    engine = CubeStateEngine()
    for i, value in enumerate(initial):
        engine.set_facelet(i, int(value))
    for move in moves:
        engine.apply_move(move)
    return np.asarray(engine.get_all_facelets(), dtype=np.uint8)


def fixture_tables():
    # Tiny hand-listed trees, NOT a generated BFS. Include every persisted macro.
    actions = list(range(13)) + list(range(14, 18))
    states = [np.arange(54, dtype=np.uint8)]
    parents = [[-1, -1]]
    depths = [0]
    for action in actions:
        label = noise.TABLE_ACTIONS[action]
        permutation = np.arange(54, dtype=np.uint8)
        for move in noise.expand_table_path([label]):
            permutation = permutation[noise._BASIC_PERMS[move]]
        states.append(permutation)
        parents.append([0, action])
        depths.append(1)
    # Add one R U transition at depth 2 and then R U F at depth 3.
    r_row = 1 + actions.index(4)
    states.append(states[r_row][noise._BASIC_PERMS['U']])
    parents.append([r_row, 0]); depths.append(2)
    states.append(states[-1][noise._BASIC_PERMS['F']])
    parents.append([len(states) - 2, 8]); depths.append(3)
    table = noise.TransitionTable(np.array(states), np.array(parents),
                                  np.array(depths), name='fixture')
    return noise.TransitionTables(table, table)


class NoiseTolerantSearchTests(unittest.TestCase):
    def setUp(self):
        self.initial = initial_state()
        self.tables = fixture_tables()
        self.config = noise.NoiseSearchConfig(beam_width=8, steps_per_move=10,
                                              chunk_rows=4)

    def search(self, observations, **kwargs):
        return noise.search_observations(self.initial, 0, observations,
                                          tables=self.tables,
                                          config=kwargs.pop('config', self.config), **kwargs)

    def test_two_bad_colors_do_not_eliminate_correct_trajectory(self):
        first = independent_replay(self.initial, ['R'])
        second = independent_replay(first, ['U'])
        noisy_first = first.copy(); noisy_first[[0, 20]] = (noisy_first[[0, 20]] + 1) % 6
        noisy_second = second.copy(); noisy_second[[9, 44]] = (noisy_second[[9, 44]] + 1) % 6
        result = self.search([noise.Observation(1, noisy_first), noise.Observation(2, noisy_second)])
        best = result['candidates'][0]
        self.assertEqual(best['path'], ['R', 'U'])
        np.testing.assert_array_equal(best['colors'], second)
        self.assertEqual([step['mismatches'] for step in best['trace']], [2, 2])
        self.assertAlmostEqual(best['observation_cost'], 1.0)
        self.assertAlmostEqual(best['action_cost'], .3)
        self.assertTrue(best['replay_verified'])
        self.assertIsNone(result['solved'])
        self.assertFalse(result['endpoint_evaluated'])

    def test_unknown_facelets_have_zero_loss(self):
        target = independent_replay(self.initial, ['R'])
        target[[0, 8, 20, 44]] = noise.UNKNOWN
        result = self.search([noise.Observation(1, target)])
        self.assertEqual(result['candidates'][0]['path'], ['R'])
        self.assertEqual(result['candidates'][0]['observation_cost'], 0)
        self.assertEqual(result['stats'][0]['known'], 50)
        self.assertEqual(sum(result['stats'][0]['known_by_face']), 50)

    def test_no_observations_do_not_invent_moves_or_success(self):
        result = self.search([noise.Observation(10, np.full(54, 7)),
                              noise.Observation(20, np.full(54, 7))])
        self.assertEqual(result['candidates'][0]['path'], [])
        self.assertEqual(result['candidates'][0]['score'], 0)
        np.testing.assert_array_equal(result['candidates'][0]['colors'], self.initial)
        self.assertEqual(result['last_frame_id'], 0)
        self.assertEqual(result['n_skip'], 2)
        self.assertEqual(result['status'], 'no_observations')
        self.assertTrue(result['ambiguous'])
        self.assertTrue(result['unobserved_tail'])
        self.assertEqual(result['tracking_status'], 'lost')

    def test_missing_frame_preserves_gap_then_reports_reacquisition(self):
        result = self.search([noise.Observation(1, np.full(54, 7)),
                              noise.Observation(11, independent_replay(self.initial, ['R', 'U']))])
        self.assertEqual(result['stats'][1]['gap'], 11)
        self.assertEqual(result['stats'][1]['depth_limit'], 2)
        self.assertEqual(result['stats'][1]['tracking_status'], 'reacquired')
        self.assertEqual(result['candidates'][0]['path'], ['R', 'U'])

    def test_contradictory_observation_is_scored_and_flagged(self):
        result = self.search([noise.Observation(1, np.zeros(54, dtype=np.uint8))])
        best = result['candidates'][0]
        self.assertEqual(best['path'], [])
        self.assertEqual(best['raw_mismatches'], 45)
        self.assertGreater(best['observation_cost'], 0)
        self.assertEqual(best['over_budget_frames'], [1])
        self.assertEqual(result['stats'][0]['tracking_status'], 'lost')
        self.assertIn('residual_exceeds_noise_budget', result['stats'][0]['tracking_reasons'])
        self.assertIsNone(result['solved'])

    def test_start_observation_cannot_move_initial_state(self):
        target = independent_replay(self.initial, ['R'])
        result = self.search([noise.Observation(0, target)])
        self.assertEqual(result['candidates'][0]['path'], [])
        self.assertGreater(result['candidates'][0]['raw_mismatches'], 0)
        self.assertEqual(result['stats'][0]['depth_limit'], 0)

    def test_budget_and_time_diagnostics_are_explicit(self):
        config = noise.NoiseSearchConfig(beam_width=2, max_depth=1,
                                        steps_per_move=10, fps=30)
        result = self.search([noise.Observation(100, self.initial)], config=config)
        self.assertEqual(result['stats'][0]['raw_depth_limit'], 11)
        self.assertTrue(result['any_depth_capped'])
        self.assertLessEqual(len(result['candidates']), 2)
        self.assertEqual(result['candidates'][0]['trace'][0]['span_seconds'], 100 / 30)
        self.assertTrue(result['beam_saturated'])

    def test_every_macro_expands_and_replays_as_table_semantics(self):
        expected = {'M': ['R', "L'"], 'E': ['U', "D'"], "E'": ["U'", 'D'],
                    'S': ["F'", 'B'], "S'": ['F', "B'"]}
        for label, moves in expected.items():
            with self.subTest(label=label):
                result = self.search([noise.Observation(1, independent_replay(self.initial, moves))])
                self.assertEqual(result['candidates'][0]['path'], moves)
                self.assertEqual(result['candidates'][0]['quarter_turns'], 2)
                self.assertEqual(result['candidates'][0]['table_steps'], 1)
        with self.assertRaises(ValueError):
            noise.expand_table_path(["M'"])

    def test_duplicate_state_keeps_best_score_path(self):
        # R followed by R' and identity followed by identity both end at S0.
        result = self.search([noise.Observation(1, self.initial), noise.Observation(2, self.initial)])
        candidates = result['candidates']
        self.assertEqual(candidates[0]['path'], [])
        self.assertEqual(candidates[0]['score'], 0)
        keys = [candidate['colors'].tobytes() for candidate in candidates]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertLessEqual(len(candidates), self.config.beam_width)

    def test_sparse_ambiguity_and_loss_are_not_success(self):
        target = np.full(54, 7, dtype=np.uint8); target[4] = self.initial[4]
        result = self.search([noise.Observation(1, target)])
        self.assertTrue(result['ambiguous'])
        self.assertEqual(result['tracking_status'], 'lost')
        self.assertIsNone(result['solved'])

    def test_frame_order_and_configuration_are_validated(self):
        for frames in ([1, 1], [2, 1], [-1]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self.search([noise.Observation(frame, self.initial) for frame in frames])
        for kwargs in ({'beam_width': 0}, {'max_depth': 7}, {'chunk_rows': 0},
                       {'action_cost': -1}, {'mismatch_cost': float('nan')},
                       {'steps_per_move': 0}, {'outlier_cost': 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                noise.NoiseSearchConfig(**kwargs)

    def test_inconsistent_table_paths_are_rejected(self):
        table = fixture_tables().c3
        table.states[1] = table.states[2]
        with self.assertRaisesRegex(ValueError, 'permutation mismatch'):
            table.path(1)

    def test_undefined_macro_code_in_table_is_rejected(self):
        table = fixture_tables().c3
        table.parents[1, 1] = 13
        with self.assertRaises(ValueError):
            noise.TransitionTable(table.states, table.parents, table.depths)

    def test_cached_arrays_are_mmap_and_index_pickle_is_never_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            table = self.tables.c3
            for prefix in ('bfs_c3', 'bfs'):
                for suffix, array in [('states', table.states), ('parents', table.parents),
                                      ('depth', table.depths)]:
                    np.save(directory / f'{prefix}_{suffix}.npy', array)
            with patch.object(noise.pickle, 'load', side_effect=AssertionError('index read')):
                first = noise.load_transition_tables(directory)
                second = noise.load_transition_tables(directory)
            self.assertIs(first, second)
            self.assertIsInstance(first.c3.states, np.memmap)
            self.assertIsInstance(first.c6.states, np.memmap)

    def test_original_pkl_uses_corrected_alignment_and_rejects_manual_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            scramble = 'R U F\' L D'
            target = independent_replay(self.initial, ['R'])
            raw = target[body_to_engine_permutation(np.eye(3))]
            original = directory / 'f1_data.pkl'
            original.write_bytes(pickle.dumps(dict(colors_array=raw, sigma=np.eye(3))))
            result = noise.run_noise_tolerant_search(directory, Path('unused'), scramble, 0, [1],
                                                     config=self.config, tables=self.tables)
            self.assertEqual(result['candidates'][0]['path'], ['R'])
            self.assertEqual(result['stats'][0]['source'], str(original))
            override = directory / 'f1_data_user.pkl'; override.write_bytes(b'not read')
            with self.assertRaisesRegex(ValueError, 'manually corrected'):
                noise.run_noise_tolerant_search(directory, Path('unused'), scramble, 0, [1],
                                               config=self.config, tables=self.tables)
            override.unlink()
            original.write_bytes(pickle.dumps(dict(colors_array=raw, user_modified=True)))
            with self.assertRaisesRegex(ValueError, 'user_modified'):
                noise.run_noise_tolerant_search(directory, Path('unused'), scramble, 0, [1],
                                               config=self.config, tables=self.tables)

    def test_streamed_topk_matches_brute_force_unique_state_ranking(self):
        rng = np.random.default_rng(20261013)
        initial_beam = [noise._Candidate(independent_replay(self.initial, moves), tuple(moves), score)
                        for moves, score in [([], 0), (['R'], .15), (["U'"], .3)]]
        target = independent_replay(self.initial, ['R', 'U'])
        target[rng.choice(54, 5, replace=False)] = 7
        target[3] = (int(target[3]) + 1) % 6
        table = self.tables.c3; rows = table.rows(2)
        expected = {}
        for predecessor, candidate in enumerate(initial_beam):
            for row in rows:
                colors = candidate.colors[table.states[row]]
                mismatches = np.count_nonzero((colors != target) & (target != 7))
                loss = float(noise.observation_loss(mismatches, self.config))
                score = candidate.score + loss + self.config.action_cost * table.quarter_turns[row]
                rank = (score, len(candidate.path) + int(table.quarter_turns[row]), predecessor, int(row))
                key = colors.tobytes()
                if key not in expected or rank < expected[key]:
                    expected[key] = rank
        expected = sorted(expected.items(), key=lambda entry: entry[1])[:self.config.beam_width]
        actual, evaluated = noise._expand(initial_beam, table, rows, target, self.config)
        self.assertEqual([(p[1].tobytes(), p[0]) for p in actual], expected)
        self.assertEqual(evaluated, len(initial_beam) * len(rows))


if __name__ == '__main__':
    unittest.main(verbosity=2)
