import unittest

from cfop_solver.cube_state import CubeState
from cfop_solver.notation import compile_formula, invert_turns, parse_formula, state_turns


class CubeStateTests(unittest.TestCase):
    def assert_formula_round_trips(self, formula):
        turns = state_turns(compile_formula(parse_formula(formula)))
        state = CubeState.solved()
        state.apply_turns(turns)
        state.apply_turns(invert_turns(turns))
        self.assertTrue(state.is_fully_solved())

    def test_basic_moves_round_trip(self):
        self.assert_formula_round_trips("R U R' U' F2")

    def test_wide_slice_and_view_rotation_round_trip(self):
        self.assert_formula_round_trips("x R U R' y M U2 Rw")


if __name__ == "__main__":
    unittest.main()
