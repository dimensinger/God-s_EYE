import unittest

from cfop_solver.notation import compile_formula, parse_formula, state_turns


class NotationTests(unittest.TestCase):
    def test_parse_standard_tokens(self):
        tokens = parse_formula("R U R' U2 x y' Rw M r")
        self.assertEqual(
            [token.normalized for token in tokens],
            ["R", "U", "R'", "U2", "x", "y'", "Rw", "M", "Rw"],
        )

    def test_rotations_do_not_create_state_turns(self):
        events = compile_formula(parse_formula("x y z R"))
        self.assertEqual(len(events), 4)
        self.assertEqual(len(state_turns(events)), 1)


if __name__ == "__main__":
    unittest.main()
