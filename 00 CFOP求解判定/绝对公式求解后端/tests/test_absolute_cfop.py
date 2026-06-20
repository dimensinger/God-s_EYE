from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from absolute_cfop import analyze_formula, invert_tokens, parse_formula, tokens_to_text
from absolute_cfop.constants import COLOR_BY_FACE
from absolute_cfop.cube_state import CubeState
from absolute_cfop.moves import compile_formula


class AbsoluteCfopTests(unittest.TestCase):
    def test_color_mapping_matches_frontend_table(self) -> None:
        self.assertEqual(COLOR_BY_FACE["R"], "red")
        self.assertEqual(COLOR_BY_FACE["L"], "orange")
        self.assertEqual(COLOR_BY_FACE["U"], "white")
        self.assertEqual(COLOR_BY_FACE["D"], "yellow")
        self.assertEqual(COLOR_BY_FACE["F"], "green")
        self.assertEqual(COLOR_BY_FACE["B"], "blue")

    def test_inverse_reverses_order_and_inverts_tokens(self) -> None:
        tokens = parse_formula("R U R' F2")
        self.assertEqual(tokens_to_text(invert_tokens(tokens)), "F2 R U' R'")

    def test_curly_prime_is_normalized(self) -> None:
        tokens = parse_formula("R’ U")
        self.assertEqual(tokens_to_text(tokens), "R' U")

    def test_face_turn_tracks_current_color_center(self) -> None:
        state = CubeState.solved()
        events = compile_formula(parse_formula("x U"), state)
        self.assertEqual(events[0].physical_turn.layers, (-1, 0, 1))
        self.assertNotEqual(events[1].physical_turn.axis, (0, 1, 0))

    def test_analyze_empty_formula_is_solved_at_start(self) -> None:
        result = analyze_formula("")
        self.assertTrue(result["final_solved"])
        self.assertEqual(result["visual_frames"][0]["cubies"][13]["kind"], "core")
        self.assertEqual(result["selected"]["milestones"]["P"]["token_index"], 0)

    def test_inverse_scramble_then_formula_returns_solved(self) -> None:
        result = analyze_formula("R U R' U'", "white")
        self.assertEqual(result["inverse_scramble"], "U R U' R'")
        self.assertTrue(result["final_solved"])
        self.assertEqual(result["token_count"], 4)
        self.assertEqual(len(result["visual_frames"]), 5)
        self.assertEqual(len(result["visual_turns"]), 4)

    def test_auto_base_detects_white_for_long_cfop_formula(self) -> None:
        formula = (
            "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' "
            "D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R "
            "S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' "
            "R' D' R D R' B' D'"
        )
        result = analyze_formula(formula, "auto")
        selected = result["selected"]
        self.assertEqual(selected["base_color"], "white")
        self.assertTrue(selected["auto_detection"]["detected"])
        self.assertEqual(selected["milestones"]["C"]["token_index"], 9)
        self.assertEqual(selected["milestones"]["F"]["token_index"], 44)
        self.assertEqual(selected["milestones"]["O"]["token_index"], 53)
        self.assertEqual(selected["milestones"]["P"]["token_index"], 72)
        self.assertEqual(result["visual_frames"][0]["view_axes"]["y"], [0, -1, 0])
        self.assertEqual(result["visual_frames"][0]["view_axes"]["z"], [0, 0, 1])
        self.assertGreaterEqual(len(result["base_candidates"]), 6)


if __name__ == "__main__":
    unittest.main()
