import unittest

from cfop_solver import analyze_formula
from cfop_solver.notation import compile_formula, parse_formula


class AnalyzerTests(unittest.TestCase):
    def test_empty_formula_is_all_skip(self):
        result = analyze_formula("", base="white")
        selected = result["selected"]
        self.assertTrue(result["final_solved"])
        self.assertEqual(selected["milestones"]["C"]["turn_index"], 0)
        self.assertEqual(selected["milestones"]["F"]["turn_index"], 0)
        self.assertEqual(selected["milestones"]["O"]["turn_index"], 0)
        self.assertEqual(selected["milestones"]["P"]["turn_index"], 0)

    def test_single_turn_reconstruction_finishes_all_stages(self):
        result = analyze_formula("R", base="white")
        selected = result["selected"]
        self.assertTrue(result["final_solved"])
        self.assertEqual(result["inverse_scramble"], "R'")
        self.assertEqual(selected["milestones"]["P"]["turn_index"], 1)

    def test_auto_base_keeps_white_as_tie_breaker(self):
        result = analyze_formula("R", base="auto")
        self.assertEqual(result["selected"]["base_color"], "white")

    def test_selected_candidate_exposes_raw_basis_faces_for_visual_modes(self):
        result = analyze_formula("R", base="white")
        basis_faces = result["selected"]["basis_faces"]

        self.assertEqual(basis_faces["D"], "D")
        self.assertEqual(basis_faces["U"], "U")
        self.assertEqual(set(basis_faces), {"U", "D", "F", "B", "R", "L"})

    def test_cube_rotations_change_later_move_basis(self):
        events = compile_formula(parse_formula("y R"))

        self.assertFalse(events[0].changes_state)
        self.assertTrue(events[0].changes_basis)
        self.assertEqual(events[0].basis_turn.axis, (0, 1, 0))
        self.assertEqual(events[0].basis_turn.layers, (-1, 0, 1))
        self.assertEqual(events[1].physical_turn.axis, (0, 0, 1))

        result = analyze_formula("x y z R", base="white")
        self.assertEqual(result["state_turn_count"], 1)
        self.assertEqual(result["basis_turn_count"], 3)
        self.assertEqual(result["operation_count"], 4)
        self.assertTrue(result["visual_turns"][0]["changes_basis"])
        self.assertFalse(result["visual_turns"][0]["changes_state"])
        self.assertNotEqual(
            result["visual_frames"][0]["view_axes"],
            result["visual_frames"][1]["view_axes"],
        )

    def test_exact_replacement_uses_current_rotation_basis(self):
        result = analyze_formula("y R R", base="white")
        branches = result["selected"]["playback_branches"]
        branch = next(branch for branch in branches if branch["kind"] == "exact_replacement")

        self.assertEqual(branch["original_formula"], "R R")
        self.assertEqual(branch["replacement_formula"], "R2")
        self.assertEqual(result["basis_turn_count"], 1)
        self.assertEqual(result["state_turn_count"], 2)

    def test_coach_report_separates_issues_from_highlights(self):
        result = analyze_formula("F' L' B F U' B' U F'", base="white")
        coach = result["selected"]["coach"]

        self.assertGreaterEqual(len(coach["issues"]), 1)
        self.assertIn("summary", coach)
        self.assertEqual(coach["summary"]["issue_count"], len(coach["issues"]))
        self.assertTrue(
            any(issue["title"] == "F2L 衔接风险" for issue in coach["issues"])
        )

        timeline_tags = [
            tag
            for tags in coach["timeline_tags"].values()
            for tag in tags
        ]
        self.assertTrue(timeline_tags)
        self.assertTrue(all(tag["kind"] == "issue" for tag in timeline_tags))

    def test_coach_empty_state_does_not_create_fake_issue(self):
        result = analyze_formula("", base="white")
        coach = result["selected"]["coach"]

        self.assertEqual(coach["issues"], [])
        self.assertEqual(coach["timeline_tags"], {})
        self.assertEqual(
            coach["summary"]["message"],
            "暂无被当前阈值标记的问题；请查看收益指标",
        )
        self.assertGreaterEqual(len(coach["highlights"]), 1)

    def test_benefit_reviews_cover_cfop_payoff_nodes(self):
        formula = (
            "L' F' R' B U' B D L D L' D' L' D2 L D L' D' L "
            "D' B' R' D' R B D B R' B' R2 D' R' D R D R' "
            "D' D2 R2 U L' F2 L R' D' R U' R' D' R' D2"
        )
        result = analyze_formula(formula, base="auto")
        coach = result["selected"]["coach"]
        groups = [review["group"] for review in coach["benefit_reviews"]]

        self.assertIn("C→F", groups)
        self.assertIn("F2L", groups)
        self.assertIn("F→O", groups)
        self.assertGreaterEqual(coach["summary"]["review_count"], 6)
        self.assertTrue(
            any(issue["title"] == "F2L 回退成本" for issue in coach["issues"])
        )
        issue = next(issue for issue in coach["issues"] if issue["title"] == "F2L 回退成本")
        self.assertIn("local_search", issue)
        self.assertEqual(issue["local_search"]["original_formula"], "D' B' R' D' R")
        self.assertGreater(issue["local_search"]["explored_nodes"], 1000)
        self.assertGreaterEqual(len(issue["local_search"]["candidates"]), 1)

        branches = result["selected"]["playback_branches"]
        self.assertGreaterEqual(len(branches), 1)
        branch = next(branch for branch in branches if branch["kind"] == "exact_replacement")
        self.assertEqual(branch["original_formula"], "D' D2")
        self.assertEqual(branch["replacement_formula"], "D")
        self.assertEqual(branch["saved_turns"], 1)
        self.assertTrue(branch["final_solved"])
        self.assertTrue(branch["visual_frames"])
        self.assertTrue(branch["visual_turns"])

        self.assertTrue(all(branch["kind"] != "review_replay" for branch in branches))
        self.assertTrue(
            all(
                branch["kind"] != "exploration" or branch["final_solved"]
                for branch in branches
            )
        )
        summary = result["selected"]["branch_summary"]
        self.assertGreaterEqual(summary["recommended_count"], len(branches))
        self.assertEqual(summary["exact_replacement_count"], 1)
        self.assertGreaterEqual(summary["discarded_count"], 1)
        self.assertIn("candidate_not_solved", summary["discarded_reasons"])
        self.assertGreaterEqual(summary["candidate_search_count"], 1)
        self.assertGreaterEqual(summary["candidate_total"], 1)
        self.assertGreaterEqual(len(summary["rejected_candidates"]), 1)

    def test_rejected_optimization_candidates_are_reported_not_recommended(self):
        formula = "F' L' B F U' B' U F'"
        result = analyze_formula(formula, base="white")
        branches = result["selected"]["playback_branches"]
        summary = result["selected"]["branch_summary"]

        self.assertTrue(all(branch["kind"] == "exact_replacement" for branch in branches))
        self.assertGreaterEqual(summary["candidate_search_count"], 1)
        self.assertGreaterEqual(summary["candidate_total"], 1)
        self.assertIn("candidate_not_solved", summary["discarded_reasons"])
        self.assertGreaterEqual(len(summary["rejected_candidates"]), 1)
        self.assertTrue(
            all(
                candidate["candidate_formula"] not in {
                    branch["replacement_formula"] for branch in branches
                }
                for candidate in summary["rejected_candidates"]
            )
        )


if __name__ == "__main__":
    unittest.main()
