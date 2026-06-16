import unittest

from web_app import app


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_reports_frontend_capabilities(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["ok"])
        self.assertIn("api_version", payload)
        self.assertTrue(payload["features"]["cube_rotations_change_basis"])
        self.assertFalse(payload["features"]["independent_cfop_branch_solver"])

    def test_analyze_endpoint_returns_frontend_contract_fields(self):
        response = self.client.post(
            "/api/analyze",
            json={"formula": "y R R", "base": "white"},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["basis_turn_count"], 1)
        self.assertEqual(payload["state_turn_count"], 2)
        self.assertIn("visual_frames", payload)
        self.assertIn("visual_turns", payload)
        self.assertIn("branch_summary", payload["selected"])
        self.assertEqual(
            payload["selected"]["playback_branches"][0]["replacement_formula"],
            "R2",
        )

    def test_analyze_endpoint_returns_400_for_bad_formula(self):
        response = self.client.post(
            "/api/analyze",
            json={"formula": "Q", "base": "white"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main()
