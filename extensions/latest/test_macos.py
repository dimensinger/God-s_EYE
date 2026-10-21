"""宿主适配和事后验收的边界测试。"""
import unittest
from unittest.mock import Mock, patch
from extensions.latest.tools.host_runtime import configure_host
from scripts.benchmark_latest_macos import verify


class MacHostTests(unittest.TestCase):
    def test_mac_does_not_claim_affinity(self):
        process = Mock()
        with patch('sys.platform', 'darwin'), patch('platform.machine', return_value='arm64'), patch('os.cpu_count', return_value=8):
            self.assertIsNone(configure_host({'runtime_platform':'macos_arm64_native'}, process, True))
        process.cpu_affinity.assert_not_called()

    def test_wrong_host_rejected(self):
        with patch('sys.platform', 'linux'):
            with self.assertRaises(RuntimeError):
                configure_host({'runtime_platform':'macos_arm64_native'}, Mock())

    def test_reference_does_not_override_wrong_result(self):
        from core.temporal.engine.cube_state import CubeStateEngine
        colors = list(CubeStateEngine.solved().get_all_facelets())
        result = verify({'scramble':'R', 'reference_lines':["R'"]}, {'candidates':[{'path':[], 'colors':colors}]})
        self.assertLess(result['solved_facelets'], 54)
        self.assertFalse(result['replay_matches_returned_colors'])


if __name__ == '__main__':
    unittest.main()
