"""入口、包导入和 BFS 表持久化边界烟测。"""

import ast
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from core.temporal.beam_core.action_space import ALL_ACTIONS_19
from core.temporal.beam_core.table_store import TABLE_ACTIONS, load_table, reconstruct_path
from core.temporal.engine.cube_state import CubeStateEngine


ROOT = Path(__file__).resolve().parents[3]


class RuntimeBoundaryTests(unittest.TestCase):
    def test_cli_help_needs_no_models_tables_or_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "run.py"), "--help"],
                cwd=temporary_directory, capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("统一入口", result.stdout)

    def test_beam_package_import_is_lightweight(self):
        code = (
            "import sys; import core.temporal.beam_core; "
            "assert 'av' not in sys.modules; "
            "from core.temporal.beam_core import BeamNode; assert BeamNode is not None"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_core_has_no_legacy_top_level_imports(self):
        violations = []
        for path in (ROOT / "core").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(
                    name == "beam_core" or name.startswith("beam_core.")
                    or name == "engine" or name.startswith("engine.")
                    for name in names
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(violations, [])

    def test_core_does_not_mutate_python_import_path(self):
        violations = []
        for path in (ROOT / "core").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                owner = node.func.value
                if (
                    isinstance(owner, ast.Attribute)
                    and isinstance(owner.value, ast.Name)
                    and owner.value.id == "sys"
                    and owner.attr == "path"
                    and node.func.attr in {"insert", "append", "extend"}
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(violations, [])

    def test_engine_facelet_order_and_inverse_moves_are_stable(self):
        solved = CubeStateEngine.solved()
        # Body face order U/R/F/D/L/B uses physical color IDs W/R/G/Y/O/B.
        expected = [color for color in (0, 4, 2, 1, 5, 3) for _ in range(9)]
        self.assertEqual(solved.get_all_facelets(), expected)
        for move in ("U", "D", "L", "R", "F", "B"):
            cube = CubeStateEngine.solved()
            cube.apply_sequence([move, f"{move}'"])
            self.assertEqual(cube, solved)

    def test_table_store_round_trip_without_real_assets(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            table_dir = Path(temporary_directory)
            states = np.arange(162, dtype=np.uint8).reshape(3, 54)
            parents = np.array([[-1, -1], [0, 0], [1, 1]], dtype=np.int64)
            depths = np.array([0, 1, 2], dtype=np.uint8)
            index = {bytes(states[row]): row for row in range(3)}
            np.save(table_dir / "bfs_states.npy", states)
            np.save(table_dir / "bfs_parents.npy", parents)
            np.save(table_dir / "bfs_depth.npy", depths)
            with (table_dir / "bfs_index.pkl").open("wb") as handle:
                pickle.dump(index, handle)

            loaded = load_table(table_dir)
            np.testing.assert_array_equal(loaded[0], states)
            np.testing.assert_array_equal(loaded[1], parents)
            np.testing.assert_array_equal(loaded[2], depths)
            self.assertEqual(loaded[3], index)
            self.assertEqual(TABLE_ACTIONS, ALL_ACTIONS_19)
            self.assertEqual(reconstruct_path(2, parents), ["U", "U'"])


if __name__ == "__main__":
    unittest.main()
