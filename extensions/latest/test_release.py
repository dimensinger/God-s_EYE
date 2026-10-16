"""轻量回归；完整视频验收另外执行。"""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from extensions.latest import cli


class ReleaseTests(unittest.TestCase):
    def test_help_without_models(self):
        result = subprocess.run([sys.executable, str(cli.HERE.parents[1]/'run_latest.py'), '--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--scramble',result.stdout)

    def test_missing_assets_stops(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError,'No baseline fallback'):
                cli.validate_assets(Path(d))

    def test_source_identity(self):
        manifest = json.loads((cli.HERE/'asset_manifest.json').read_text())
        for row in manifest['source_files']:
            self.assertEqual(cli.digest(cli.HERE/row['path']),row['sha256'],row['path'])

    def test_python_portability_and_syntax(self):
        for path in cli.HERE.rglob('*.py'):
            text=path.read_text(); ast.parse(text,filename=str(path))
            if path.name == 'test_release.py': continue
            self.assertNotIn('/workspace/',text,str(path))
            self.assertNotIn('/tmp/',text,str(path))

    def test_search_defaults_no_reference(self):
        config=json.loads((cli.HERE/'search_defaults.json').read_text())
        self.assertEqual((config['beam_width'],config['max_depth']),(512,3))
        self.assertNotIn('initial_scramble',config)
        self.assertNotIn('reference',config)

    def test_no_shipped_symlinks_or_arrays(self):
        for path in cli.HERE.rglob('*'):
            self.assertFalse(path.is_symlink(),str(path))
            self.assertNotIn(path.suffix,('.pt','.npy','.npz','.so','.MOV'))

    def test_policy_lock(self):
        lock=json.loads((cli.HERE/'tools/POLICY_LOCK.json').read_text())
        self.assertEqual(lock['rule']['epsilon_roi_px'],5)
        for name,digest in lock['policy_source_files'].items():
            self.assertEqual(cli.digest(cli.HERE/'tools'/name),digest)


if __name__ == '__main__':
    unittest.main()
