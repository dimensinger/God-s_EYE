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

    def test_production_entry_names_share_one_implementation(self):
        root = cli.REPO_ROOT
        for name in ('run.py', 'run_latest.py'):
            module = ast.parse((root/name).read_text())
            imports = [n for n in module.body if isinstance(n, ast.ImportFrom)]
            self.assertEqual([(n.module, [a.name for a in n.names]) for n in imports],
                             [('extensions.latest.cli', ['main'])])
        row = json.loads((cli.HERE/'asset_manifest.json').read_text())['repository_files'][0]
        self.assertEqual(row['sha256'], 'ac63e9fc86bd0e4e8b262c224315e03a49ca48b0bb104aff5a49ce79dc11f2f3')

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

    def test_bundled_color_model_identity(self):
        manifest = json.loads((cli.HERE/'asset_manifest.json').read_text())
        self.assertNotIn('models/color/small_color_cnn.onnx', [x['path'] for x in manifest['files']])
        rows = manifest['repository_files']
        self.assertEqual(len(rows), 1)
        self.assertEqual(cli.COLOR_MODEL, cli.REPO_ROOT/rows[0]['path'])
        self.assertEqual(cli.digest(cli.COLOR_MODEL), rows[0]['sha256'])
        self.assertEqual(cli.COLOR_MODEL.stat().st_size, rows[0]['bytes'])
        self.assertIn('color_model=str(COLOR_MODEL)', (cli.HERE/'cli.py').read_text())

    def test_repository_model_validation_ignores_old_external_color(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            here = root/'repo/extensions/latest'
            here.mkdir(parents=True)
            model = root/'repo/models/color/small_color_cnn.onnx'
            model.parent.mkdir(parents=True)
            model.write_bytes(b'new-model')
            old = root/'assets/models/color/small_color_cnn.onnx'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'old-model')
            manifest = dict(files=[], source_files=[], repository_files=[dict(
                path='models/color/small_color_cnn.onnx', bytes=9,
                sha256=hashlib.sha256(b'new-model').hexdigest())])
            (here/'asset_manifest.json').write_text(json.dumps(manifest))
            with patch.object(cli, 'HERE', here), patch.object(cli, 'REPO_ROOT', root/'repo'):
                cli.validate_assets(root/'assets')
                model.write_bytes(b'bad-model')
                with self.assertRaisesRegex(ValueError, 'Repository model differs'):
                    cli.validate_assets(root/'assets')
                model.unlink()
                with self.assertRaisesRegex(ValueError, 'Repository model differs'):
                    cli.validate_assets(root/'assets')

    def test_policy_lock(self):
        lock=json.loads((cli.HERE/'tools/POLICY_LOCK.json').read_text())
        self.assertEqual(lock['rule']['epsilon_roi_px'],5)
        for name,digest in lock['policy_source_files'].items():
            self.assertEqual(cli.digest(cli.HERE/'tools'/name),digest)


if __name__ == '__main__':
    unittest.main()
