import os,subprocess,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class PortableTests(unittest.TestCase):
    def test_deployed_paths_rebase_in_child_process(self):
        env=dict(os.environ,GODSEYE_PORTABLE_ROOT=str(ROOT),PYTHONPATH=str(ROOT/'deployment_overlay'))
        script="""import deployment,json
from pathlib import Path
root=Path(deployment.__file__).resolve().parents[1]
cfg=deployment.load_config()
for k in ['source_root','prior_runtime','packed','angular','shared','native_scanline','dependency_patch','top16_assets','seg_model','table_dir','cube_polish','locator','keypoints','search_config','color_model']:
    assert str(cfg[k]).startswith(str(root)+('/' if '/' in str(root) else '\\\\')), (k,cfg[k],root)
assert deployment.relocate('/home/galaxy/GodsEye/runtime_extra/keep')=='/home/galaxy/GodsEye/runtime_extra/keep'
print('All current deployment paths rebased to the repository runtime')
"""
        if sys.platform=='win32':self.skipTest('The isolated overlay is validated with the Linux server interpreter.')
        result=subprocess.run([sys.executable,'-c',script],env=env,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

if __name__=='__main__':unittest.main()
