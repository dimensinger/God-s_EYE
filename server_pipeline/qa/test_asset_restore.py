import hashlib,io,tarfile,tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fetch_assets import restore_bundle

class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.archive=self.root/'a.tar.gz';self.output=self.root/'install'
    def tearDown(self):self.temp.cleanup()
    def make(self,name='runtime/model.bin',value=b'fixture'):
        with tarfile.open(self.archive,'w:gz') as t:
            m=tarfile.TarInfo(name);m.size=len(value);t.addfile(m,io.BytesIO(value))
        return {name:dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest(),mode=0o644)}
    def test_restores_verified_asset(self):
        rows=self.make();restore_bundle(self.archive,self.output,rows);self.assertEqual((self.output/'runtime/model.bin').read_bytes(),b'fixture')
    def test_refuses_traversal(self):
        rows=self.make('../outside.bin')
        with self.assertRaises(ValueError):restore_bundle(self.archive,self.output,rows)
        self.assertFalse((self.root/'outside.bin').exists())
    def test_preserves_existing_different_asset(self):
        rows=self.make();p=self.output/'runtime/model.bin';p.parent.mkdir(parents=True);p.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):restore_bundle(self.archive,self.output,rows)
        self.assertEqual(p.read_bytes(),b'keep')
    def test_rejects_wrong_content_without_installing_it(self):
        rows=self.make();rows['runtime/model.bin']['sha256']='0'*64
        with self.assertRaises(ValueError):restore_bundle(self.archive,self.output,rows)
        self.assertFalse((self.output/'runtime/model.bin').exists())

if __name__=='__main__':unittest.main()
