import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pathlib import Path
p=Path('/mnt/d/Projects/other/GodsEye/test_1023/validation_20261023/source/extensions/latest/tools/worker/worker.py')
s=Path('/mnt/d/Projects/other/GodsEye/test_1023/v3r2_20261024_13p24/executed_worker.py').read_text()
exec(compile(s,str(p),"exec"),dict(__name__="__main__",__file__=str(p)))
