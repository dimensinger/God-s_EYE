"""在独立目录编译浏览器内核。需要 Zig 0.14.1 和 Python 3.9+。"""
import os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
exports='malloc free load_bank locate box_dynamics scout unpack_grid fit_clip orient_clip search_clip frame_match project_grid'.split()
exports.extend(('prepare_clip','smooth_clip','reconcile_clip'))
bld='--standard' not in sys.argv
if bld: exports.append('blind_search')
dest=Path('assets/compiled/engine.wasm' if bld else 'assets/compiled/base.wasm')
dest.parent.mkdir(exist_ok=True,parents=True)
zig=os.environ.get('ZIG',str(here/'toolchain/zig') if Path('toolchain/zig').exists() else 'zig')
os.environ['ZIG_GLOBAL_CACHE_DIR']=str(here/'toolchain/global')
os.environ['ZIG_LOCAL_CACHE_DIR']=str(here/'toolchain/cache')
cmd=[zig,'c++','-target','wasm32-wasi','-O3','-std=c++17','-DNDEBUG','-fno-exceptions','-fno-rtti','-I','src/engine/real',
'src/engine/blind.cpp' if bld else 'src/engine/engine.cpp',*['src/engine/real/'+f+'.cpp' for f in ['solver','adapt','locate','scout']],
'-msimd128','-mexec-model=reactor','-Wl,-z,stack-size=8388608','-Wl,--strip-all','-Wl,--export-memory',
*['-Wl,--export='+name for name in exports],'-o',str(dest)]
subprocess.run(cmd,check=True)
print(dest,dest.stat().st_size)
