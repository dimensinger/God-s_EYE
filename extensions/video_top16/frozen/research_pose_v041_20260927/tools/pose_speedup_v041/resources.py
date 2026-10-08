import ctypes
from .common import WORK
def memory():
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peak_ws','ws','peak_pool_paged','pool_paged','peak_pool_nonpaged','pool_nonpaged','page','peak_page')]
    value=Counters();value.cb=ctypes.sizeof(value)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    function=ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];function.restype=ctypes.c_int
    handle=ctypes.windll.kernel32.GetCurrentProcess()
    if not function(handle,ctypes.byref(value),value.cb):raise OSError('Unable to measure process memory')
    return dict(working_set_bytes=value.ws,peak_working_set_bytes=value.peak_ws)
def disk_bytes():return sum(p.stat().st_size for p in (WORK/'artifacts').rglob('*') if p.is_file())
