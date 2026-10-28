"""Independent frame workers; ordered collection preserves the selected sequence."""
import os,uuid,atexit
def initialize(root,threads,prewarm=False):
 os.environ['GODSEYE_THREADS']=str(threads)
 import backend as B
 from pathlib import Path
 if prewarm:
  B.pose_request(None)
  if B.DEVICE=='cuda' and not os.environ.get('GODSEYE_COLOR_BROKER'):B.torch.empty(1,device='cuda')
 else:B.load_project(Path(root))
 B.torch.set_num_threads(threads);B.threadpool_limits(threads);B.cv2.setNumThreads(threads)
 def close():
  if B.POSE and B.POSE.poll() is None:
   B.POSE.stdin.write('{"command":"close"}\n');B.POSE.stdin.flush();B.POSE.wait(timeout=30)
 from multiprocessing.util import Finalize
 Finalize(None,close,exitpriority=10)
def process_frame(frame):
 import backend as B
 if not B.FRAMES:B.load_project(B.ROOT)
 job=uuid.uuid4().hex;B.JOBS[job]={}
 try:
  result=B.process(dict(frame=frame),job)
  return {'result':B.serializable(dict(result,candidates=[]))}
 except Exception as e:return {'error':str(e),'fatal':isinstance(e,(ImportError,FileNotFoundError,MemoryError))}
 finally:B.CURRENT_POSES.clear();B.JOBS.clear()

def ready():return os.getpid()

def calibration_query(record,k):
 import backend as B
 B.K=B.np.asarray(k)
 return B.pose_request(record)
