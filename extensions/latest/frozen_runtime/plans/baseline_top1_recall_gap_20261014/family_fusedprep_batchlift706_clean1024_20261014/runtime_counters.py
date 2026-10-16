"""Bounded runtime counters; natural GC, no forced collections or warmup."""
from array import array
import gc,time
_CURRENT=None
class RuntimeCounters:
    def __init__(self,capacity=16384):
        global _CURRENT
        self.capacity=capacity;self.data=array('q',[0])*(capacity*7)
        self.used=0;self.overflow=0;self.frame=-1;self.phase=-1
        self.origin=time.perf_counter_ns();gc.callbacks.append(self.callback);_CURRENT=self
    def callback(self,event,info):
        i=self.used
        if i>=self.capacity:self.overflow+=1;return
        j=i*7;d=self.data
        d[j]=self.frame;d[j+1]=self.phase;d[j+2]=time.perf_counter_ns()-self.origin
        d[j+3]=0 if event=='start' else 1;d[j+4]=info.get('generation',-1)
        d[j+5]=info.get('collected',0);d[j+6]=info.get('uncollectable',0);self.used=i+1
    def begin(self,i):
        self.frame=i;self.phase=0
    def end(self):self.frame=-1;self.phase=-1
    def close(self):
        global _CURRENT
        gc.callbacks.remove(self.callback);_CURRENT=None
    def export(self):
        return dict(capacity=self.capacity,used=self.used,overflow=self.overflow,
          fields=['frame_index','phase','relative_ns','event_start0_stop1','generation','collected','uncollectable'],
          phase_names={-1:'outside_infer',0:'infer',10:'original_retrieval',11:'after_original_retrieval',20:'supplement_index',21:'supplement_scoring_fit',22:'supplement_lift',23:'supplement_output',30:'features_nn_refinement_output'},
          events=[list(self.data[i*7:i*7+7]) for i in range(self.used)],
          natural_gc=True,no_gc_collect=True,no_gc_disable=True)
def mark(phase):
    if _CURRENT is not None:_CURRENT.phase=phase
