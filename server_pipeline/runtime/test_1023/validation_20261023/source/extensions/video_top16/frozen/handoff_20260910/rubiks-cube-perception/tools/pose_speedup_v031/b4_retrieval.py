"""Within the original nearest 32, rerank anonymous point sets by assignment."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from tools.pose_speedup_v03.l0_retrieval import Index, MAX, feature


def decode(vec):
    result={}
    offset=0
    for kind in ("vertex","center"):
        count=int(np.clip(np.rint(float(vec[offset])*MAX[kind]),0,MAX[kind]))
        offset+=1
        points=np.asarray(vec[offset:offset+2*MAX[kind]],float).reshape(MAX[kind],2)
        result[kind]=points[:count]
        offset+=2*MAX[kind]
    return result


def assignment_cost(a,b,unmatched_cost):
    a=np.asarray(a,float).reshape(-1,2);b=np.asarray(b,float).reshape(-1,2)
    n,m=len(a),len(b)
    if n+m==0:return 0.
    costs=np.zeros((n+m,n+m),float)
    if n and m:costs[:n,:m]=np.linalg.norm(a[:,None]-b[None,:],axis=2)
    costs[:n,m:]=unmatched_cost
    costs[n:,:m]=unmatched_cost
    rr,cc=linear_sum_assignment(costs)
    return float(costs[rr,cc].sum()/max(n,m,1))


class B4Index(Index):
    def __init__(self,path,unmatched_cost):
        super().__init__(path)
        if not np.isfinite(unmatched_cost) or not 0<unmatched_cost<.5:
            raise ValueError("Invalid fixed unmatched point cost")
        self.unmatched_cost=float(unmatched_cost)
        self.row_for_key={str(key):i for i,key in enumerate(self.keys)}
        self.last_trace=None

    def propose(self,record,top=4):
        if top!=4:raise ValueError("B4 fixes four starts")
        started=time.perf_counter()
        proposals=super().propose(record,top=32)
        lookup_ms=1000*(time.perf_counter()-started)
        query=feature(record)
        if query is None:
            self.last_trace=dict(nearest_count=0,selected=[],lookup_ms=lookup_ms,
                                 assignment_ms=0.,elapsed_ms=lookup_ms)
            return []
        points=decode(query)
        scored=[]
        for p in proposals:
            template=decode(self.features[self.row_for_key[p["source_key"]]])
            score=sum(assignment_cost(points[k],template[k],self.unmatched_cost)
                      for k in ("vertex","center"))
            scored.append((score,p["retrieval_distance"],p["source_key"],p))
        scored.sort(key=lambda x:(x[0],x[1],x[2]))
        selected=[x[3] for x in scored[:top]]
        elapsed=1000*(time.perf_counter()-started)
        self.last_trace=dict(nearest_count=len(proposals),
                             scores=[dict(source_key=x[2],set_cost=x[0],original_distance=x[1]) for x in scored],
                             selected=[x["source_key"] for x in selected],
                             unmatched_cost=self.unmatched_cost,
                             lookup_ms=lookup_ms,assignment_ms=elapsed-lookup_ms,elapsed_ms=elapsed)
        return selected
