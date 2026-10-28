import os,json,time
os.environ['GODSEYE_DEVICE']='cpu'
import backend as B
import numpy as np
import exact_search
from gpu_search import install
cpu=exact_search.bounded_mismatches;install();gpu=exact_search.bounded_mismatches
rng=np.random.default_rng(42);states=np.stack([rng.permutation(54) for _ in range(65536)]).astype(np.uint8);turns=rng.integers(0,6,len(states),dtype=np.int64);rows=np.arange(len(states),dtype=np.int64);colors=np.repeat(np.arange(6,dtype=np.uint8),9);costs=np.minimum(np.arange(55),2)*.25+np.maximum(np.arange(55)-2,0);cases=[]
for alternatives in (1,4,24):
 counts=rng.integers(1,30,alternatives,dtype=np.int64);vis=np.zeros((alternatives,54),np.int64);targets=np.zeros((alternatives,54),np.uint8)
 for i,n in enumerate(counts):vis[i,:n]=rng.choice(54,n,replace=False);targets[i,:n]=rng.integers(0,6,n)
 for cap in (0.,5.,15.,50.,float('inf'),5.,0.):
  a=cpu(colors,states,rows,turns,vis,targets,counts,costs,1.25,1.,cap);b=gpu(colors,states,rows,turns,vis,targets,counts,costs,1.25,1.,cap)
  assert np.array_equal(a,b),(alternatives,cap,int(np.count_nonzero(a!=b)))
  cases.append(dict(alternatives=alternatives,cap=str(cap),rows=len(rows),identical=True))
B.write(B.P/'runtime/search_kernel_parity.json',cases);print('PASS',len(cases),'cases')
