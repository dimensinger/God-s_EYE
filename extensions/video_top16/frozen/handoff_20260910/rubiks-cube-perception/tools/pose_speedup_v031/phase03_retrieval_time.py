"""Isolate proposal lookup cost from the pose refinement cost."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import time
import argparse
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID
from .phase01 import OUT as A0,write

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=("B2","B3"),default="B2")
    args=parser.parse_args()
    variant=args.variant
    records=list(lines(VALID/"observations.jsonl"))[:12]
    indexes={"A0":Index(A0/"index.npz"),variant:Index(RUN/"phase03"/variant/"index.npz")}
    for index in indexes.values():
        for record in records:index.propose(record,top=4)
    times={name:[] for name in indexes}
    for repeat in range(3):
        for i,record in enumerate(records):
            names=("A0",variant) if (repeat+i)%2==0 else (variant,"A0")
            for name in names:
                start=time.perf_counter();indexes[name].propose(record,top=4)
                times[name].append(1000*(time.perf_counter()-start))
    write(RUN/"phase03"/variant/"retrieval_only.json",{name:dict(
        p50_ms=float(np.percentile(values,50)),p95_ms=float(np.percentile(values,95)),
        max_ms=max(values),calls=len(values)) for name,values in times.items()})

if __name__=="__main__":main()
