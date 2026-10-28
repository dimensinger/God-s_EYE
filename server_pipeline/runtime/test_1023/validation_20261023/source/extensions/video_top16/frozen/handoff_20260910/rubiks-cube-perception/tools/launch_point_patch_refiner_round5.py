"""One bounded new-phase patch training; preserves the completed legacy ledger."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve();source=args.source.resolve()
    phase=root/'point_patch_refiner_round5_phase.json'
    legacy=root/'training_ledger.json'
    preflight=json.loads((root/'preflight/point_patch_refiner_round5/run.json').read_text())
    if preflight['status']!='PREFLIGHT_PASS':raise ValueError('preflight required')
    if phase.exists():raise ValueError('One training only: round5 already registered')
    ledger=json.loads(legacy.read_text())
    if any(r.get('status') in ('RUNNING','STARTING') for r in ledger['runs']):
        raise ValueError('legacy training still active')
    dataset=root/'datasets/point_patch_refiner_round5/manifest.jsonl'
    if sha(dataset)!=preflight['manifest_sha256']:raise ValueError('manifest changed after preflight')
    for name,digest in preflight['code_sha256'].items():
        if sha(source/'training/point_patch_refiner'/name)!=digest:raise ValueError('code changed after preflight')
    output=root/'runs/point_patch_refiner_round5/tiny_actual_candidates'
    command=[sys.executable,'-u','-m','training.point_patch_refiner.train','--manifest',str(dataset),
             '--output',str(output),'--device','cuda:0','--epochs','30','--patience','8','--batch','128',
             '--workers','4','--threads','4','--max-seconds','1800','--execute']
    state=dict(schema='bounded-new-phase-training-v1',phase='round5_local_patch_refiner',
               authorization='2026-09-12 user: 设计的模型要兼顾推理速度；立刻开始并行尝试有希望的方向',
               phase_training_limit=1,phase_training_number=1,legacy_training_count=len(ledger['runs']),
               legacy_training_limit=ledger['full_training_limit'],legacy_ledger_sha256=sha(legacy),
               source_preflight=preflight,command=command,status='STARTING',started_unix=time.time(),
               cpu_gate='4-thread laptop batch16 network p95 < 2 ms verified before dispatch',
               inference_acceptance_device='local i5-13500H CPU, not server GPU',supervisor_pid=os.getpid())
    # Exclusive registration prevents duplicate launch even if a client retries.
    with phase.open('x',encoding='utf8') as f:json.dump(state,f,ensure_ascii=False,indent=2)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    log=root/'point_patch_refiner_round5_training.log'
    try:
        with log.open('w') as stream:
            proc=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state.update(status='RUNNING',training_pid=proc.pid)
            phase.write_text(json.dumps(state,ensure_ascii=False,indent=2))
            try:
                code=proc.wait(timeout=1860)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                raise TimeoutError('Supervisor 1860-second training limit')
        run=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else {}
        state.update(status='COMPLETE' if code==0 and run.get('status')=='COMPLETE' else 'FAILED',
                     returncode=code,result=run,finished_unix=time.time())
    except BaseException as error:
        state.update(status='FAILED',error=repr(error),finished_unix=time.time())
        raise
    finally:
        state['legacy_ledger_unchanged']=sha(legacy)==state['legacy_ledger_sha256']
        phase.write_text(json.dumps(state,ensure_ascii=False,indent=2))
    print(json.dumps(state,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
