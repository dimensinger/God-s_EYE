"""Detached supervisor for one CPU-gated context/local experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--source',type=Path,required=True)
    args=ap.parse_args();b=args.root.resolve();source=args.source.resolve()
    phase=b/'context_point_refiner_round6_phase.json'
    if phase.exists():raise ValueError('single round6 training already registered')
    previous=b/'point_patch_refiner_round5_phase.json';legacy=b/'training_ledger.json'
    if json.loads(previous.read_text())['status']!='COMPLETE':raise ValueError('prior phase not complete')
    ledger=json.loads(legacy.read_text())
    if any(r.get('status') in ('STARTING','RUNNING') for r in ledger['runs']):raise ValueError('legacy run active')
    preflight=json.loads((b/'preflight/context_point_refiner_round6/run.json').read_text())
    if preflight['status']!='PREFLIGHT_PASS':raise ValueError('preflight required')
    gate=json.loads((source/'cpu_gate.json').read_text())
    if not gate.get('root_verified_full_frame_p95_under_10ms'):raise ValueError('laptop complete added path must pass before training')
    manifest=b/'datasets/context_point_refiner_round6/manifest.jsonl'
    if sha(manifest)!=preflight['manifest_sha256']:raise ValueError('data changed after preflight')
    for name,digest in preflight['code_sha256'].items():
        if sha(source/'training/context_point_refiner_round6'/name)!=digest:raise ValueError('code changed after preflight')
    output=b/'runs/context_point_refiner_round6/context_local_actual_and_shifted'
    command=[sys.executable,'-u','-m','training.context_point_refiner_round6.train','--manifest',str(manifest),'--output',str(output),
             '--device','cuda:0','--epochs','40','--patience','10','--batch','128','--workers','4','--threads','4','--max-seconds','1800','--execute']
    state=dict(schema='context-round6-training-phase-v1',authorization='User explicitly requested immediate validation after accepting total added p95 below10ms',
               phase_training_limit=1,phase_training_number=1,prior_full_training_count=len(ledger['runs']),prior_patch_training_count=1,
               legacy_sha256=sha(legacy),previous_phase_sha256=sha(previous),source_preflight=preflight,cpu_gate=gate,
               status='STARTING',started_unix=time.time(),supervisor_pid=os.getpid(),command=command)
    with phase.open('x') as stream:json.dump(state,stream,indent=2)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    try:
        with (b/'context_point_refiner_round6_training.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state.update(status='RUNNING',training_pid=proc.pid);phase.write_text(json.dumps(state,indent=2))
            try:code=proc.wait(timeout=1860)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                raise TimeoutError('bounded supervisor time limit')
        result=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else {}
        state.update(status='COMPLETE' if code==0 and result.get('status')=='COMPLETE' else 'FAILED',returncode=code,result=result)
    except BaseException as error:
        state.update(status='FAILED',error=repr(error));raise
    finally:
        state.update(finished_unix=time.time(),legacy_unchanged=sha(legacy)==state['legacy_sha256'],previous_phase_unchanged=sha(previous)==state['previous_phase_sha256'])
        phase.write_text(json.dumps(state,indent=2))
    print(json.dumps(state),flush=True)

if __name__=='__main__':main()
