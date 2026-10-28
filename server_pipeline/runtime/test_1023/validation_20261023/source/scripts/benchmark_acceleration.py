"""严格验收后记录交替完整运行的墙钟、进程 RSS 和排队时间。"""
import argparse, hashlib, json, os, platform, statistics, subprocess, sys, time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.yyf_acceptance import compare,snapshot,readlines,check_seal

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['grid','validate','bench'],required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--capacity',type=int,default=8);p.add_argument('--execution',default='pipeline');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base=ROOT/'test/latest_integration/yyf_frozen';check_seal(base);expected=json.loads((base/'expected.json').read_text());hashes=json.loads((base/'bgr.json').read_text());source=json.loads((base/'input.json').read_text())
    video=ROOT/source['video'];assert hashlib.sha256(video.read_bytes()).hexdigest()==source['video_sha256']
    if a.mode=='grid':jobs=[('pipeline','reference',n,q) for n in (1,2,4) for q in (4,8)]
    elif a.mode=='validate':jobs=[(a.execution,'reference',a.threads,a.capacity)]
    else:
        variants=[('serial','reference',4,8),('pipeline','reference',a.threads,a.capacity),('pipeline','lut',a.threads,a.capacity)]
        jobs=[variants[(round_id+j)%3] for round_id in range(3) for j in range(3)]
    report=dict(platform=platform.platform(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),memory_bytes=psutil.virtual_memory().total,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),scope='Fresh command, includes validation/build/load; OS file cache uncontrolled; aggregate process RSS may double count shared pages',runs=[])
    for i,(execution,conversion,n,q) in enumerate(jobs):
        dest=a.output/f'run_{i+1}_{execution}_{conversion}_t{n}_q{q}'
        command=[sys.executable,'run.py',str(video),'--assets','output/latest_original_assets_20261021','--pose-python',str(ROOT/'.venv-latest-mac-pose/bin/python'),'--scramble',source['scramble'],'--output',str(dest.resolve()),'--execution',execution,'--queue-capacity',str(q),'--threads',str(n)]
        if conversion!='reference':command+=['--color-conversion',conversion]
        load_start=os.getloadavg();start=time.perf_counter();peak=0;peaks={}
        with (a.output/f'run_{i+1}.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            parent=psutil.Process(proc.pid)
            while proc.poll() is None:
                total=0
                try:processes=[parent]+parent.children(recursive=True)
                except psutil.Error:processes=[]
                for child in processes:
                    try:rss=child.memory_info().rss;total+=rss;peaks[str(child.pid)]=max(peaks.get(str(child.pid),0),rss)
                    except psutil.Error:pass
                peak=max(peak,total);time.sleep(.2)
        row=dict(load_average_start=load_start,load_average_end=os.getloadavg(),execution=execution,conversion=conversion,threads=n,capacity=q,output=str(dest),exit_code=proc.returncode,wall_seconds=time.perf_counter()-start,peak_aggregate_rss=peak,peak_rss_by_pid=peaks)
        try:
            if proc.returncode:raise RuntimeError('Process failed; inspect log')
            compare(expected,snapshot(dest));compare(hashes,[r['bgr_sha256'] for r in readlines(dest/'frame_timings.jsonl')])
            row.update(correct=True,timing=json.loads((dest/'timing_summary.json').read_text()),input_fps=527/row['wall_seconds'])
        except Exception as e:row.update(correct=False,error=str(e))
        report['runs'].append(row);(a.output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k not in ('timing','peak_rss_by_pid')}),flush=True)
        if not row['correct'] and a.mode!='grid':return 1
    return 0 if all(r['correct'] for r in report['runs']) else 1
if __name__=='__main__':raise SystemExit(main())
