"""Resumable v0.5.3 equivalence and query-cost experiment."""
from __future__ import annotations

import argparse
import ctypes
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .baseline import BASE,DATA,LIBRARY,Context,fixed_100,prepare_legacy_config,read_json,read_jsonl
from .lookup_v053 import ReverseLookupIndex,reference_coarse_pool,select_B_indexed

PROJECT=Path(__file__).resolve().parents[2]
OUT=PROJECT/'artifacts/v0.5.3/run001'


def process_memory_bytes():
    """Current and peak working set on Windows, including NumPy native memory."""
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),
                  ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                  ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                  ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                  ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    info=Counters();info.cb=ctypes.sizeof(info)
    get_process=ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype=ctypes.c_void_p
    get_memory=ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes=(ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong)
    get_memory.restype=ctypes.c_int
    if not get_memory(get_process(),ctypes.byref(info),info.cb):
        raise OSError('GetProcessMemoryInfo failed')
    return dict(working_set=int(info.WorkingSetSize),peak_working_set=int(info.PeakWorkingSetSize))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def selected_indices(mode):
    if mode=='small':return (0,17,121,180,403)
    if mode=='fixed100':return fixed_100()
    if mode=='full500':return tuple(range(500))
    raise ValueError(mode)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('small','fixed100','full500'),required=True)
    parser.add_argument('--selection',action='store_true',help='Also compare all 16 starts to frozen B rows')
    parser.add_argument('--cell-width',type=float,default=20./1920.)
    args=parser.parse_args()
    prepare_legacy_config()
    from tools.pose_speedup_v041.geometry import anchors,normalize_rays
    from tools.pose_speedup_v041.geometry import to_camera
    from tools.pose_speedup_v041.refine import input_points
    observations=read_jsonl(DATA/'observations.jsonl')
    if len(observations)!=500:raise RuntimeError('Expected frozen 500 observations')
    before_memory=process_memory_bytes()
    index=ReverseLookupIndex(LIBRARY,args.cell_width)
    write(OUT/'index_manifest.json',dict(index.manifest(),memory_before_bytes=before_memory,
                                         memory_after_bytes=process_memory_bytes()))
    group=OUT/args.mode
    group.mkdir(parents=True,exist_ok=True)
    indices=selected_indices(args.mode)
    write(group/'STATUS.json',dict(version='0.5.3',state='进行中',mode=args.mode,selection=args.selection,
                                   total=len(indices),library=str(LIBRARY),data=str(DATA),pid=os.getpid()))
    for count,i in enumerate(indices,1):
        target=group/f'{i:04d}.json'
        if target.exists():
            old=read_json(target)
            if old.get('selection_checked') or not args.selection:continue
        observation=observations[i]
        data,state=input_points(observation)
        if state in ('NO_ROI','UNSUPPORTED_ROI_COUNT','INVALID_ROI','NO_OBSERVATIONS'):
            row=dict(frame_index=i,frame_key=observation['frame_key'],state=state,
                     coarse_ids_equal=True,score_max_diff=0.,selection_checked=False)
            write(target,row);continue
        anchor=anchors(observation['observed_rois'][0]['roi'])[0]
        normalized=normalize_rays(data['xy'],anchor,data['K'])
        t=perf_counter();fast,stats=index.query(normalized,data['kind'],data['K'][0,0]);indexed_ms=(perf_counter()-t)*1000
        t=perf_counter();original=reference_coarse_pool(normalized,data['kind'],index.xy,index.mask,index.core,
                                                         data['K'][0,0]);reference_ms=(perf_counter()-t)*1000
        same_ids=[b[1] for b in fast]==[b[1] for b in original]
        worst_score=max((abs(a[0]-b[0]) for a,b in zip(fast,original)),default=0.)
        row=dict(frame_index=i,frame_key=observation['frame_key'],state=state,n_points=len(data['xy']),
                 indexed_ms=indexed_ms,reference_ms=reference_ms,coarse_ids_equal=same_ids,
                 score_max_diff=worst_score,first_mismatches=[(j,a[1],b[1]) for j,(a,b) in
                     enumerate(zip(fast,original)) if a[1]!=b[1]][:10],selection_checked=False,**stats)
        if same_ids and worst_score<=1e-8:
            frozen=read_json(BASE/'pose/B'/f'{i:04d}.json')
            ids=frozen['selection']['template_ids']
            replay=[to_camera(index.core[j],anchor,data['K']).tolist() for j in ids]
            row['downstream_replay_checked']=True
            row['replay_starts_max_abs_diff']=(float(np.max(np.abs(np.asarray(replay)-np.asarray(frozen['starts']))))
                                               if ids and len(ids)==len(frozen['starts']) else
                                               (0. if not ids and not frozen['starts'] else None))
            row['replay_start_count_equal']=len(ids)==len(frozen['starts'])
        else:row['downstream_replay_checked']=False
        if args.selection:
            t=perf_counter();starts,meta=select_B_indexed(observation,index);row['indexed_select_ms']=(perf_counter()-t)*1000
            frozen=read_json(BASE/'pose/B'/f'{i:04d}.json')
            row['selection_checked']=True
            row['selection_ids_equal']=meta['template_ids']==frozen['selection']['template_ids']
            row['starts_count_equal']=len(starts)==len(frozen['starts'])
            row['starts_max_abs_diff']=(float(np.max(np.abs(np.asarray(starts)-np.asarray(frozen['starts']))))
                                        if starts and row['starts_count_equal'] else
                                        (0. if row['starts_count_equal'] else None))
            row['selection_ids']=meta['template_ids']
        write(target,row)
        if count%10==0:print(args.mode,count,'/',len(indices),flush=True)
    rows=[read_json(group/f'{i:04d}.json') for i in indices if (group/f'{i:04d}.json').exists()]
    fields=['frame_index','state','n_points','coarse_ids_equal','score_max_diff','indexed_ms',
            'reference_ms','visited_entries','touched_templates','default_filled','exact_rescored',
            'selection_checked','selection_ids_equal','starts_max_abs_diff','indexed_select_ms',
            'downstream_replay_checked','replay_starts_max_abs_diff','replay_start_count_equal']
    with (group/'coarse_equivalence.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    with (group/'query_cost.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['frame_index','n_points','visited_entries','touched_templates',
              'default_filled','exact_rescored','indexed_ms','reference_ms'],extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    write(group/'STATUS.json',dict(version='0.5.3',state='完成对照' if len(rows)==len(indices) else '进行中',
             mode=args.mode,selection=args.selection,total=len(indices),completed=len(rows),
             coarse_equal=sum(bool(r['coarse_ids_equal']) for r in rows),
             selection_equal=sum(bool(r.get('selection_ids_equal')) for r in rows if r.get('selection_checked')),
             pid=None))

if __name__=='__main__':main()
