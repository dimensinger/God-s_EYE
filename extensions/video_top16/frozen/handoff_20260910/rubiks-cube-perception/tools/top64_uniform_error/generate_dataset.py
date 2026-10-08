from __future__ import annotations
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
from tools.a192_pose_iou_validation.error_bank import build_error_bank, audit_error_bank_replay
from tools.a192_pose_iou_validation.inject_errors import inject
from .contracts import CONDITIONS, SPLITS, append_jsonl, write_json
from .generator_adapter import generate_scene_unfiltered, scene_to_gt

ROOT = Path(__file__).resolve().parents[2]

def _disk(points, radius, rng):
    points=np.asarray(points,float).copy()
    if len(points):
        r=radius*np.sqrt(rng.random(len(points))); p=2*np.pi*rng.random(len(points))
        points += np.column_stack((r*np.cos(p),r*np.sin(p)))
    return points

def _opaque(seed, condition):
    return hashlib.sha256(f"top64-v1:{seed}:{condition}".encode()).hexdigest()[:24]

def _clean(scene):
    return scene.corners_xy[scene.gt_visible_corner_mask].copy(), scene.centers_xy[scene.gt_visible_center_mask].copy()

def make_condition(scene, condition, donors, seed, scene_index, noise_scale="roi_side", selection_mode=None):
    rng=np.random.default_rng(seed); v,c=_clean(scene); meta={"fn":0,"fp":0,"donors":[],"residuals":[],"noise_scale":noise_scale,"selection_mode":selection_mode}
    before_v,before_c=v.copy(),c.copy()
    if condition in ("D1","D3","D5"):
        radius={"D1":1.,"D3":3.,"D5":5.}[condition]; v=_disk(v,radius,rng); c=_disk(c,radius,rng)
    elif condition=="B5":
        shift=_disk(np.zeros((1,2)),5.,rng)[0]; v+=shift; c+=shift
    elif condition in ("E_loc","E_joint"):
        got=inject(scene,"C1_localization" if condition=="E_loc" else "C3_joint",donors,seed,noise_scale=noise_scale,selection_mode=selection_mode)
        v=np.asarray([p.xy for p in got.vertices],float).reshape(-1,2); c=np.asarray([p.xy for p in got.centers],float).reshape(-1,2)
        meta.update(fn=got.false_negative_count,fp=got.false_positive_count,donors=list(got.donor_ids),fallback=got.fallback_count)
    elif condition=="Count_stress":
        v=_disk(v,3.,rng); c=_disk(c,3.,rng); mode=scene_index%4
        if mode==0 and len(v): v=np.delete(v,rng.integers(len(v)),0); meta["fn"]+=1
        elif mode==1 and len(c): c=np.delete(c,rng.integers(len(c)),0); meta["fn"]+=1
        elif mode==2:
            lo=np.asarray(scene.cube_bbox[:2]); size=np.asarray(scene.cube_bbox[2:]); v=np.vstack((v,lo+rng.random(2)*size)); meta["fp"]+=1
        elif mode==3:
            lo=np.asarray(scene.cube_bbox[:2]); size=np.asarray(scene.cube_bbox[2:]); c=np.vstack((c,lo+rng.random(2)*size)); meta["fp"]+=1
    elif condition!="C0": raise ValueError(condition)
    # Empirical assignment residuals cannot be reconstructed by index after FN/FP.
    # E_loc keeps every GT point (C1 localization, no FN/FP), so its per-point
    # residuals are recoverable and are recorded here for inspection.  Note the
    # recorded values are NOT evidence about whether the A192 migration clips at
    # 5 px: the donor pool's largest normalized residual times the observed cube
    # side happens to keep every dev E_loc residual under 5 px (measured max
    # 4.55 px), so this split cannot exhibit a clip either way.  E_joint adds
    # FN/FP and cannot be indexed back, so it is left out of the summary.
    if condition != "E_joint":
        for x,y in ((before_v,v),(before_c,c)):
            if len(x)==len(y): meta["residuals"].extend(np.linalg.norm(y-x,axis=1).tolist())
    shuffle=np.random.default_rng(seed ^ 0x5A17)
    if len(v): v=v[shuffle.permutation(len(v))]
    if len(c): c=c[shuffle.permutation(len(c))]
    return v,c,meta

def boundary_records(K,size):
    base={"K":K,"image_size":size,"timestamp_s":None}
    cases=[([],[]),([],[[100,100]]),([[10,10]],[]),([[1,1]]*8,[[2,2]]*6),
      ([[float(i),float(i*i%97)] for i in range(40)],[[i,2*i] for i in range(40)]),
      ([[-100,-100],[5000,5000],[3,4],[8,9]],[[9000,-30]]),
      ([[30,40],[10,20],[50,60],[70,80]],[[25,25]]),
      ([[1e6,1e6],[-1e6,-1e6],[0,0],[10,10]],[[20,20]])]
    return [{**base,"frame_key":f"contract-{i:02d}","vertices_xy":v,"centers_xy":c} for i,(v,c) in enumerate(cases)]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--split",choices=SPLITS,required=True); ap.add_argument("--output",type=Path,required=True); args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    cfg=json.loads(args.config.read_text(encoding="utf-8")); count,base=SPLITS[args.split]
    if "split_counts" in cfg: count=int(cfg["split_counts"][args.split])
    args.output.mkdir(parents=True)
    rows=ROOT/"artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl"; manifest=ROOT/"external/evaluation_dev_full412/evaluation_manifest.jsonl"
    donors=build_error_bank(rows,manifest); replay=audit_error_bank_replay(donors,rows)
    # Freeze the empirical error bank: a deterministic digest over the built
    # donors plus the source file hashes pin the donor population so any silent
    # change to the A192 cache or manifest is detected on a rerun.
    bank_blob="".join(json.dumps(d.to_dict(),sort_keys=True,allow_nan=False)+"\n" for d in sorted(donors,key=lambda d:(d.sample_id,d.kind)))
    bank_digest=hashlib.sha256(bank_blob.encode("utf-8")).hexdigest()
    bank_sources={"rows_jsonl_sha256":hashlib.sha256(rows.read_bytes()).hexdigest(),"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}
    write_json(args.output/"config.json",cfg); write_json(args.output/"preflight.json",{"state":"RUNNING","split":args.split,"count":count,"python":sys.version,"platform":platform.platform(),"error_bank":replay,"error_bank_donor_count":len(donors),"error_bank_digest_sha256":bank_digest,"error_bank_source_sha256":bank_sources})
    registry=[]; all_res=[]; by_condition_res={}
    with (args.output/"observations.jsonl").open("x",encoding="utf-8") as obs, (args.output/"hidden_gt.jsonl").open("x",encoding="utf-8") as gt:
      for i in range(count):
        seed=base+i; scene,reg=generate_scene_unfiltered(i,seed,width=cfg["width"],height=cfg["height"]); registry.append({"scene":i,"seed":seed,**reg})
        scene_gt=scene_to_gt(scene)
        for ci,condition in enumerate(CONDITIONS):
          key=_opaque(seed,condition); v,c,meta=make_condition(scene,condition,donors,seed*1009+ci,i)
          record={"frame_key":key,"K":scene.K.tolist(),"image_size":[scene.width,scene.height],"vertices_xy":v.tolist(),"centers_xy":c.tolist(),"timestamp_s":None}
          hidden={"frame_key":key,"condition":condition,"scene":scene_gt,"error":meta}; append_jsonl(obs,record); append_jsonl(gt,hidden); all_res.extend(meta["residuals"]); by_condition_res.setdefault(condition,[]).extend(meta["residuals"])
        write_json(args.output/"status.json",{"state":"RUNNING","scenes":i+1,"rows":(i+1)*len(CONDITIONS)})
    with (args.output/"contract_boundaries.jsonl").open("x",encoding="utf-8") as stream:
      for record in boundary_records(scene.K.tolist(),[scene.width,scene.height]): append_jsonl(stream,record)
    write_json(args.output/"registry.json",registry)
    def _residual_summary(vals): return {"count":len(vals),"p50_p95_max":np.quantile(vals,[.5,.95,1]).tolist() if vals else []}
    write_json(args.output/"summary.json",{"scenes":count,"rows":count*len(CONDITIONS),"conditions":list(CONDITIONS),"residual_px":_residual_summary(all_res),"residual_px_by_condition":{c:_residual_summary(by_condition_res.get(c,[])) for c in CONDITIONS}})
    write_json(args.output/"status.json",{"state":"COMPLETE","scenes":count,"rows":count*len(CONDITIONS)})
    (args.output/"provenance.md").write_text("# Provenance\n\nColleague geometric generator is used through the production-coordinate and cubie-occlusion adapter. The external package is read-only and does not itself provide this entire evaluator. No RGB images are generated.\n",encoding="utf-8")

if __name__=="__main__": main()
