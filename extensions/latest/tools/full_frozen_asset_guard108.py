from pathlib import Path
import hashlib,json,time,ast
PIN_SOURCE_SHA='4ea8113dfcb047448549ed17551018f07a4d3e095f4d4d94f659174ec9bf4cf3'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def validate(config):
 start=time.perf_counter()
 if 'private_assets' in config or config.get('asset_scope')!='complete_frozen_original':raise ValueError('Original complete assets required')
 source=Path(__file__).with_name('pc_guard_pins.py')
 if sha(source)!=PIN_SOURCE_SHA:raise ValueError('Trusted pinned source changed')
 tree=ast.parse(source.read_text());pins=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINS' for t in n.targets))
 root=Path(config['prior_runtime'])
 paths={'legacy/triangle_index.npz':root/'project/artifacts/learned_refinement_20261012/alignment_rescue_20261013/triangle_index.npz','slot_reference_members.npy':root/'project/artifacts/pose_family_v1/pointcloud_support_lookup/slot_reference_members.npy'}
 for name in pins:
  if name.startswith('packed/') or name.startswith('angular/'):
   key,rel=name.split('/',1);paths[name]=Path(config[key])/rel
 checks=[]
 for name,pin in pins.items():
  path=paths[name];actual=sha(path);size=path.stat().st_size;match=actual==pin['sha256'] and size==pin['bytes']
  checks.append(dict(asset=name,path=str(path),sha256=actual,bytes=size,match=match))
  if not match:raise ValueError('Original pinned asset changed: '+name)
 return dict(status='PASS',assets=checks,elapsed_seconds=time.perf_counter()-start,pin_source_sha256=PIN_SOURCE_SHA,pin_provenance='clean_full_frozen108 verified original-array receipt transcription; PC receipt files unavailable on this executor',manifest_self_attestation_used=False,no_models_initialized=True)
