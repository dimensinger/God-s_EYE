"""Complete the already-generated verification archive without rerunning inference."""
from pathlib import Path
import json,shutil,zipfile
P=Path(__file__).parent;job=P/'runtime/jobs/158f36b0480945bcb6cda636040a4945';report=json.loads((job/'progress.json').read_text());out=Path(report['directory'].replace('D:/','/mnt/d/'));root=P/'projects/afe13p24_20261026';review=json.loads((out/'review/snapshot.json').read_text())
for name in ('samples.json','selection.json','afe.jsonl','camera_estimate.json','timings.json'):shutil.copyfile(root/name,out/'review'/name)
for f in review['frames']:
 src=root/f"frames/{f['id']}";dst=out/f"review/{f['id']}"
 for name in ('automatic.json','original_mask.png'):shutil.copyfile(src/name,dst/name)
 if f.get('actualResult'):
  derived=src/'revisions'/f['actualResult']['job']
  for name in ('pose.json','response.json'):shutil.copyfile(derived/name,dst/name)
  shutil.copyfile(derived/'color.json',dst/'predicted_color.json')
target=out.with_suffix('.zip');temp=target.with_suffix('.zip.tmp')
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for f in out.rglob('*'):
  if f.is_file():z.write(f,str(f.relative_to(out)))
temp.replace(target)
print(json.dumps(dict(frames=len(review['frames']),pose_files=len(list((out/'review').glob('*/pose.json'))),zip_bytes=target.stat().st_size)))
