"""Coordinate source split assignments across isolated account exports."""
import sys,json,runpy
from pathlib import Path
request=Path(sys.argv[1]);data=json.loads(request.read_text());root=Path(data['export_root']);root.mkdir(parents=True,exist_ok=True)
# A discarded frame stays in the recoverable review archive, never in training manifests.
for frame in data.get('review',{}).get('frames',[]):
    if frame.get('discarded'):
        frame.update(approved={k:False for k in ('bbox','points','mask','color')},poseConfirmed=False,colorReviewed=[],passedAt=None)
request.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

global_registry=Path(__file__).parent/'state'/('qa_source_splits.json' if data.get('qa_only') else 'source_splits.json');local=root/'source_splits.json'
if global_registry.exists():local.write_bytes(global_registry.read_bytes())
sys.path.insert(0,str(Path(data['root']).parent.parent))
try:runpy.run_path(str(Path(__file__).parent/'training_export.py'),run_name='__main__')
finally:
    if local.exists():
        temp=global_registry.with_suffix('.tmp');temp.write_bytes(local.read_bytes());temp.replace(global_registry)
