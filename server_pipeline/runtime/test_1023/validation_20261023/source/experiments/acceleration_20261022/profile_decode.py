"""小样本拆分原始解码与原版 HLG 转换；不改变输出像素。"""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.shared.video_reader import VideoReader

reader = VideoReader('test_Vedio/yyf7.5.MOV')
rows = []
for i in range(20):
    t = time.perf_counter()
    frame = next(reader._decoder)
    decoded = time.perf_counter()-t
    t = time.perf_counter()
    image = reader._display_frame(frame)
    converted = time.perf_counter()-t
    rows.append(dict(frame=i, raw_decode_seconds=decoded, conversion_rotation_seconds=converted))
reader.release()
result = dict(scope='First 20 frames, first 4 excluded from means; standalone serial microbenchmark, not full pipeline',
              hlg=reader.needs_conversion, rows=rows,
              warm_mean_seconds={k:sum(r[k] for r in rows[4:])/16 for k in rows[0] if k != 'frame'})
Path('experiments/acceleration_20261022/decode_profile.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result['warm_mean_seconds']))
