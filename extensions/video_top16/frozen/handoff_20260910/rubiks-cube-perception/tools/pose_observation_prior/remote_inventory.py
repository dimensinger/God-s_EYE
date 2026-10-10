"""Run on workstation_2 to close the 3059/3194/3195 inventory."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/AI_code/GodsEye_v1")
DATA = ROOT / "artifacts/a192_accuracy_speed_kptr1/r320_h11_p95_50ms_20260919_run001/data320"


def label_path(image: Path) -> Path:
    return Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt")


rows = []
for name in ("train_metadata.jsonl", "val_metadata.jsonl"):
    rows.extend(json.loads(line) for line in (DATA / name).open(encoding="utf-8") if line.strip())
real = [row for row in rows if "/real_" in row["source_image"]]
counts = Counter(row["source_image"] for row in real)
sources = sorted(counts)
bboxes = {}
missing = []
for source in sources:
    path = label_path(Path(source))
    if not path.is_file():
        missing.append(str(path))
        bboxes[source] = 0
        continue
    bboxes[source] = sum(1 for line in path.read_text().splitlines() if line.strip() and int(float(line.split()[0])) == 0)

print(json.dumps({
    "real_roi_rows": len(real),
    "unique_real_sources": len(sources),
    "annotated_cube_boxes": sum(bboxes.values()),
    "duplicate_roi_sources": [{"source": source, "roi_rows": count, "cube_boxes": bboxes[source]}
                              for source, count in counts.items() if count > 1],
    "roi_minus_bbox_by_source": [{"source": source, "roi_rows": counts[source], "cube_boxes": bboxes[source]}
                                 for source in sources if counts[source] != bboxes[source]],
    "missing_label_files": missing,
}, ensure_ascii=False, indent=2))
