import csv
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "artifacts/062/output_diff500.csv"
with path.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
different = [r for r in rows if r["same_parent"] == "False"]
print("order changes:")
for r in different:
    print(r["frame_index"], r["min_score_gap"], r["max_pose_delta"])
threshold = 1e-8
near = [r for r in rows if float(r["min_score_gap"]) <= threshold]
print("gap <= 1e-8:", len(near), "including changes", sum(r in near for r in different))

import json
base = path.parent / "quality500_rows"
cross_parent_near = []
for i in range(500):
    candidates = json.loads((base / f"{i:04d}.json").read_text(encoding="utf-8"))["prediction"]["candidates"]
    for a, b in zip(candidates, candidates[1:]):
        if (a.get("parent_index") != b.get("parent_index") and
            abs(a["observation_cost"] - b["observation_cost"]) < 1e-12):
            cross_parent_near.append(i)
            break
print("adjacent different-parent near-ties:", len(cross_parent_near))
print("missed changed frames:", sorted(set(int(r["frame_index"]) for r in different)-set(cross_parent_near)))
example = json.loads((base / "0006.json").read_text(encoding="utf-8"))
print("judgment keys:", sorted(example["judgment"].keys()))
