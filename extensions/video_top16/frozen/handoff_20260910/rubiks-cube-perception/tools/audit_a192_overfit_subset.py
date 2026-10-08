#!/usr/bin/env python3
"""Report stride-2 target collisions in the deterministic A192 overfit subset."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_specialized_cube_frontend import PointDataset

root = Path("artifacts/locator_a192_v2/data/run001/points192")
data = PointDataset(root / "train.txt", root / "train_metadata.jsonl", False, 32)
rows = [(i, data[i][5], int(data[i][4])) for i in range(len(data)) if int(data[i][4])]
print({"images": len(data), "collisions": sum(row[2] for row in rows), "rows": rows})
