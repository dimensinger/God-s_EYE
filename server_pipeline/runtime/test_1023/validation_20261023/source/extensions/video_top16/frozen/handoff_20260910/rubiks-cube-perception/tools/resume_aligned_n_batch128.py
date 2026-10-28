#!/usr/bin/env python3
"""Resume the aligned YOLOv8n-P2 run with the measured batch-128 throughput setting."""
from pathlib import Path

from ultralytics import YOLO


RUN = Path("artifacts/aligned_roi_v1/training/n_full")
CHECKPOINT = RUN / "weights" / "last.pt"

if not CHECKPOINT.is_file():
    raise SystemExit(f"missing resume checkpoint: {CHECKPOINT}")

model = YOLO(str(CHECKPOINT))
model.train(
    resume=True,
    batch=128,
    device="0",
    workers=8,
    save_period=1,
    patience=20,
    val=True,
    plots=True,
)
