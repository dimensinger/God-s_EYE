"""Short CPU timing sample; never saves model weights or trains the final run."""
from __future__ import annotations

import json
import os
from time import perf_counter

import numpy as np
import torch

from .dataset_067 import WORK, write_json
from .model_067 import CandidateCorrection
from .train_067 import BATCH, LR, WEIGHT_DECAY, batch_loss, load_split, take


def main() -> None:
    torch.set_num_threads(min(os.cpu_count() or 1, 8))
    torch.manual_seed(2026092871)
    started = perf_counter()
    training = load_split("train")
    validation = load_split("validation")
    loaded = perf_counter()
    model = CandidateCorrection()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    order = torch.randperm(len(training[0]))
    batch_seconds = []
    for begin in range(0, BATCH * 20, BATCH):
        tick = perf_counter()
        loss = batch_loss(model, take(training, order[begin:begin+BATCH]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_seconds.append(perf_counter() - tick)
    trained = perf_counter()
    with torch.no_grad():
        model.eval()
        for begin in range(0, len(validation[0]), BATCH):
            batch_loss(model, take(validation, torch.arange(
                begin, min(begin+BATCH, len(validation[0])))))
    finished = perf_counter()
    train_batches_per_epoch = (len(training[0]) + BATCH - 1) // BATCH
    estimate_epoch = (float(np.median(batch_seconds[3:])) *
                      train_batches_per_epoch + finished-trained)
    result = {
        "kind": "small_timing_sample_no_saved_weights",
        "train_pairs": len(training[0]),
        "validation_pairs": len(validation[0]),
        "batch_size": BATCH,
        "train_batches_per_epoch": train_batches_per_epoch,
        "sampled_train_batches": len(batch_seconds),
        "data_load_seconds": loaded-started,
        "train_batch_median_seconds_excluding_first_three":
            float(np.median(batch_seconds[3:])),
        "train_batch_p95_seconds_excluding_first_three":
            float(np.percentile(batch_seconds[3:], 95)),
        "validation_seconds": finished-trained,
        "estimated_epoch_seconds": estimate_epoch,
        "estimated_50_epochs_minutes": estimate_epoch*50/60,
        "estimated_20_epochs_minutes": estimate_epoch*20/60,
        "official_training_started": False,
        "weights_saved": False,
    }
    write_json(WORK / "artifacts" / "067" / "train_time_estimate.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
