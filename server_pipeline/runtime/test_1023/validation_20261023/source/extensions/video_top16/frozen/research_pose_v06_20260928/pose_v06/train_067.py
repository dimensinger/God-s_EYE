"""Fit the optional candidate-conditioned correction model on teacher states."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .dataset_067 import SPLITS, WORK, allowed_to_generate, write_json
from .model_067 import CandidateCorrection, CorrectionLimits


OUT = WORK / "artifacts" / "067"
SEED = 2026092871
EPOCHS = 50
PATIENCE = 10
BATCH = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-4


def load_split(split: str) -> tuple[torch.Tensor, ...]:
    folder = OUT / "teacher" / split
    files = sorted(folder.glob("chunk_*.npz"))
    expected = (int(SPLITS[split]["count"]) + 499) // 500
    if len(files) != expected:
        raise RuntimeError(f"Incomplete teacher set: {split}, {len(files)}/{expected} chunks")
    names = ("observed", "observed_mask", "projected", "projected_mask",
             "context", "target", "improved")
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            for name in names:
                arrays[name].append(data[name])
    return tuple(torch.from_numpy(np.concatenate(arrays[name], axis=0))
                 for name in names)


def take(data: tuple[torch.Tensor, ...], ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(item[ids] for item in data)


def batch_loss(model: CandidateCorrection, data: tuple[torch.Tensor, ...]) -> torch.Tensor:
    obs, obs_mask, pred, pred_mask, context, target, improved = data
    output = model(obs, obs_mask, pred, pred_mask, context)
    diff = torch.nn.functional.smooth_l1_loss(output, target, reduction="none", beta=.15)
    weights = torch.where(improved, 4., 1.).float()
    return (diff.mean(dim=1) * weights).mean()


@torch.no_grad()
def evaluate(model: CandidateCorrection, data: tuple[torch.Tensor, ...]) -> float:
    model.eval()
    total = 0.
    n = len(data[0])
    for start in range(0, n, BATCH):
        indices = torch.arange(start, min(start + BATCH, n))
        loss = batch_loss(model, take(data, indices))
        total += float(loss) * len(indices)
    return total / n


def train() -> None:
    allowed_to_generate()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(os.cpu_count() or 1, 8))
    training = load_split("train")
    validation = load_split("validation")
    model = CandidateCorrection()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    out = OUT / "model"
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": SEED, "epochs_max": EPOCHS, "early_stop_patience": PATIENCE,
              "batch_size": BATCH, "learning_rate": LR,
              "weight_decay": WEIGHT_DECAY,
              "positive_pair_weight": 4., "huber_beta": .15,
              "train_pairs": len(training[0]),
              "validation_pairs": len(validation[0]),
              "architecture_parameters": sum(p.numel() for p in model.parameters()),
              "correction_limits": asdict(CorrectionLimits()),
              "torch_version": torch.__version__, "training_device": "cpu",
              "online_inputs_use_gt": False}
    write_json(out / "config.json", config)
    best, stale = float("inf"), 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(training[0]))
        epoch_loss = 0.
        for begin in range(0, len(order), BATCH):
            ids = order[begin:begin + BATCH]
            loss = batch_loss(model, take(training, ids))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss) * len(ids)
        score = evaluate(model, validation)
        history.append({"epoch": epoch, "training_loss": epoch_loss / len(order),
                        "validation_loss": score,
                        "elapsed_s": time.perf_counter() - started})
        write_json(out / "history.json", history)
        print(json.dumps(history[-1]), flush=True)
        if score < best - 1e-5:
            best, stale = score, 0
            temp = out / "best.pt.tmp"
            torch.save({"model": model.state_dict(), "config": config,
                        "best_epoch": epoch, "best_validation_loss": best}, temp)
            temp.replace(out / "best.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    write_json(out / "summary.json",
               {"epochs_trained": len(history), "best_validation_loss": best,
                "best_epoch": min(history, key=lambda row: row["validation_loss"])["epoch"],
                "elapsed_s": time.perf_counter() - started,
                "train_pairs": len(training[0]),
                "validation_pairs": len(validation[0])})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    train()


if __name__ == "__main__":
    main()
