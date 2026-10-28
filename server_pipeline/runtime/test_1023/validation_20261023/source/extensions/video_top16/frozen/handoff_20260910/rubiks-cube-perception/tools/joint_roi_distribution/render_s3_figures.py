"""Render S3 figures from saved tables."""
from __future__ import print_function
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

def save(fig, base):
    fig.tight_layout()
    fig.savefig(str(base) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(base) + ".svg", bbox_inches="tight")
    plt.close(fig)
def plot_count_matrices(tables, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    specs = [
        ("calibration", "gt", axes[0,0]),
        ("calibration", "pred", axes[0,1]),
        ("development", "gt", axes[1,0]),
        ("development", "pred", axes[1,1]),
    ]
    maxv = 1
    matrices = {}
    for split, entity, ax in specs:
        path = tables / ("%s_count_matrix_%s.csv" % (entity, split))
        df = pd.read_csv(path, index_col=0)
        matrices[(split, entity)] = df
        maxv = max(maxv, int(df.values.max()))
    for split, entity, ax in specs:
        df = matrices[(split, entity)]
        im = ax.imshow(df.values, origin="lower", aspect="auto",
                       cmap="viridis", vmin=0, vmax=maxv)
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels([str(x) for x in df.columns])
        ax.set_yticks(range(len(df.index)))
        ax.set_yticklabels([str(x) for x in df.index])
        ax.set_xlabel("Vertex count")
        ax.set_ylabel("Center count")
        ax.set_title("%s | %s points" % (split, entity))
        for i in range(len(df.index)):
            for j in range(len(df.columns)):
                value = int(df.iloc[i,j])
                if value:
                    color = "white" if value > maxv*0.35 else "black"
                    ax.text(j, i, str(value), ha="center", va="center",
                            fontsize=6, color=color)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75)
    cbar.set_label("Instances")
    fig.suptitle("Figure 1. Point-count coverage", y=1.01)
    save(fig, out / "fig1_count_coverage")
