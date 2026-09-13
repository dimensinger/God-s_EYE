"""束搜索查找表的运行时加载边界。

该模块只负责 C6 表的持久化格式，不依赖 ``scripts/``。脚本目录可以
重写或归档，而不会破坏生产入口。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


DEFAULT_TABLE_DIR = Path(__file__).resolve().parents[2] / "models" / "bfs_tables"

# 表中 action code 的稳定顺序。修改顺序会使已有 parents 表失效。
TABLE_ACTIONS = [
    "U", "U'", "D", "D'", "R", "R'", "L", "L'",
    "F", "F'", "B", "B'", "M", "M'", "E", "E'", "S", "S'", None,
]


def load_table(
    data_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[bytes, int]]:
    """加载 C6 states、parents、depths 和 bytes→row 索引。"""
    table_dir = Path(data_dir) if data_dir is not None else DEFAULT_TABLE_DIR
    states = np.load(table_dir / "bfs_states.npy")
    parents = np.load(table_dir / "bfs_parents.npy")
    depths = np.load(table_dir / "bfs_depth.npy")
    with (table_dir / "bfs_index.pkl").open("rb") as handle:
        index = pickle.load(handle)
    return states, parents, depths, index


def reconstruct_path(idx: int, parents: np.ndarray, root_idx: int = 0) -> List[str]:
    """按持久化 action code 从 BFS parents 表重建 root→idx 路径。"""
    path: List[str] = []
    current = idx
    while current != root_idx:
        parent = int(parents[current, 0])
        action = int(parents[current, 1])
        if parent == -1:
            break
        path.append(str(TABLE_ACTIONS[action]))
        current = parent
    path.reverse()
    return path

