"""L2 数据采集：全根 `align` 分布（存活 vs 浪费）+ 门控安全阈值扫描。

每个代数根算一次 Kabsch `align`（3D RMS 残差），然后无条件跑 16 组合后处理。
门控想丢高 align 根，但必须不丢"受保护根"（产 refine/local 种子 或 直通输出候选的 D4 项）。

本脚本对每帧：
  1. `_generate_initial(..., root_records=...)` 就地收集每个根 (subset,oi,ri,align)；
  2. 存活根 = 池里 item 的 source_key[1:4]；浪费根 = 全根 - 存活根；
  3. `_distinct(initial)[:refine_limit]` = refine 种子；`solve_observation` 输出候选（16 个）
     里用 candidate_id 映射回池 = 直通 D4 项；
  4. 受保护根 = 种子根 ∪ 直通根。其 align 上界 = 硬门控阈值的安全下界。

输出：全根/浪费根/存活根/受保护根 的 align 分布 + 阈值扫描表（每个 T 切多少根、误伤几个受保护根）。

用法：
    python -m tools.top64_uniform_error.l2_align_analysis \
        --input artifacts/.../observations_eloc.jsonl \
        --config artifacts/.../_l0_config.json --limit 16
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np

from .solver import solve_observation, _generate_initial, _distinct, canonical_points, WorkBudget
from .contracts import validate_observation


def _cid(q) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(q, float)).view(np.uint8)).hexdigest()[:16]


def _pct(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": len(a), "min": float(a.min()), "p25": float(np.percentile(a, 25)),
            "p50": float(np.percentile(a, 50)), "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    lines = [x for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit is not None:
        lines = lines[: args.limit]

    all_aligns: list[float] = []
    wasted_aligns: list[float] = []
    survived_aligns: list[float] = []
    protected_aligns: list[float] = []
    n_roots = 0
    n_wasted = 0

    for line in lines:
        record = json.loads(line)
        validate_observation(record)
        K = np.asarray(record["K"], float)
        vr = np.asarray(record["vertices_xy"], float).reshape(-1, 2)
        cr = np.asarray(record["centers_xy"], float).reshape(-1, 2)
        v, _ = canonical_points(vr)
        c, _ = canonical_points(cr)
        budget = WorkBudget(cfg["system_solve_limit"], cfg["raw_root_limit"],
                            cfg["refine_limit"], cfg["local_seed_limit"])
        root_records: list = []
        initial, diag = _generate_initial(v, c, K, budget, cfg.get("route_mode", "first"),
                                          root_records=root_records)

        surviving_root_ids = {tuple(item["source_key"][1:4]) for item in initial
                              if len(item["source_key"]) >= 4 and item["source_key"][0] == "d4"}
        for (s, o, r, a) in root_records:
            n_roots += 1
            all_aligns.append(a)
            if (s, o, r) in surviving_root_ids:
                survived_aligns.append(a)
            else:
                wasted_aligns.append(a)
                n_wasted += 1

        refine_seeds = _distinct(initial)[: cfg["refine_limit"]]
        seed_root_ids = {tuple(it["source_key"][1:4]) for it in refine_seeds
                         if len(it["source_key"]) >= 4 and it["source_key"][0] == "d4"}
        id2item = {_cid(it["q"]): it for it in initial}
        result = solve_observation(record, cfg)
        final_ids = [cand["candidate_id"] for cand in result["candidates"]]
        direct_root_ids = {tuple(id2item[cid]["source_key"][1:4]) for cid in final_ids
                           if cid in id2item and len(id2item[cid]["source_key"]) >= 4}
        protected_ids = seed_root_ids | direct_root_ids
        protected_aligns.extend(a for (s, o, r, a) in root_records if (s, o, r) in protected_ids)

    print("=== align distributions ===")
    print("ALL roots:      ", json.dumps(_pct(all_aligns)))
    print("survived roots: ", json.dumps(_pct(survived_aligns)))
    print("wasted roots:   ", json.dumps(_pct(wasted_aligns)))
    print("protected roots:", json.dumps(_pct(protected_aligns)))
    print(f"total roots={n_roots}  wasted={n_wasted}  waste_pct={100.0 * n_wasted / n_roots:.1f}%")
    max_protected = max(protected_aligns) if protected_aligns else float("nan")
    print(f"max protected align = {max_protected:.4f}  (hard-gate threshold must exceed this)")

    print("\n=== threshold scan ===")
    print(f"{'T':>8s} {'cut_roots':>10s} {'cut_pct':>8s} {'protected_cut':>14s}")
    for T in (0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.24, 2.5, 3.0, 4.0, 5.0):
        cut = sum(1 for a in all_aligns if a > T)
        prot_cut = sum(1 for a in protected_aligns if a > T)
        print(f"{T:8.2f} {cut:10d} {100.0 * cut / n_roots:7.1f}% {prot_cut:14d}")


if __name__ == "__main__":
    main()
