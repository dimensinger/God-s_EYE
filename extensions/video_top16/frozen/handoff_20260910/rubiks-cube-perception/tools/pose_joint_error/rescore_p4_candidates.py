from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.top64_uniform_error.recall_v2.geometry_metric import (
    candidate_geometry_state, bottleneck_matching_distance,
)

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(x) for x in handle if x.strip()]


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def huber(z, delta=2.0):
    return 0.5*z*z if z <= delta else delta*(z-0.5*delta)


def conf_bin(x):
    if x < .5: return 0
    if x < .75: return 1
    return 2
def point_features(points):
    out = []
    pred_center = sum(p["kind"] == "center" for p in points)
    pred_vertex = sum(p["kind"] == "vertex" for p in points)
    coords = [np.asarray(p["xy_roi_norm"], float) for p in points]
    for i, p in enumerate(points):
        uv = coords[i]
        same = []; other = []
        for j, q in enumerate(points):
            if i == j: continue
            dist = float(np.linalg.norm(coords[j] - uv))
            (same if q["kind"] == p["kind"] else other).append((dist, coords[j]))
        other_coords = [x[1] for x in other]
        if other_coords:
            centroid = np.mean(np.vstack(other_coords), axis=0)
            rel = uv - centroid
            rel_dx, rel_dy = float(rel[0]), float(rel[1])
            rel_dist = float(np.linalg.norm(rel))
        else:
            rel_dx = rel_dy = rel_dist = None
        row = dict(p)
        row.update({
            "is_center": 1.0 if p["kind"] == "center" else 0.0,
            "u": float(uv[0]), "v": float(uv[1]),
            "u2": float(uv[0]**2), "uv": float(uv[0]*uv[1]), "v2": float(uv[1]**2),
            "nearest_same_norm": min([x[0] for x in same]) if same else None,
            "nearest_other_norm": min([x[0] for x in other]) if other else None,
            "same_neighbors_r025": sum(x[0] <= .25 for x in same),
            "other_neighbors_r025": sum(x[0] <= .25 for x in other),
            "rel_other_centroid_dx": rel_dx,
            "rel_other_centroid_dy": rel_dy,
            "rel_other_centroid_distance": rel_dist,
            "pred_center": pred_center, "pred_vertex": pred_vertex,
            "missing_nearest_same": 1.0 if not same else 0.0,
            "missing_nearest_other": 1.0 if not other else 0.0,
            "missing_other_centroid": 1.0 if not other_coords else 0.0,
        })
        out.append(row)
    return out
def credibility(points, model):
    if model is None:
        return [0.95] * len(points)
    values = []
    features = model["features"]
    for p in point_features(points):
        x = []
        for f in features:
            value = p.get(f)
            value = 0.0 if value is None else float(value)
            if f.startswith("missing_") or f == "is_center":
                x.append(value)
            else:
                x.append((value - float(model["mean"][f])) / float(model["std"][f]))
        logit = float(model["intercept"]) + float(np.dot(np.asarray(model["coef"]), np.asarray(x)))
        values.append(float(np.clip(sigmoid(logit), model["clip"][0], model["clip"][1])))
    return values


def covariance_full(point, scales, mode):
    if mode == "class_confidence":
        key = "%s/c%d" % (point["kind"], conf_bin(float(point["confidence"])))
        base = np.asarray(scales["class_confidence"][key]["covariance"], float)
    else:
        base = np.asarray(scales["class_only"][point["kind"]]["covariance"], float)
    sx = float(point["crop_side_x"]) / 320.0
    sy = float(point["crop_side_y"]) / 320.0
    S = np.diag([sx, sy])
    cov = S.dot(base).dot(S)
    cov = (cov + cov.T) / 2
    return cov + np.eye(2)*1e-9


def score_one_class(points, reliabilities, model_xy, scales, cov_mode, lam, kappa=8.0):
    n = len(points); m = len(model_xy)
    if not n:
        return 0.0, 0, 0, []
    matrix = np.full((n, m+n), 1e12, float)
    for i, (p, r) in enumerate(zip(points, reliabilities)):
        inv = np.linalg.inv(covariance_full(p, scales, cov_mode))
        obs = np.asarray(p["xy_full"], float)
        for j in range(m):
            e = obs - model_xy[j]
            mahal = math.sqrt(max(0.0, float(e.dot(inv).dot(e))))
            matrix[i,j] = huber(mahal, 2.0) - lam*math.log(r)
        matrix[i,m+i] = kappa - lam*math.log(1.0-r)
    rr, cc = linear_sum_assignment(matrix)
    total = float(matrix[rr,cc].sum())
    real = int(sum(c < m for c in cc))
    dummy = n-real
    assignment = [int(c) if c < m else None for c in cc]
    return total, real, dummy, assignment
def score_candidate(candidate, points, rel, K, scales, cov_mode, lam):
    state = candidate_geometry_state(candidate, K)
    if not state["valid"]:
        return None
    total = 0.0; real = 0; dummy = 0; by_kind = {}
    for kind, model_xy in (("center", state["centers_xy"]), ("vertex", state["corners_xy"])):
        idx = [i for i,p in enumerate(points) if p["kind"] == kind]
        ps = [points[i] for i in idx]; rs = [rel[i] for i in idx]
        cost, nr, nd, assignment = score_one_class(ps, rs, model_xy, scales, cov_mode, lam)
        total += cost; real += nr; dummy += nd
        by_kind[kind] = {"cost":cost,"real":nr,"dummy":nd,"assignment":assignment}
    return {"cost":total,"real_matches":real,"dummy_matches":dummy,
            "low_information":real == 0,"by_kind":by_kind}


def trace_candidates(trace_file):
    grouped = defaultdict(list)
    for row in read_jsonl(trace_file):
        if "candidate_id" not in row or not row.get("in_legal_pool", False):
            continue
        item = {
            "candidate_id": row["candidate_id"], "rvec": row["rvec"], "tvec": row["tvec"],
            "axis": "z", "theta1_deg": row["theta1_deg"], "theta2_deg": row["theta2_deg"],
            "source": row.get("source"), "old_point_cost": row.get("point_cost"),
            "old_support": row.get("support_total"), "old_rank": row.get("rank"),
        }
        grouped[row["frame_key"]].append(item)
    for key in grouped:
        unique = {}
        for c in grouped[key]:
            unique.setdefault(c["candidate_id"], c)
        grouped[key] = list(unique.values())
    return grouped
def geometry_duplicate(candidate, kept, K, tol=.5):
    state = candidate_geometry_state(candidate, K)
    if not state["valid"]: return True
    for other in kept:
        os = candidate_geometry_state(other, K)
        if not os["valid"]: continue
        if (bottleneck_matching_distance(state["corners_xy"], os["corners_xy"]) <= tol and
            bottleneck_matching_distance(state["centers_xy"], os["centers_xy"]) <= tol):
            return True
    return False


def roi_points(box):
    return list(box.get("points", {}).get("center", [])) + list(box.get("points", {}).get("vertex", []))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--observations", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--scale", required=True)
    ap.add_argument("--model")
    ap.add_argument("--cov-mode", choices=["class_only","class_confidence"], default="class_only")
    ap.add_argument("--lambda-value", type=float, required=True)
    ap.add_argument("--output", required=True)
    args=ap.parse_args()
    observations=read_jsonl(args.observations)
    traces=trace_candidates(Path(args.trace)/"S6_final_selection.jsonl")
    scales=json.loads(Path(args.scale).read_text(encoding="utf-8"))
    model=json.loads(Path(args.model).read_text(encoding="utf-8")) if args.model else None
    output=[]; pool_stats=[]
    for row in observations:
        boxes=row.get("observed_rois", [])
        if not boxes:
            output.append({"frame_key":row["frame_key"],"candidates":[],"status":"UNOBSERVED",
                           "empty_slots":16,"score_config":{}})
            pool_stats.append({"frame_key":row["frame_key"],"pool":0})
            continue
        all_scored=[]
        for ri, box in enumerate(boxes):
            trace_key=row["frame_key"] if len(boxes)==1 else row["frame_key"]+"::roi%d"%ri
            candidates=traces.get(trace_key,[])
            points=roi_points(box)
            rel=credibility(points,model)
            K=np.asarray(row["K"],float)
            for c in candidates:
                s=score_candidate(c,points,rel,K,scales,args.cov_mode,args.lambda_value)
                if s is None: continue
                item=dict(c); item["new_score"]=s["cost"]; item["real_matches"]=s["real_matches"]
                item["dummy_matches"]=s["dummy_matches"]; item["low_information"]=s["low_information"]
                item["roi_index"]=ri; item["score_detail"]=s
                all_scored.append(item)
        all_scored.sort(key=lambda c:(bool(c["low_information"]),float(c["new_score"]),
                                      -int(c["real_matches"]),str(c["candidate_id"])))
        selected=[]; K=np.asarray(row["K"],float)
        for c in all_scored:
            if geometry_duplicate(c,selected,K): continue
            selected.append(c)
            if len(selected)>=16: break
        candidates=[]
        for rank,c in enumerate(selected,1):
            candidates.append({
                "rank":rank,"candidate_id":c["candidate_id"],"rvec":c["rvec"],"tvec":c["tvec"],
                "axis":"z","theta1_deg":c["theta1_deg"],"theta2_deg":c["theta2_deg"],
                "source":c["source"],"observation_support":c["real_matches"],
                "point_cost":c["new_score"],"proposal_stage":c["source"],
                "function_evaluations":0,"dummy_matches":c["dummy_matches"],
                "roi_index":c["roi_index"],"old_rank":c.get("old_rank"),
            })
        output.append({"frame_key":row["frame_key"],"candidates":candidates,
                       "status":"OK" if candidates else "UNDERCONSTRAINED",
                       "empty_slots":16-len(candidates),
                       "score_config":{"lambda":args.lambda_value,"cov_mode":args.cov_mode,
                                       "credibility":None if model is None else model["arm"]}})
        pool_stats.append({"frame_key":row["frame_key"],"pool":len(all_scored),
                           "selected":len(candidates)})
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"predictions.jsonl",output)
    (out/"pool_stats.json").write_text(json.dumps(pool_stats,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(output),"mean_pool":float(np.mean([x["pool"] for x in pool_stats])),
                      "empty_slots":sum(x["empty_slots"] for x in output)}))


if __name__=="__main__": main()
