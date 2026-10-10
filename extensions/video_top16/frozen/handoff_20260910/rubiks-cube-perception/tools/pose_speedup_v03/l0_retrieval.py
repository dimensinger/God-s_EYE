"""Small observation-only nearest-neighbor pose proposal pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .phase00 import ROOT, lines

RUN = ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase04/L0"
MAX = {"vertex": 10, "center": 6}


def primary(record):
    boxes = record.get("observed_rois", [])
    return boxes[0] if boxes else None


def feature(record):
    box = primary(record)
    if box is None:
        return None
    values = []
    for kind in ("vertex", "center"):
        points = np.asarray([p["xy_roi_norm"] for p in box["points"].get(kind, [])], float).reshape(-1, 2)
        points = points[np.isfinite(points).all(1)]
        points = points[np.lexsort((points[:, 1], points[:, 0]))][:MAX[kind]]
        values.append(min(len(points), MAX[kind]) / MAX[kind])
        pad = np.full((MAX[kind], 2), .5, float)
        pad[:len(points)] = points
        values.extend(pad.ravel().tolist())
    roi = np.asarray(box["roi"], float)
    shape = np.maximum(roi[2:]-roi[:2], 1.)
    values.append(float(np.log(shape[0]/shape[1])))
    return np.asarray(values, np.float32)


def gt_state(truth):
    scene = truth["scene"]
    return np.r_[np.asarray(scene["rvec_gt"], float).reshape(3),
                 np.asarray(scene["tvec_gt"], float).reshape(3),
                 np.radians([scene["theta1_deg"], scene["theta2_deg"]])]


def build_index(data: Path, output: Path):
    observations = list(lines(data / "observations.jsonl"))
    truths = {x["frame_key"]: x for x in lines(data / "hidden_gt.jsonl")}
    features, states, boxes, cameras, keys = [], [], [], [], []
    for record in observations:
        vec = feature(record)
        if vec is None or record["frame_key"] not in truths:
            continue
        state = gt_state(truths[record["frame_key"]])
        if not np.isfinite(state).all():
            continue
        features.append(vec)
        states.append(state)
        boxes.append(primary(record)["roi"])
        cameras.append(record["K"])
        keys.append(record["frame_key"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, features=np.asarray(features, np.float32),
                        states=np.asarray(states, np.float64),
                        boxes=np.asarray(boxes, np.float64),
                        cameras=np.asarray(cameras, np.float64),
                        keys=np.asarray(keys))
    return len(keys)


class Index:
    def __init__(self, path: Path):
        archive = np.load(path)
        self.features = archive["features"]
        self.states = archive["states"]
        self.boxes = archive["boxes"]
        self.cameras = archive["cameras"]
        self.keys = archive["keys"]
        self.weight = np.ones(self.features.shape[1], np.float32)
        self.weight[0] = 4.
        self.weight[1+2*MAX["vertex"]] = 4.
        self.weight[-1] = .4

    def propose(self, record, top=4):
        query = feature(record)
        if query is None:
            return []
        distance = np.sum((self.features-query)**2*self.weight, axis=1)
        choices = np.argsort(distance, kind="stable")[:top]
        roi = np.asarray(primary(record)["roi"], float)
        K = np.asarray(record["K"], float)
        out = []
        for rank, index in enumerate(choices, 1):
            q = self.states[index].copy()
            oldK = self.cameras[index]
            oldroi = self.boxes[index]
            ratio_x = (roi[2]-roi[0]) / max(oldroi[2]-oldroi[0], 1.)
            ratio_y = (roi[3]-roi[1]) / max(oldroi[3]-oldroi[1], 1.)
            ratio = float(np.sqrt(max(ratio_x*ratio_y, 1e-9)))
            q[5] *= (K[0, 0]/oldK[0, 0]) / ratio
            old_uv = np.asarray([oldK[0, 0]*self.states[index, 3]/self.states[index, 5]+oldK[0, 2],
                                 oldK[1, 1]*self.states[index, 4]/self.states[index, 5]+oldK[1, 2]])
            old_center = (oldroi[:2]+oldroi[2:])/2
            new_center = (roi[:2]+roi[2:])/2
            new_uv = new_center + (old_uv-old_center)*[ratio_x, ratio_y]
            q[3] = (new_uv[0]-K[0, 2])*q[5]/K[0, 0]
            q[4] = (new_uv[1]-K[1, 2])*q[5]/K[1, 1]
            identity = hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16]
            out.append(dict(rank=rank, candidate_id=identity,
                            rvec=q[:3].tolist(), tvec=q[3:6].tolist(), axis="z",
                            theta1_deg=float(np.degrees(q[6])),
                            theta2_deg=float(np.degrees(q[7])),
                            source="L0_retrieval", source_key=str(self.keys[index]),
                            retrieval_distance=float(distance[index])))
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    count = build_index(args.train, RUN / "index.npz")
    (RUN / "model.json").write_text(json.dumps(dict(type="nearest_observation_index",
        train=str(args.train), examples=count, output_proposals=4,
        input="ROI-normalized anonymous point coordinates, class and camera/ROI geometry",
        training_targets="simulated pose GT used only to build index",
        online_truth=False, independent_of_dev500=True), indent=2)+"\n")
    print(f"L0 index contains {count} examples", flush=True)


if __name__ == "__main__":
    main()
