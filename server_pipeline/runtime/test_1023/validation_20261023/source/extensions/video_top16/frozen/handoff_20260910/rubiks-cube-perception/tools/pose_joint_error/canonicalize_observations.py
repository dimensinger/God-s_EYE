from __future__ import annotations
import argparse, json
from pathlib import Path


def key(p):
    xy = p.get("xy_full", [0.0, 0.0])
    return (float(xy[0]), float(xy[1]), float(p.get("confidence", 0.0)))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--output",required=True)
    a=ap.parse_args(); out=[]
    for line in Path(a.input).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        for box in r.get("observed_rois", []):
            for kind in ("center","vertex"):
                box["points"][kind]=sorted(box.get("points",{}).get(kind,[]),key=key)
        centers=sorted(r.get("center_observations",[]),key=key)
        vertices=sorted(r.get("vertex_observations",[]),key=key)
        r["center_observations"]=centers; r["vertex_observations"]=vertices
        r["centers_xy"]=[p["xy_full"] for p in centers]
        r["vertices_xy"]=[p["xy_full"] for p in vertices]
        out.append(r)
    p=Path(a.output); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8",newline="\n") as f:
        for r in out:f.write(json.dumps(r,allow_nan=False)+"\n")
    print(json.dumps({"rows":len(out)}))


if __name__=="__main__": main()
