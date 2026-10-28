"""从已有 PKL 重建诊断图 (不重跑 C+D)。

用途: 改动 A/B 后, 用新 PKL 重新生成诊断图, 判断颜色识别效果与坏帧剔除。
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import pickle
import cv2

from core.utils.cube_model import camera_matrix
from run import _draw_pkl_diagnostic


def main():
    video_path = _ROOT / "Vedio" / "test_Vedio" / "单手.MOV"
    pkl_dir = _ROOT / "output" / "onehand"
    diag_dir = pkl_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path), cv2.CAP_AVFOUNDATION)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K = camera_matrix(W, H, 13.0, 24.0)

    pkls = sorted(pkl_dir.glob("f*_data.pkl"),
                  key=lambda p: int(p.stem[1:].split("_")[0]))
    print(f"重建 {len(pkls)} 帧诊断图 (K from {W}x{H})")

    for p in pkls:
        fid = int(p.stem[1:].split("_")[0])
        with open(p, "rb") as f:
            data = pickle.load(f)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, frame = cap.read()
        if not ok:
            print(f"  f{fid}: 读帧失败, 跳过")
            continue
        _draw_pkl_diagnostic(fid, data, frame, K, diag_dir)
        print(f"  f{fid}: ok")

    cap.release()
    print(f"完成 -> {diag_dir}")


if __name__ == "__main__":
    main()
