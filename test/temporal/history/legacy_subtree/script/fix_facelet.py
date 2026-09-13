"""修改指定帧 pkl 中某个面元的颜色，并重绘展开图。

用法:
    python Vedio_beam_search/script/fix_facelet.py <frame_id> <index> [new_value]

    frame_id: 帧号 (如 844)
    index:    面元索引 0-53 (body-frame 几何序)
    new_value: 新颜色值 (0=W,1=Y,2=G,3=B,4=R,5=O,7=UNKNOWN), 默认 7

    python Vedio_beam_search/script/fix_facelet.py 844 32       # 设为 UNKNOWN
    python Vedio_beam_search/script/fix_facelet.py 844 32 0     # 设为 White
"""

import sys, pickle, numpy as np, cv2
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from beam_core.beam_search import (
    align_observed_to_standard, swap_d_rows, UNKNOWN,
    compute_visible_facelets, GEO_FACE_OF_CENTER, FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from core.utils import FACELET_TO_FACE, FACE_NORMALS, BASE_POSITIONS
from beam_core.visualizer import draw_unfolded_net

COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '·'}
PKL_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"


def load_observation(frame_id: int):
    """与 beam_search_hierarchical.py 一致的帧加载+对齐逻辑."""
    pkl_path = PKL_DIR / f"f{frame_id}_data.pkl"
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)
    colors = list(obs['colors_array'])
    rvec = obs.get('rvec')
    if rvec is not None:
        rvec = rvec.copy()

    geo_to_std = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    aligned = swap_d_rows(align_observed_to_standard(colors))
    target = np.array(aligned, dtype=np.uint8)

    if rvec is not None:
        rvec_ = rvec.reshape(3, 1).astype(np.float64)
        geo_visible = compute_visible_facelets(rvec_)
    else:
        geo_visible = [i for i, c in enumerate(colors) if c != UNKNOWN]

    if len(geo_to_std) < 2:
        visible = []
        for vi in geo_visible:
            geo_face = FACELET_TO_FACE[vi]
            local_i = vi - GEO_FACE_START[geo_face]
            std_face = geo_to_std.get(geo_face)
            if std_face is not None:
                visible.append(GEO_FACE_START[std_face] + local_i)
        if not visible:
            visible = [i for i, c in enumerate(target) if c != UNKNOWN]
    else:
        geo_n, std_n = [], []
        for geo_f, std_f in geo_to_std.items():
            geo_n.append(FACE_NORMALS[geo_f])
            std_n.append(FACE_NORMALS[std_f])
        A = np.array(geo_n).T
        B = np.array(std_n).T
        M = B @ A.T
        U, _, Vt = np.linalg.svd(M)
        R_kab = U @ Vt
        if np.linalg.det(R_kab) < 0:
            Vt[-1, :] *= -1
            R_kab = U @ Vt
        rotated = (R_kab @ BASE_POSITIONS.T).T
        visible = []
        for vi in geo_visible:
            pos_rotated = rotated[vi]
            dists = np.sum((BASE_POSITIONS - pos_rotated) ** 2, axis=1)
            visible.append(int(np.argmin(dists)))
        visible = sorted(set(visible))

    return target, visible


def fix_facelet(frame_id: int, index: int, new_value: int = 7):
    """修改 pkl 中指定面元颜色，保存并重绘展开图。

    Args:
        frame_id: 帧号
        index: 面元索引 (0-53, body-frame 几何序)
        new_value: 新颜色值 (0-5 或 7=UNKNOWN)
    """
    pkl_path = PKL_DIR / f"f{frame_id}_data.pkl"
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    colors = list(data['colors_array'])
    old = colors[index]
    colors[index] = new_value
    data['colors_array'] = np.array(colors, dtype=np.uint8)

    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)

    # 重绘展开图 (用 load_observation 的对齐逻辑)
    target, visible = load_observation(frame_id)
    n_known = int((target[visible] != UNKNOWN).sum())

    faces = {'U': (0, 9), 'R': (9, 18), 'F': (18, 27),
             'D': (27, 36), 'L': (36, 45), 'B': (45, 54)}
    print(f"f{frame_id} idx[{index}]: {COLOR_NAMES.get(old,'?')} → {COLOR_NAMES.get(new_value,'?')}")
    print(f"  可见: {len(visible)}, 已知: {n_known}")
    for fname, (s, e) in faces.items():
        sl = [COLOR_NAMES[c] for c in target[s:e]]
        known = sum(1 for c in target[s:e] if c != UNKNOWN)
        print(f"  {fname}: {' '.join(sl)}  ({known}/9)")

    img = draw_unfolded_net(
        target,
        title=f"f{frame_id} (idx{index}: {COLOR_NAMES.get(old,'?')}→{COLOR_NAMES.get(new_value,'?')})"
    )
    out_path = PKL_DIR / f"f{frame_id}_fixed.jpg"
    cv2.imwrite(str(out_path), img)
    print(f"  → {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    fid = int(sys.argv[1])
    idx = int(sys.argv[2])
    val = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    fix_facelet(fid, idx, val)
