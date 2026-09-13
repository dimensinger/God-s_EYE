"""Extract facelet RGB for specified frames/facelets, matching run.py pipeline.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test_Vedio/extract_facelet_rgb.py
"""
import os, sys
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception")

import cv2
import pickle
import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from core.pipeline.observation import FrameObservation
from core.shared import (
    VideoReader, refine_cube_mask, compute_unreliable_layers,
    model_edges_3d, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, visible_faces, camera_matrix,
)
from core.shared.cube_model import FACELET_TO_FACE
from core.module_a_detection.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
from core.temporal.beam_core.visualizer import draw_unfolded_net, COLOR_BGR
from core.temporal.beam_core.beam_search import align_observed_to_standard, swap_d_rows

# ── Paths ──
video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
# K from actual video resolution (same as _video_K)
_cap = VideoReader(video_path)
_W = int(_cap.get(3)); _H = int(_cap.get(4))
_cap.release()
K = camera_matrix(_W, _H, focal_mm=13.0, sensor_h_mm=24.0)
print(f"Video: {_W}x{_H}, K: fx={K[0,0]:.0f}")
MAHAL_PATH = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/test/module_d_state/development/color_analysis/mahal_params.json"
KP_MODEL = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/keypoint_detection/keydetection.pt"
SEG_MODEL = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/segmentation/seg_best.pt"
OUT_DIR = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/test_Vedio"

QUERIES = [
    (568, []),
]

# ── Init models (same as run.py step_preprocess) ──
detector = YOLODetector(KP_MODEL, conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(SEG_MODEL, conf_threshold=0.1, device="mps")
synthesizer = BitboardSynthesizer(K, color_stats_path=MAHAL_PATH)

# ── Pipeline (aligned with _process_batch + _process_cd) ──

def run_pipeline(frame_id, img_bgr):
    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # A+B: use wrappers (same as _process_batch)
    detector.process_batch([obs])
    if obs.cube_bbox is None:
        print("  No cube!"); return None
    xb, yb, wb, hb = obs.cube_bbox
    if min(wb, hb) < 10:
        print("  Bbox too small!"); return None

    segmenter.process_batch([obs])
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                     corners_2d=obs.corners_2d)

    # C+D (same as _process_cd)
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        None, None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=MAHAL_PATH,
        w_center=1.0, w_corner=1.0, max_nfev=80,
        parallel_axes=False, verbose=True,
        cube_mask=obs.cube_mask,
    )
    if sol['rvec'] is None:
        print("  Pose fail!"); return None
    obs.rvec = sol['rvec']; obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']
    obs.unreliable_layers = compute_unreliable_layers(
        obs.axis, obs.rvec, obs.tvec, K, obs.corners_2d)

    try:
        synthesizer.process(obs)
    except Exception:
        print("  Bitboard fail!"); return None

    # ── C/D 中心颜色一致性检查 (匹配 run.py _process_cd) ──
    from core.module_c_pose.geometry_pnp_color import (
        _PHYS_ID_TO_CENTER_IDX, _PHYS_ID_TO_COLOR_ID, _COLOR_ID_TO_PHYSICAL,
        _PHYS_ID_TO_FACE, _load_mahal_params, _mahal_distance,
    )
    centers_dict = sol.get('centers_dict', {})
    center_details = sol.get('center_details', {})
    if centers_dict:
        new_centers_dict = {}
        c_trusted = []
        d_trusted = []
        for phys_id, pt in centers_dict.items():
            center_idx = _PHYS_ID_TO_CENTER_IDX[phys_id]
            d_color = obs.colors_array[center_idx]
            if d_color != 7:
                d_phys_id = _COLOR_ID_TO_PHYSICAL[d_color]
                if d_phys_id == phys_id:
                    new_centers_dict[phys_id] = pt.copy()
                else:
                    detail = center_details.get(phys_id, {})
                    if detail.get('in_r90', False):
                        new_centers_dict[phys_id] = pt.copy()
                        c_color = _PHYS_ID_TO_COLOR_ID[phys_id]
                        obs.colors_array[center_idx] = c_color
                        c_trusted.append(f"{_PHYS_ID_TO_FACE.get(phys_id, phys_id)}(C={c_color} r90)")
                    else:
                        new_centers_dict[d_phys_id] = pt.copy()
                        d_trusted.append(f"{_PHYS_ID_TO_FACE.get(phys_id, phys_id)}(C={_PHYS_ID_TO_COLOR_ID[phys_id]}→D={d_color})")
            else:
                if phys_id not in new_centers_dict:
                    new_centers_dict[phys_id] = pt.copy()
        if c_trusted or d_trusted:
            parts = []
            if c_trusted:
                parts.append(f"信C: {', '.join(c_trusted)}")
            if d_trusted:
                parts.append(f"信D: {', '.join(d_trusted)}")
            print(f"  [C/D check] {' | '.join(parts)}")

        mismatch = (set(new_centers_dict.keys()) != set(centers_dict.keys()) or
                    any(not np.array_equal(new_centers_dict[k], centers_dict[k])
                        for k in centers_dict if k in new_centers_dict))

        if mismatch:
            n_c = len(new_centers_dict)
            print(f"  [C/D retry] 不一致: C={set(centers_dict.keys())} D={set(new_centers_dict.keys())}")
            if n_c >= 2:
                sol2 = solve_pose_color_aware(
                    obs.centers_2d, obs.corners_2d,
                    None, None,
                    obs.cube_bbox, obs.image_bgr, K,
                    mahal_params_path=MAHAL_PATH,
                    w_center=1.0, w_corner=1.0, max_nfev=80,
                    parallel_axes=False,
                    override_centers_dict=new_centers_dict,
                    cube_mask=obs.cube_mask,
                )
                if sol2['rvec'] is not None:
                    obs2 = FrameObservation(
                        frame_id=frame_id, image_bgr=obs.image_bgr,
                        image_gray=cv2.cvtColor(obs.image_bgr, cv2.COLOR_BGR2GRAY),
                    )
                    obs2.centers_2d = obs.centers_2d
                    obs2.corners_2d = obs.corners_2d
                    obs2.cube_bbox = obs.cube_bbox
                    obs2.cube_mask = obs.cube_mask
                    obs2.rvec = sol2['rvec']
                    obs2.tvec = sol2['tvec']
                    obs2.axis = sol2.get('axis', 'z')
                    obs2.theta1_deg = sol2['theta1_deg']
                    obs2.theta2_deg = sol2['theta2_deg']
                    obs2.unreliable_layers = compute_unreliable_layers(
                        obs2.axis, obs2.rvec, obs2.tvec, K, obs2.corners_2d)

                    synth2 = BitboardSynthesizer(K, color_stats_path=MAHAL_PATH)
                    synth2.process(obs2)

                    # 二次检查
                    mismatch2 = False
                    for phys_id, pt in new_centers_dict.items():
                        center_idx = _PHYS_ID_TO_CENTER_IDX[phys_id]
                        d2_color = obs2.colors_array[center_idx]
                        expected = _PHYS_ID_TO_COLOR_ID[phys_id]
                        if d2_color != 7 and d2_color != expected:
                            mismatch2 = True
                            break

                    if not mismatch2:
                        obs = obs2
                        sol = sol2
                        print(f"  [C/D retry] 修正成功, 新 pose: axis={obs.axis} θ1={obs.theta1_deg:.1f}° θ2={obs.theta2_deg:.1f}°")
                    else:
                        c_str = ", ".join(
                            f"{_PHYS_ID_TO_FACE.get(p,p)}:C{_PHYS_ID_TO_COLOR_ID.get(p,'?')}≠D{obs2.colors_array[_PHYS_ID_TO_CENTER_IDX[p]]}"
                            for p in sorted(new_centers_dict.keys())
                        )
                        print(f"  [C/D retry] FAIL: 修正后仍不一致 {c_str}")
                else:
                    print(f"  [C/D retry] FAIL: 修正后位姿解算失败")
            else:
                print(f"  [C/D retry] SKIP: 修正后仅 {n_c} 个中心")

    # ── 非中心 R/O 面元 C/D 交叉验证 ──
    R, O = 4, 5
    _CENTER_IDX_SET = set(_PHYS_ID_TO_CENTER_IDX.values())
    if obs.facelet_lab is not None:
        x_mahal = _load_mahal_params(MAHAL_PATH)
        n_xval = 0
        for i in range(54):
            if obs.colors_array[i] not in (R, O):
                continue
            if i in _CENTER_IDX_SET:
                continue
            lab = obs.facelet_lab[i]
            best_cid = None
            best_dist = np.inf
            for cid in range(6):
                d = _mahal_distance(lab, x_mahal[cid]["center"], x_mahal[cid]["inv_cov"])
                if d < best_dist:
                    best_dist = d
                    best_cid = cid
            if best_cid is not None and best_cid != obs.colors_array[i]:
                obs.colors_array[i] = 7
                n_xval += 1
        if n_xval > 0:
            print(f"  [C/D xval] {n_xval} non-center R/O facelets → UNKNOWN (C disagrees with D)")

    # ── 几何-物理面一致性检查 (sigma 验证 + 24-旋转重匹配) ──
    from core.module_d_state.bitboard_synthesizer import (
        check_geo_phys_consistency, find_correct_rotation_from_colors,
        rebuild_centers_dict, _BODY_CENTER_EXPECTED,
    )
    _is_consistent, _inconsistent = check_geo_phys_consistency(obs.colors_array)
    if not _is_consistent:
        _inc_str = ", ".join(
            f"body[{i}]={obs.colors_array[i]}≠expected"
            for i in _inconsistent
        )
        print(f"  [Geo-Phys] INCONSISTENT: {_inc_str}")
        print(f"  [Geo-Phys] 中心色: "
              f"body[4]={obs.colors_array[4]} body[13]={obs.colors_array[13]} "
              f"body[22]={obs.colors_array[22]} body[31]={obs.colors_array[31]} "
              f"body[40]={obs.colors_array[40]} body[49]={obs.colors_array[49]}")

        if obs.colors_array is not None:
            _result = find_correct_rotation_from_colors(obs.colors_array)
            if _result is not None:
                _corrected_layout, _corrected_sigma = _result
                print(f"  [Geo-Phys] 找到一致布局: {_corrected_layout}")
                print(f"  [Geo-Phys] 原 sigma:\n{obs.sigma}")
                print(f"  [Geo-Phys] 新 sigma:\n{_corrected_sigma}")
                # 基于投影几何重建 centers_dict：匹配 YOLO 点到最近投影，用修正后的 layout 赋予正确物理 ID
                _new_centers_dict = rebuild_centers_dict(
                    centers_dict, _corrected_layout,
                    obs.rvec, obs.tvec, K,
                )
                print(f"  [Geo-Phys] 新 centers_dict phys_ids: {sorted(_new_centers_dict.keys())}")
                print(f"  [Geo-Phys] 原 centers_dict phys_ids: {sorted(centers_dict.keys())}")
                if len(_new_centers_dict) >= 2:
                    print(f"  [Geo-Phys] 开始重解姿态...")
                    _sol2 = solve_pose_color_aware(
                        obs.centers_2d, obs.corners_2d,
                        None, None,
                        obs.cube_bbox, obs.image_bgr, K,
                        mahal_params_path=MAHAL_PATH,
                        w_center=1.0, w_corner=1.0, max_nfev=80,
                        parallel_axes=False,
                        override_centers_dict=_new_centers_dict,
                        cube_mask=obs.cube_mask,
                    )
                    if _sol2['rvec'] is not None:
                        print(f"  [Geo-Phys] 重解成功, axis={_sol2['axis']} "
                              f"θ1={_sol2['theta1_deg']:.1f}° θ2={_sol2['theta2_deg']:.1f}°")
                        _obs2 = FrameObservation(
                            frame_id=obs.frame_id,
                            image_bgr=obs.image_bgr,
                            image_gray=cv2.cvtColor(obs.image_bgr, cv2.COLOR_BGR2GRAY),
                        )
                        _obs2.centers_2d = obs.centers_2d
                        _obs2.corners_2d = obs.corners_2d
                        _obs2.cube_bbox = obs.cube_bbox
                        _obs2.cube_mask = obs.cube_mask
                        _obs2.rvec = _sol2['rvec']
                        _obs2.tvec = _sol2['tvec']
                        _obs2.axis = _sol2.get('axis', 'z')
                        _obs2.theta1_deg = _sol2['theta1_deg']
                        _obs2.theta2_deg = _sol2['theta2_deg']
                        _obs2.unreliable_layers = compute_unreliable_layers(
                            _obs2.axis, _obs2.rvec, _obs2.tvec, K, _obs2.corners_2d,
                        )
                        _synth2 = BitboardSynthesizer(K, color_stats_path=MAHAL_PATH)
                        try:
                            _synth2.process(_obs2)
                        except Exception:
                            _synth2 = None
                        if _synth2 is not None and _obs2.colors_array is not None:
                            _is_ok, _bad = check_geo_phys_consistency(_obs2.colors_array)
                            print(f"  [Geo-Phys] 重跑 Module D 后: "
                                  f"body[4]={_obs2.colors_array[4]} body[13]={_obs2.colors_array[13]} "
                                  f"body[22]={_obs2.colors_array[22]} body[31]={_obs2.colors_array[31]} "
                                  f"body[40]={_obs2.colors_array[40]} body[49]={_obs2.colors_array[49]} "
                                  f"({'OK' if _is_ok else 'STILL WRONG: ' + str(_bad)})")
                            if _is_ok:
                                obs = _obs2
                                print(f"  [Geo-Phys] 修正成功")
                            else:
                                print(f"  [Geo-Phys] 修正后仍不一致: {_bad}, 放弃")
                        else:
                            print(f"  [Geo-Phys] 修正后 Module D 失败")
                    else:
                        print(f"  [Geo-Phys] 修正后位姿解算失败")
                else:
                    print(f"  [Geo-Phys] 修正后仅 {len(_new_centers_dict)} 个中心, 跳过")
            else:
                print(f"  [Geo-Phys] 24-旋转匹配无唯一解, 跳过修正")

    return obs


# ── Diagnostic drawing (aligned with run.py _draw_diagnostic) ──

def draw_diagnostic(obs, img_bgr, out_path):
    H, W = img_bgr.shape[:2]
    s = W / 3840.0
    ann = img_bgr.copy()

    if obs.centers_2d is not None:
        for pt in obs.centers_2d:
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(ann, (px, py), max(4, int(10*s)), (0, 0, 0), max(1, int(2*s)))
            cv2.circle(ann, (px, py), max(3, int(8*s)), (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d:
            px, py = int(pt[0]), int(pt[1])
            ms = max(4, int(10*s))
            cv2.drawMarker(ann, (px, py), (0, 255, 255), cv2.MARKER_DIAMOND, ms, max(1, int(2*s)))

    rv, tv = obs.rvec, obs.tvec
    ax = obs.axis or 'z'
    t1 = obs.theta1_deg or 0.0
    t2 = obs.theta2_deg or 0.0
    if rv is not None and tv is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(ax, t1, t2)
            R_mat, _ = cv2.Rodrigues(rv)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, rv, tv, K, None)
                for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(ann, tuple(p1), tuple(p2), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    if rv is not None and tv is not None and obs.colors_array is not None:
        try:
            positions = facelet_positions_with_morphology(ax, t1, t2)
            uv = facelet_uv_axes_with_morphology(ax, t1, t2)
            R_mat2, _ = cv2.Rodrigues(rv)
            vis_faces_set = visible_faces(rv)
            for i in range(54):
                face = FACELET_TO_FACE[i]
                if face not in vis_faces_set:
                    continue
                if (R_mat2 @ FACE_NORMALS[face])[2] >= -1e-3:
                    continue
                poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1], rv, tv, K)
                if poly is None:
                    continue
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                cid = int(obs.colors_array[i])
                bgr = COLOR_BGR.get(cid, (100, 100, 100))
                cv2.circle(ann, (cx, cy), max(8, int(28*s)), (0, 0, 0), max(1, int(2*s)))
                cv2.circle(ann, (cx, cy), max(7, int(26*s)), bgr, -1)
                label = str(i)
                fs = max(0.4, s)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(2*s)))
                cv2.putText(ann, label, (cx-tw//2, cy+th//2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(3*s)))
                cv2.putText(ann, label, (cx-tw//2, cy+th//2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, int(2*s)))
        except Exception:
            pass

    n_known = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array is not None else 0
    cv2.putText(ann, f"f{obs.frame_id}  known={n_known}/54  axis={ax}  t1={t1:.1f}  t2={t2:.1f}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    right_panels = []
    if obs.colors_array is not None:
        colors_list = list(obs.colors_array)
        raw_net = draw_unfolded_net(colors_list, title=f"f{obs.frame_id} RAW (body-frame)")
        try:
            aligned = swap_d_rows(align_observed_to_standard(colors_list))
        except Exception:
            aligned = colors_list
        aligned_net = draw_unfolded_net(aligned, title="ALIGNED (standard)")
        target_w = 520
        for net in [raw_net, aligned_net]:
            nh, nw = net.shape[:2]
            scaled = cv2.resize(net, (target_w, int(nh * target_w / nw)), interpolation=cv2.INTER_LANCZOS4)
            right_panels.append(scaled)
        gap = np.full((8, target_w, 3), 40, dtype=np.uint8)
        right = np.vstack([right_panels[0], gap, right_panels[1]])
    else:
        right = np.full((300, 520, 3), 50, dtype=np.uint8)

    rh = right.shape[0]
    if rh < H:
        pad_top = (H - rh) // 2
        pad_bot = H - rh - pad_top
        right = cv2.copyMakeBorder(right, pad_top, pad_bot, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    elif rh > H:
        right = right[:H, :]

    canvas = np.hstack([ann, right])
    cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Diag saved: {out_path}")


# ── Main ──

for frame_id, facelet_list in QUERIES:
    # I/O: VideoReader (matches run.py)
    cap = VideoReader(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img_bgr = cap.read()
    cap.release()
    if not ret:
        print(f"Frame {frame_id}: read failed")
        continue

    obs = run_pipeline(frame_id, img_bgr)
    if obs is None:
        continue

    # 保存 PKL (与 run.py 格式完全一致)
    if obs.colors_array is not None and obs.rvec is not None:
        data = {
            'frame_id': obs.frame_id,
            'colors_array': list(obs.colors_array),
            'rvec': obs.rvec.copy(),
            'tvec': obs.tvec.copy(),
            'centers_2d': obs.centers_2d.copy(),
            'corners_2d': obs.corners_2d.copy(),
            'axis': obs.axis,
            'theta1_deg': obs.theta1_deg,
            'theta2_deg': obs.theta2_deg,
        }
        pkl_path = f"{OUT_DIR}/f{frame_id}_data.pkl"
        with open(pkl_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"  PKL saved: {pkl_path}")

    # 打印关键点以对比 PKL
    print(f"centers_2d: {obs.centers_2d.tolist() if hasattr(obs.centers_2d, 'tolist') else obs.centers_2d}")
    print(f"corners_2d: {obs.corners_2d.tolist() if hasattr(obs.corners_2d, 'tolist') else obs.corners_2d}")

    xb, yb, wb, hb = obs.cube_bbox
    bbox_area = float(wb * hb)
    clr = obs.colors_array

    positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    uv_axes = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)

    print(f"\nFrame {frame_id}  axis={obs.axis}  θ1={obs.theta1_deg:.1f}°  θ2={obs.theta2_deg:.1f}°")
    print(f"  bbox={obs.cube_bbox}  area={bbox_area:.0f}")
    print(f"  {'FL':>4} {'Face':>5} {'ModuleD':>7} {'poly':>7} {'inter':>7} {'i/poly':>7} {'i/bbox':>7} {'erode':>7} {'Ravg':>6} {'Gavg':>6} {'Bavg':>6}")
    print(f"  {'-'*76}")

    for fi in facelet_list:
        poly_2d = project_facelet_polygon(
            positions[fi], uv_axes[fi, 0], uv_axes[fi, 1],
            obs.rvec, obs.tvec, K,
        )
        poly_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly_2d.astype(np.int32)], 255)
        poly_area = cv2.countNonZero(poly_mask)

        inter_mask = cv2.bitwise_and(poly_mask, obs.cube_mask)
        inter_area = cv2.countNonZero(inter_mask)

        eroded = cv2.erode(inter_mask, np.ones((3, 3), np.uint8))
        n_erode = cv2.countNonZero(eroded)

        ip_ratio = inter_area / poly_area if poly_area > 0 else 0
        ib_ratio = inter_area / bbox_area if bbox_area > 0 else 0

        if n_erode > 0:
            ys, xs = np.where(eroded > 0)
            bgr_vals = img_bgr[ys, xs]
            rgb_vals = bgr_vals[:, ::-1]
            ravg = rgb_vals[:, 0].mean()
            gavg = rgb_vals[:, 1].mean()
            bavg = rgb_vals[:, 2].mean()
        else:
            ravg = gavg = bavg = 0.0

        face = FACELET_TO_FACE[fi]
        flags = ""
        if ip_ratio < 0.15:
            flags += " ✗15%"
        if ib_ratio < 0.01:
            flags += " ✗1%"
        if n_erode < 5:
            flags += " ✗<5px"

        print(f"  {fi:>4} {face:>5} {clr[fi]:>7} {poly_area:>7} {inter_area:>7} {ip_ratio:>6.0%} {ib_ratio:>6.0%} {n_erode:>7} {ravg:>6.0f} {gavg:>6.0f} {bavg:>6.0f}{flags}")

    # Diagnostic image
    diag_path = f"{OUT_DIR}/f{frame_id}_diag.jpg"
    draw_diagnostic(obs, img_bgr, diag_path)
