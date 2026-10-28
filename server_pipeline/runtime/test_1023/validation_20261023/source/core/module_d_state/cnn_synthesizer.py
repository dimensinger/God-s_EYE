"""RGB+mask CNN版D：几何裁剪、整帧推理、容量弃权、现有位板编码。"""
import cv2
import numpy as np

from core.pipeline.interfaces import BaseBitboardSynthesizer
from core.shared import (LAYER_FACELETS, facelet_positions_with_morphology,
                         facelet_uv_axes_with_morphology,
                         facelet_outward_normals_with_morphology, project_facelet_polygon)
from .bitboard_synthesizer import (AREA_FRAC_OF_BBOX, MIN_POLYGON_PIXELS,
                                   build_bitboard, find_correct_rotation_from_colors)
from .cnn_runtime import ColorCNNRuntime, prepare_patch

AREA_FRAC_OF_BBOX = .005
# Disabled for inference; retained only to reproduce previous diagnostic results.
REQUIRE_CENTER_IN_MASK = False

def crop_facelet(image, cube_mask, polygon, cube_bbox):
    """按区域有效面积检查；返回色块、mask、原图像素。"""
    if cube_mask is None or not np.isfinite(polygon).all():
        return None
    h, w = image.shape[:2]
    poly = np.int32(polygon)
    x, y, bw, bh = cv2.boundingRect(poly)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    seg = cube_mask[y0:y1, x0:x1]
    pm = np.zeros(seg.shape, np.uint8)
    cv2.fillPoly(pm, [poly - [x0, y0]], 255)
    valid = cv2.bitwise_and(pm, seg)
    area = cv2.countNonZero(valid)
    if area < 25 or area < .15 * cv2.countNonZero(pm):
        return None
    if cube_bbox is not None and area < AREA_FRAC_OF_BBOX * cube_bbox[2] * cube_bbox[3]:
        return None
    cx, cy = np.mean(polygon, axis=0).astype(int)
    if REQUIRE_CENTER_IN_MASK and not (0 <= cx < w and 0 <= cy < h and cube_mask[cy, cx] > 0):
        return None
    # 腐蚀仅做几何支持检查；网络mask保持训练时未腐蚀的形状。
    if cv2.countNonZero(cv2.erode(valid, np.ones((3, 3), np.uint8))) < MIN_POLYGON_PIXELS:
        return None
    raw = image[y0:y1, x0:x1]
    masked = cv2.bitwise_and(raw, raw, mask=seg)
    scale = min(1., 128 / max(raw.shape[:2]))
    size = (max(1, round(raw.shape[1] * scale)), max(1, round(raw.shape[0] * scale)))
    crop = cv2.resize(masked, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST)
    # CNN从外接矩形读取分割内RGB；诊断记录实际有RGB的原图像素。
    rows, cols = np.where(seg > 0)
    pixels = np.column_stack((rows + y0, cols + x0)).astype(np.int32)
    return crop, mask, pixels


def assign_cnn(probabilities, valid):
    """只接受网络首选六色；超额按置信度弃权，不为填满槽位改判其他颜色。"""
    colors = np.full(54, 7, dtype=int)
    confidence = np.zeros(54, np.float32)
    for i in np.flatnonzero(valid):
        cid = int(probabilities[i].argmax())
        confidence[i] = probabilities[i, cid]
        if cid < 6:
            colors[i] = cid
    for cid in range(6):
        indices = np.flatnonzero(colors == cid)
        ranked = sorted(indices, key=lambda i: (-float(confidence[i]), int(i)))
        colors[ranked[9:]] = 7
    match = find_correct_rotation_from_colors(colors.tolist())
    # 冲突中心不靠布局强行改色，交给现有帧级检查拒绝。
    sigma = match[1] if match is not None else None
    return colors.tolist(), confidence, sigma


def physical_colors(colors, sigma):
    """沿用现有D的sigma面映射；本次不改变面内顺序约定。"""
    if sigma is None:
        return colors.copy()
    normals = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1], [0, -1, 0], [-1, 0, 0]])
    physical = [7] * 54
    for pf, normal in enumerate(normals):
        bf = int(np.argmin(np.linalg.norm(normals - sigma @ normal, axis=1)))
        physical[pf * 9:pf * 9 + 9] = colors[bf * 9:bf * 9 + 9]
    return physical


class CNNSynthesizer(BaseBitboardSynthesizer):
    def __init__(self, K, model_path=None, *, predictor=None):
        self.K = np.asarray(K, float)
        self.predictor = predictor or ColorCNNRuntime(model_path)
        self.model_info = getattr(self.predictor, 'info', {})

    def process(self, obs):
        if obs.rvec is None or obs.tvec is None or obs.theta1_deg is None or obs.theta2_deg is None:
            return
        axis = obs.axis or 'z'
        positions = facelet_positions_with_morphology(axis, obs.theta1_deg, obs.theta2_deg)
        uv = facelet_uv_axes_with_morphology(axis, obs.theta1_deg, obs.theta2_deg)
        normals = facelet_outward_normals_with_morphology(axis, obs.theta1_deg, obs.theta2_deg)
        rotation, _ = cv2.Rodrigues(obs.rvec)
        pc = (rotation @ positions.T).T + obs.tvec.reshape(1, 3)
        cosine = np.sum((rotation @ normals.T).T * (-pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9)), axis=1)
        eligible = cosine > .05  # 与训练候选一致
        for layer in obs.unreliable_layers or []:
            eligible[list(LAYER_FACELETS[layer])] = False
        indices, patches = [], []
        valid = np.zeros(54, bool)
        pixels = [None] * 54
        for i in np.flatnonzero(eligible):
            poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1], obs.rvec, obs.tvec, self.K)
            crop = crop_facelet(obs.image_bgr, obs.cube_mask, poly, obs.cube_bbox)
            if crop is None:
                continue
            bgr, mask, pixels[i] = crop
            patches.append(prepare_patch(bgr, mask)); indices.append(i); valid[i] = True
        probabilities = np.zeros((54, 7), np.float32)
        if patches:
            probabilities[indices] = self.predictor.predict(np.stack(patches))
        colors, confidence, sigma = assign_cnn(probabilities, valid)
        obs.colors_array, obs.sigma = colors, sigma
        obs.cube_state = build_bitboard(physical_colors(colors, sigma), obs.theta1_deg, obs.theta2_deg)
        obs.facelet_sample_pixels = pixels
        obs.facelet_confidences = confidence
        obs.facelet_vis_mask = valid & (np.asarray(colors) != 7)
        # CNN概率不是Lab主色、马氏距离或椭球锁色，不伪造旧统计诊断字段。
        obs.facelet_lab = obs.facelet_mahal_dist = obs.facelet_r90_mask = None
        obs.facelet_locked = np.zeros(54, bool)
