"""Inpaint 对比: 手部区域 SD 重绘前后 YOLO 关键点叠加对比。

用法:
    python test/test_inpaint_compare.py

输出:
    test/inpaint_compare_<name>.jpg
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_PROJECT_ROOT))

from ultralytics import YOLO

# ── 模型路径 ──────────────────────────────────────────────
KP_MODEL = _PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = _PROJECT_ROOT / "models/segmentation/seg_best.pt"

# ── 测试图 ────────────────────────────────────────────────
TEST_IMAGES = [
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/001/video_4.41三阶魔方平均欧洲纪录ER..._0_f000030.jpg",
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/010/video_【独家高清视角】耿暄一刷新魔方世..._0_f002360.jpg",
]

# ── 颜色定义 ──────────────────────────────────────────────
COLOR_CENTER = (0, 255, 0)    # 绿色：面中心
COLOR_CORNER = (0, 0, 255)    # 红色：外角点
COLOR_BBOX = (255, 255, 0)    # 青色：bbox


def draw_keypoints(img_bgr, centers_2d, corners_2d, cube_bbox):
    """在图上叠加关键点，原地修改。"""
    if cube_bbox is not None:
        x, y, w, h = cube_bbox
        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), COLOR_BBOX, 2)
    if centers_2d is not None:
        for pt in centers_2d.astype(np.int32):
            cv2.circle(img_bgr, tuple(pt), 6, COLOR_CENTER, -1)
    if corners_2d is not None:
        for pt in corners_2d.astype(np.int32):
            cv2.circle(img_bgr, tuple(pt), 6, COLOR_CORNER, -1)


def detect_keypoints(model, img_bgr):
    """YOLO detect → bbox / centers / corners。"""
    H, W = img_bgr.shape[:2]
    result = model.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return None, None, None

    xyxy = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)

    mask_cube = cls == 0
    if mask_cube.any():
        x1, y1, x2, y2 = xyxy[mask_cube][0]
        cube_bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
    else:
        cube_bbox = None

    mask_center = cls == 1
    centers_2d = xyxy[mask_center] if mask_center.any() else None
    if centers_2d is not None:
        centers_2d = np.stack([(centers_2d[:, 0] + centers_2d[:, 2]) / 2,
                                (centers_2d[:, 1] + centers_2d[:, 3]) / 2], axis=-1)

    mask_corner = cls == 2
    corners_2d = xyxy[mask_corner] if mask_corner.any() else None
    if corners_2d is not None:
        corners_2d = np.stack([(corners_2d[:, 0] + corners_2d[:, 2]) / 2,
                                (corners_2d[:, 1] + corners_2d[:, 3]) / 2], axis=-1)

    return cube_bbox, centers_2d, corners_2d


def get_cube_mask(seg_model, img_bgr):
    """YOLO seg → cube_mask (H, W) uint8 0/255。"""
    H, W = img_bgr.shape[:2]
    result = seg_model.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
    if result.masks is None or len(result.masks) == 0:
        return None
    mask_lowres = result.masks.data[0].cpu().numpy()
    mask_full = cv2.resize(mask_lowres, (W, H), interpolation=cv2.INTER_NEAREST)
    return (mask_full * 255).astype(np.uint8)


def get_hand_mask_mediapipe(detector, image_bgr, cube_bbox):
    """MediaPipe Hands → 仅手部关键点凸包 mask，膨胀过渡。"""
    import mediapipe as mp

    H, W = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    hand_mask = np.zeros((H, W), dtype=np.uint8)
    if not result.hand_landmarks:
        return hand_mask

    for lm_list in result.hand_landmarks:
        xs = [int(l.x * W) for l in lm_list]
        ys = [int(l.y * H) for l in lm_list]
        pts = np.column_stack([xs, ys]).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillPoly(hand_mask, [hull], 255)

    # 膨胀覆盖手指边缘皮肤
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hand_mask = cv2.dilate(hand_mask, kernel, iterations=3)

    return hand_mask


def inpaint_bbox(image_bgr, hand_mask, cube_bbox, pipe):
    """裁 bbox 区域 → 512x512 → SD inpaint → 贴回。"""
    x, y, w, h = cube_bbox
    H, W = image_bgr.shape[:2]

    # 加 10% padding
    pad = int(max(w, h) * 0.1)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)

    crop = image_bgr[y1:y2, x1:x2]
    mask_crop = hand_mask[y1:y2, x1:x2]

    orig_h, orig_w = crop.shape[:2]
    size = 512
    crop_rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (size, size))
    mask_resized = cv2.resize(mask_crop, (size, size))

    pil_img = Image.fromarray(crop_rgb)
    pil_mask = Image.fromarray(mask_resized)

    prompt = ("A Rubik's cube with colorful stickers, sharp straight edges, "
              "plastic surface, studio lighting, clean background")
    negative = ("human hands, fingers, skin, blurry, distorted, warped, "
                "bent edges, deformed cube, missing stickers")

    output = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=pil_img,
        mask_image=pil_mask,
        num_inference_steps=20,
        strength=1.0,
    ).images[0]

    # 贴回
    inpainted = cv2.resize(np.array(output), (orig_w, orig_h))
    inpainted_bgr = cv2.cvtColor(inpainted, cv2.COLOR_RGB2BGR)
    result = image_bgr.copy()
    result[y1:y2, x1:x2] = inpainted_bgr
    return result


def load_pipe(device, torch_dtype):
    """惰性加载 SD inpainting pipeline。"""
    from diffusers import AutoPipelineForInpainting
    import torch

    pipe = AutoPipelineForInpainting.from_pretrained(
        str(_PROJECT_ROOT / "models/sd2_inpainting/stabilityai/stable-diffusion-2-inpainting"),
        torch_dtype=torch_dtype,
    ).to(device)
    if device == "cuda":
        pipe.enable_xformers_memory_efficient_attention()
    return pipe


def main():
    import torch

    if torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float16
    else:
        device = "cpu"
        torch_dtype = torch.float32

    print(f"device: {device}, dtype: {torch_dtype}")

    print("loading MediaPipe hand landmarker...")
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    mp_opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(_PROJECT_ROOT / "models/hand_landmarker.task")),
        num_hands=4,
    )
    hand_detector = vision.HandLandmarker.create_from_options(mp_opts)

    print("loading YOLO models...")
    m_kp = YOLO(str(KP_MODEL))
    m_seg = YOLO(str(SEG_MODEL))

    print("loading SD inpainting pipeline (first call downloads ~5GB, may take minutes)...")
    pipe = load_pipe(device, torch_dtype)

    for img_path in TEST_IMAGES:
        name = Path(img_path).stem[:40]
        print(f"\n── {name} ──")

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"  SKIP: cannot read {img_path}")
            continue
        H, W = img_bgr.shape[:2]
        print(f"  size: {W}x{H}")

        # ── 原始图 YOLO 关键点 ──
        bbox, centers, corners = detect_keypoints(m_kp, img_bgr)
        cube_mask = get_cube_mask(m_seg, img_bgr)
        print(f"  before: bbox={bbox is not None}, centers={len(centers) if centers is not None else 0}, "
              f"corners={len(corners) if corners is not None else 0}, mask={cube_mask is not None}")

        if bbox is None or cube_mask is None:
            print("  SKIP: missing bbox or cube_mask")
            continue

        hand_mask = get_hand_mask_mediapipe(hand_detector, img_bgr, bbox)
        hand_px = (hand_mask > 0).sum()
        print(f"  hand pixels (MediaPipe): {hand_px}")

        before_viz = img_bgr.copy()
        draw_keypoints(before_viz, centers, corners, bbox)

        # ── Inpaint ──
        print("  inpainting...")
        inpainted_bgr = inpaint_bbox(img_bgr, hand_mask, bbox, pipe)

        # ── Inpaint 后 YOLO 关键点 ──
        bbox2, centers2, corners2 = detect_keypoints(m_kp, inpainted_bgr)
        print(f"  after:  bbox={bbox2 is not None}, centers={len(centers2) if centers2 is not None else 0}, "
              f"corners={len(corners2) if corners2 is not None else 0}")

        after_viz = inpainted_bgr.copy()
        draw_keypoints(after_viz, centers2, corners2, bbox2)

        # ── 拼合：上半全图对比 + 下半 bbox 放大对比 ──
        x, y, w, h = bbox
        pad = int(max(w, h) * 0.15)
        cx1 = max(0, x - pad)
        cy1 = max(0, y - pad)
        cx2 = min(W, x + w + pad)
        cy2 = min(H, y + h + pad)

        def crop_bbox(img):
            return img[cy1:cy2, cx1:cx2].copy()

        bf_crop = crop_bbox(before_viz)
        af_crop = crop_bbox(after_viz)

        # 手部遮罩可视化（红色）
        hand_viz = crop_bbox(img_bgr)
        crop_h = hand_mask[cy1:cy2, cx1:cx2]
        hand_viz[crop_h > 0] = (0, 0, 255)

        # 缩放全图到合适大小
        fh = 360
        fw = int(W * fh / H)
        full_before = cv2.resize(before_viz, (fw, fh))
        full_after = cv2.resize(after_viz, (fw, fh))

        # bbox 区域统一缩放到 400 宽
        zoom_w = 400
        zoom_h = int(zoom_w * (cy2 - cy1) / (cx2 - cx1))
        z_bf = cv2.resize(bf_crop, (zoom_w, zoom_h))
        z_af = cv2.resize(af_crop, (zoom_w, zoom_h))
        z_hv = cv2.resize(hand_viz, (zoom_w, zoom_h))

        def label(img, text, color=(255, 255, 255)):
            labeled = img.copy()
            h, w = labeled.shape[:2]
            cv2.rectangle(labeled, (0, 0), (w, 28), (0, 0, 0), -1)
            cv2.putText(labeled, text, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            return labeled

        l1 = label(full_before, f"Full: Original  centers={len(centers) if centers is not None else 0}  corners={len(corners) if corners is not None else 0}")
        l2 = label(full_after,  f"Full: Inpainted centers={len(centers2) if centers2 is not None else 0}  corners={len(corners2) if corners2 is not None else 0}")
        top = np.hstack([l1, l2])

        lz1 = label(z_bf, "Zoom: Original")
        lz2 = label(z_hv, "Hand mask (red = inpaint region)")
        lz3 = label(z_af, "Zoom: Inpainted")
        bot = np.hstack([lz1, lz2, lz3])

        # 对齐宽度
        if bot.shape[1] < top.shape[1]:
            pad_w = top.shape[1] - bot.shape[1]
            bot = cv2.copyMakeBorder(bot, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        comparison = np.vstack([top, np.zeros((4, top.shape[1], 3), dtype=np.uint8), bot])

        out_path = _PROJECT_ROOT / "test" / f"inpaint_compare_{name}.jpg"
        cv2.imwrite(str(out_path), comparison)
        print(f"  saved: {out_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
