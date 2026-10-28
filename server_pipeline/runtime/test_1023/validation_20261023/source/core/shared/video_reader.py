"""PyAV 视频读取器, 自动检测 HLG→SDR 色彩转换."""

from __future__ import annotations

import av
import cv2
import numpy as np
import itertools

_HLG_TRC = 18  # ARIB STD-B67 (HLG)
_BT2020_PRIMARIES = 9
_TEN_BIT_FORMATS = {"yuv420p10le", "yuv422p10le", "yuv444p10le"}


class VideoReader:
    """PyAV 视频读取器, 兼容 cv2.VideoCapture 的 read/set/get/release API.

    - HEVC 10-bit + BT.2020 + HLG → 自动 colour-science 转换到 BT.709 SDR
    - SDR 视频 → 标准 YUV→BGR 解码, 等价于 cv2.VideoCapture
    """

    def __init__(self, video_path: str, *, color_conversion: str = "reference"):
        if color_conversion not in ("reference", "lut"):
            raise ValueError("Unknown color conversion")
        self.color_conversion = color_conversion
        self._hlg_lut = None
        self._path = video_path
        self._container = av.open(video_path)
        self._stream = self._container.streams.video[0]
        cc = self._stream.codec_context

        self._pix_fmt = str(cc.pix_fmt) if cc.pix_fmt else ""
        self._needs_conversion = (
            cc.color_trc == _HLG_TRC
            and cc.color_primaries == _BT2020_PRIMARIES
            and self._pix_fmt in _TEN_BIT_FORMATS
        )

        # 帧序号计数器 (顺序读取模式)
        self._next_frame_id = 0
        self._decoder = self._container.decode(self._stream)
        first = next(self._decoder, None)
        self._rotation = ((int(getattr(first, 'rotation', 0) or 0) if first is not None else 0) ) % 360
        if first is not None: self._decoder = itertools.chain([first], self._decoder)
        self.last_timestamp_s = None
        self.last_pts = None
        self._total_frames = self._stream.frames if self._stream.frames > 0 else 0
        self._seek_target: int | None = None  # set() 暂存的目标帧号

        if self._needs_conversion:
            import colour
            self._cs_2020 = colour.models.RGB_COLOURSPACE_BT2020
            self._cs_709 = colour.models.RGB_COLOURSPACE_BT709
            if color_conversion == "lut":
                # 原路径先以float32除255，再由colour执行逆曲线；保留完全相同的输入舍入。
                values = np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0
                self._hlg_lut = colour.models.oetf_inverse_BT2100_HLG(values)

    # ── cv2 兼容 API ──────────────────────────────────────────

    def read(self, frame_position: int | None = None) -> tuple[bool, np.ndarray | None]:
        """读取一帧, 返回 (ret, img_bgr).

        Args:
            frame_position: 指定帧号 (None = 顺序读取下一帧).
        """
        if frame_position is not None:
            return self._seek_read(frame_position)

        if self._seek_target is not None:
            target = self._seek_target
            self._seek_target = None
            return self._seek_read(target)

        try:
            frame = next(self._decoder)
        except StopIteration:
            return (False, None)

        img_bgr = self._display_frame(frame)
        self._next_frame_id += 1
        return (True, img_bgr)

    def get(self, prop: int) -> float:
        """兼容 cv2.CAP_PROP_* 的属性查询."""
        # cv2.CAP_PROP_POS_FRAMES=1, FRAME_WIDTH=3, FRAME_HEIGHT=4,
        # CAP_PROP_FPS=5, FRAME_COUNT=7
        cc = self._stream.codec_context
        if prop == 3:    # FRAME_WIDTH
            return float(cc.height if abs(self._rotation)%180 == 90 else cc.width)
        if prop == 4:    # FRAME_HEIGHT
            return float(cc.width if abs(self._rotation)%180 == 90 else cc.height)
        if prop == 5:    # FPS
            return float(self._stream.guessed_rate)
        if prop == 7:    # FRAME_COUNT
            return float(self._total_frames)
        if prop == 1:    # POS_FRAMES
            return float(self._next_frame_id)
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        """兼容 cv2.CAP_PROP_POS_FRAMES, 跳到指定帧号."""
        if prop == 1:    # POS_FRAMES
            target = int(value)
            self._seek_target = target
            self._seek_to(target)
            return True
        return False

    def release(self):
        self._container.close()

    def isOpened(self) -> bool:
        return self._container is not None and len(self._container.streams.video) > 0

    # ── 内部实现 ──────────────────────────────────────────────

    def _display_frame(self, frame):
        """读出的图像按视频display matrix定向；底层色彩转换保持原算法。"""
        self.last_pts = frame.pts
        self.last_timestamp_s = float(frame.time) if frame.time is not None else None
        image = self._frame_to_bgr(frame)
        rotation = (int(getattr(frame, 'rotation', 0) or 0) ) % 360
        if rotation == 270: return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if rotation == 90: return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if rotation == 180: return cv2.rotate(image, cv2.ROTATE_180)
        return image

    def _frame_to_bgr(self, frame: av.VideoFrame) -> np.ndarray:
        """将 av frame 转为 BGR numpy 数组, 必要时做 HLG→SDR 转换."""
        if not self._needs_conversion:
            return frame.to_ndarray(format="bgr24")

        import colour

        # YUV(10-bit, BT.2020, HLG) → RGB (BT.2020, HLG 曲线)
        rgb_2020 = frame.to_ndarray(format="rgb24")
        # BT.2100 HLG EOTF → 显示线性光；查表只替换通道独立的逆曲线。
        if self._hlg_lut is None:
            rgb_2020_f = rgb_2020.astype(np.float32) / 255.0
            linear_display = colour.models.oetf_inverse_BT2100_HLG(rgb_2020_f)
        else:
            linear_display = self._hlg_lut[rgb_2020]

        # BT.2020 → BT.709 色域转换
        linear_709 = colour.RGB_to_RGB(linear_display, self._cs_2020, self._cs_709)

        # 软裁切 (超出色域的颜色渐变衰减, 避免硬切导致的色偏)
        linear_709 = np.clip(linear_709, -0.05, 1.05)
        over = linear_709 > 1.0
        under = linear_709 < 0.0
        linear_709[over] = 1.0 + 0.05 * np.tanh((linear_709[over] - 1.0) / 0.05)
        linear_709[under] = -0.05 * np.tanh((-linear_709[under]) / 0.05)
        linear_709 = np.clip(linear_709, 0.0, 1.0)

        # BT.709 OETF (gamma 编码)
        rgb_709_f = colour.models.oetf_BT709(linear_709)

        img_rgb = np.clip(rgb_709_f * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    def _seek_to(self, frame_position: int):
        """跳到指定帧号 (通过时间戳 seek 到最近的 keyframe)."""
        tb = float(self._stream.time_base)
        fps = float(self._stream.guessed_rate)
        timestamp = int(frame_position / fps / tb)
        self._container.seek(timestamp, stream=self._stream)
        self._decoder = self._container.decode(self._stream)

    def _seek_read(self, frame_position: int) -> tuple[bool, np.ndarray | None]:
        """跳转并读取指定帧. 从 keyframe 开始解码并计数直到目标帧."""
        self._seek_to(frame_position)
        # PTS 反算帧号: frame_idx ≈ pts × time_base × fps
        fps = float(self._stream.guessed_rate)
        tb = float(self._stream.time_base)
        for frame in self._decoder:
            if frame.pts is None:
                continue
            estimated_idx = int(frame.pts * tb * fps + 0.5)
            if estimated_idx >= frame_position:
                img_bgr = self._display_frame(frame)
                self._next_frame_id = frame_position + 1
                return (True, img_bgr)
        return (False, None)

    @property
    def needs_conversion(self) -> bool:
        return self._needs_conversion

    def __repr__(self) -> str:
        cc = self._stream.codec_context
        return (
            f"VideoReader({self._path!r}, "
            f"{cc.width}x{cc.height}, "
            f"pix={self._pix_fmt}, "
            f"trc={cc.color_trc}, "
            f"primaries={cc.color_primaries}, "
            f"hlg_convert={self._needs_conversion})"
        )
