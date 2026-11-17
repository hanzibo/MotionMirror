"""Timestamped camera observations shared by the future fusion stages.

Pixel coordinates are deliberately kept in the original image frame. The
camera-only avatar's approximate 3-D retargeting is not a metric observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RGBDData:
    """Raw sensor depth + metric aligned depth; never a colored depth preview."""
    raw_depth: np.ndarray
    aligned_depth_mm: np.ndarray
    calibration: dict
    timing: dict

    def __post_init__(self):
        if self.raw_depth.ndim != 2 or self.raw_depth.dtype != np.uint16:
            raise ValueError("原始深度必须为 uint16 二维数组")
        if self.aligned_depth_mm.ndim != 2 or self.aligned_depth_mm.dtype != np.float32:
            raise ValueError("配准深度必须为 float32 毫米数组")
        if not np.isfinite(self.aligned_depth_mm).all() or np.any(self.aligned_depth_mm < 0):
            raise ValueError("配准深度包含无效数值")


@dataclass(frozen=True)
class CameraObservation:
    captured_mono_ns: int
    backend: str
    frame_rgb: np.ndarray
    keypoints_xy: np.ndarray | None
    confidence: np.ndarray | None
    rgbd: RGBDData | None = None

    camera_calibration: dict | None = None
    camera_timing: dict | None = None

    @property
    def calibration(self) -> dict | None:
        return self.rgbd.calibration if self.rgbd is not None else self.camera_calibration

    @property
    def timing(self) -> dict:
        return self.rgbd.timing if self.rgbd is not None else (self.camera_timing or {})

    def __post_init__(self) -> None:
        if self.backend not in ("mediapipe", "rtmw3d", "orbbec", "calibrated_webcam"):
            raise ValueError("未知相机识别后端")
        if self.frame_rgb.ndim != 3 or self.frame_rgb.shape[2] != 3:
            raise ValueError("相机帧必须为 RGB 图像")
        if self.rgbd is not None and self.rgbd.aligned_depth_mm.shape != self.frame_rgb.shape[:2]:
            raise ValueError("配准深度和彩色尺寸不一致")
        if self.backend in ("orbbec", "calibrated_webcam"):
            if self.calibration is None or self.keypoints_xy is not None:
                raise ValueError("已标定相机观测必须包含相机标定且不包含估计关键点")
            if self.rgbd is None and (not self.calibration.get("color_intrinsic")
                                      or self.camera_timing is None):
                raise ValueError("仅 RGB 观测必须包含彩色内参与时间信息")
        if (self.keypoints_xy is None) != (self.confidence is None):
            raise ValueError("关键点坐标和置信度必须同时提供")
        if self.keypoints_xy is not None:
            expected = 33 if self.backend == "mediapipe" else 133
            if self.keypoints_xy.shape != (expected, 2):
                raise ValueError(f"{self.backend} 需要 {expected} 个 2D 关键点")
            if self.confidence.shape != (expected,):
                raise ValueError("置信度数量与关键点不一致")

    @property
    def image_size(self) -> tuple[int, int]:
        height, width = self.frame_rgb.shape[:2]
        return width, height
