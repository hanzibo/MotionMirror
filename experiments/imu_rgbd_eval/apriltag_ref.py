"""Independent AprilTag (tag36h11) detection, IPPE+LM pose estimation, and SO(3) helpers.

Self-contained reference module for IMU-RGB-D fusion validation; never feeds
AprilTag measurements into the fusion estimator.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_PART_TO_TAG_ID = {
    "left_upper_arm": 23,
    "right_upper_arm": 20,
    "left_forearm": 22,
    "right_forearm": 21,
}
DEFAULT_TAG_SIZE_MM = 80.0
PART_LABELS_ZH = {
    "left_upper_arm": "左上臂",
    "right_upper_arm": "右上臂",
    "left_forearm": "左前臂",
    "right_forearm": "右前臂",
}


def unit(vector) -> np.ndarray:
    arr = np.asarray(vector, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or norm < 1e-10:
        raise ValueError("invalid unit vector")
    return arr / norm


def project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=float))
    det = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    return u @ np.diag([1.0, 1.0, det]) @ vt


def rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    rel = np.asarray(r_a, dtype=float).T @ np.asarray(r_b, dtype=float)
    cos_val = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(math.acos(cos_val)))


def angle_deg(a, b) -> float:
    return float(np.degrees(math.acos(float(np.clip(unit(a) @ unit(b), -1.0, 1.0)))))


def robust_mean_rotation(
    rotations: Iterable[np.ndarray],
    *,
    max_iters: int = 12,
    huber_deg: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """IRLS chordal L2 mean on SO(3) with Huber weighting to reject IPPE flips."""
    mats = [project_so3(r) for r in rotations]
    if not mats:
        raise ValueError("no rotations to average")
    stack = np.asarray(mats, dtype=float)
    if len(stack) == 1:
        return stack[0], np.array([0.0], dtype=float)
    # Initialize from medoid to resist up to <50% planar-flip outliers.
    n = len(stack)
    if n <= 64:
        traces = np.einsum("aij,bij->ab", stack, stack)
        angles = np.degrees(np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0)))
        mean_r = stack[int(np.argmin(np.median(angles, axis=1)))].copy()
    else:
        mean_r = project_so3(np.mean(stack, axis=0))
    delta = max(0.25, float(huber_deg))
    for _ in range(max_iters):
        errs = np.array([rotation_angle_deg(mean_r, r) for r in stack], dtype=float)
        weights = np.where(errs <= delta, 1.0, delta / np.maximum(errs, 1e-6))
        weighted = np.tensordot(weights, stack, axes=(0, 0))
        next_r = project_so3(weighted)
        if rotation_angle_deg(mean_r, next_r) < 1e-4:
            mean_r = next_r
            break
        mean_r = next_r
    final_errs = np.array([rotation_angle_deg(mean_r, r) for r in stack], dtype=float)
    return mean_r, final_errs


def swing_twist_about_axis(error_rot: np.ndarray, axis) -> tuple[float, float]:
    """Decompose R_err = R_twist(axis, psi) @ R_swing into signed heading & tilt (deg).

    Works directly on SO(3) without Euler gimbal lock:
    - twist_deg: signed rotation about `axis` (camera gravity up_C) in [-180, 180]
    - swing_deg: residual tilt angle in [0, 180]
    """
    u = unit(axis)
    r = project_so3(error_rot)
    q = Rotation.from_matrix(r).as_quat()  # (x, y, z, w)
    v = q[:3]
    w = float(q[3])
    proj = float(np.dot(v, u))
    twist_vec = proj * u
    twist_norm = math.hypot(float(np.linalg.norm(twist_vec)), w)
    if twist_norm < 1e-12:
        twist_rad = 0.0
    else:
        # Signed twist angle about +u
        twist_rad = 2.0 * math.atan2(proj, w)
        twist_rad = math.remainder(twist_rad, 2.0 * math.pi)
    r_twist = Rotation.from_rotvec(u * twist_rad).as_matrix()
    r_swing = r_twist.T @ r
    swing_deg = rotation_angle_deg(np.eye(3), r_swing)
    return float(math.degrees(twist_rad)), float(swing_deg)


def all_proper_signed_permutations() -> list[tuple[tuple[str, str, str], np.ndarray]]:
    """All 24 proper cube rotations mapping Tag basis -> IMU sensor basis."""
    axis_names = ("X", "Y", "Z")
    results = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1, 1), repeat=3):
            mat = np.zeros((3, 3), dtype=float)
            labels = []
            for col, (row_idx, sign) in enumerate(zip(perm, signs)):
                mat[row_idx, col] = float(sign)
                labels.append(("+" if sign > 0 else "-") + axis_names[row_idx])
            if np.linalg.det(mat) > 0.5:
                results.append((tuple(labels), mat))
    return results


def axis_mapping_to_matrix(mapping: tuple[str, str, str] | list[str]) -> np.ndarray:
    """Convert ('+X', '-Z', '+Y') describing Tag (+x,+y,+z) in IMU frame to R_ST."""
    if len(mapping) != 3:
        raise ValueError("轴映射必须包含 3 个分量（对应 Tag +X, +Y, +Z 在 IMU 坐标系中的方向）")
    idx_map = {"X": 0, "Y": 1, "Z": 2}
    mat = np.zeros((3, 3), dtype=float)
    used = set()
    for col, token in enumerate(mapping):
        text = str(token).strip().upper()
        if len(text) != 2 or text[0] not in "+-" or text[1] not in idx_map:
            raise ValueError(f"无效轴映射项：{token!r}")
        row = idx_map[text[1]]
        if row in used:
            raise ValueError(f"轴映射重复使用 {text[1]} 轴：{mapping}")
        used.add(row)
        mat[row, col] = 1.0 if text[0] == "+" else -1.0
    if np.linalg.det(mat) < 0.5:
        raise ValueError(f"轴映射不是右手正交旋转（det=-1）：{mapping}")
    return mat


def nearest_orthogonal_mapping(r_st: np.ndarray) -> tuple[tuple[str, str, str], np.ndarray, float]:
    """Find closest 90-degree signed permutation to continuous R_ST and misalignment angle."""
    r = project_so3(r_st)
    best_labels = ("+X", "+Y", "+Z")
    best_mat = np.eye(3)
    best_err = 999.0
    for labels, mat in all_proper_signed_permutations():
        err = rotation_angle_deg(r, mat)
        if err < best_err:
            best_err = err
            best_labels = labels
            best_mat = mat
    return best_labels, best_mat, float(best_err)


def camera_model(calibration: dict, image_shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Extract camera matrix K and Brown-Conrady distortion from Orbbec calibration JSON."""
    intr = calibration["color_intrinsic"]
    if (int(intr["width"]), int(intr["height"])) != (int(image_shape[1]), int(image_shape[0])):
        raise ValueError(
            f"彩色内参尺寸 ({intr['width']}x{intr['height']}) 与图像尺寸 ({image_shape[1]}x{image_shape[0]}) 不符"
        )
    k = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    if not np.isfinite(k).all() or min(intr["fx"], intr["fy"]) <= 0:
        raise ValueError("无效相机内参")
    dist = calibration["color_distortion"]
    model = str(dist.get("model", "")).upper()
    if "NONE" in model:
        distortion = np.zeros(8, dtype=float)
    elif "BROWN_CONRADY" in model and not any(x in model for x in ("INVERSE", "MODIFIED")):
        distortion = np.array(
            [dist.get(name, 0.0) for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")],
            dtype=float,
        )
    else:
        raise ValueError(f"尚未验证的畸变模型：{model}")
    if not np.isfinite(distortion).all():
        raise ValueError("无效畸变参数")
    return k, distortion


def square_points(size_m: float) -> np.ndarray:
    if not np.isfinite(size_m) or size_m <= 0:
        raise ValueError("标签黑框尺寸必须为正数")
    h = float(size_m) * 0.5
    # OpenCV canonical tag36h11 corners: TL, TR, BR, BL; +x right, +y up, +z out of front face.
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=float)


def edge_lengths_px(corners: np.ndarray) -> tuple[float, float]:
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    return float(min(edges)), float(np.mean(edges))


@dataclass
class TagPose:
    tag_id: int
    rvec: np.ndarray
    tvec: np.ndarray
    rotation_c_t: np.ndarray
    error_px: float
    ambiguous: bool
    min_edge_px: float
    mean_edge_px: float
    corners: np.ndarray
    alt_rotation_c_t: np.ndarray | None = None
    alt_error_px: float | None = None


def estimate_tag_pose(
    tag_id: int,
    corners: np.ndarray,
    size_mm: float,
    k: np.ndarray,
    d: np.ndarray,
    *,
    min_edge_px: float = 16.0,
    max_reproj_px: float = 3.0,
) -> tuple[TagPose | None, str]:
    """Estimate metric T_camera_tag via IPPE_SQUARE + LM refinement with ambiguity flagging."""
    corners_arr = np.asarray(corners, dtype=float).reshape(4, 2)
    min_e, mean_e = edge_lengths_px(corners_arr)
    if min_e < min_edge_px:
        return None, f"edge_too_small({min_e:.1f}<{min_edge_px:g}px)"
    points = square_points(float(size_mm) / 1000.0)
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        points, corners_arr, k, d, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        return None, "pnp_failed"
    candidates = []
    for r, t in zip(rotations, translations):
        if not np.isfinite(r).all() or not np.isfinite(t).all():
            continue
        r_ref, t_ref = cv2.solvePnPRefineLM(points, corners_arr, k, d, r.copy(), t.copy())
        rot_mat = cv2.Rodrigues(r_ref)[0]
        if np.any((points @ rot_mat.T + t_ref.reshape(1, 3))[:, 2] <= 0):
            continue
        proj = cv2.projectPoints(points, r_ref, t_ref, k, d)[0].reshape(4, 2)
        err = float(np.sqrt(np.mean(np.sum((proj - corners_arr) ** 2, axis=1))))
        candidates.append((err, r_ref.reshape(3), t_ref.reshape(3), rot_mat))
    if not candidates:
        return None, "pnp_no_positive_depth"
    candidates.sort(key=lambda item: item[0])
    best_err, best_r, best_t, best_rot = candidates[0]
    if best_err > max_reproj_px:
        return None, f"reproj_too_large({best_err:.2f}>{max_reproj_px:g}px)"
    ambiguous = len(candidates) > 1 and candidates[1][0] <= max(0.15, best_err * 1.2)
    alt_rot = candidates[1][3] if len(candidates) > 1 else None
    alt_err = float(candidates[1][0]) if len(candidates) > 1 else None
    return (
        TagPose(
            tag_id=int(tag_id),
            rvec=best_r,
            tvec=best_t,
            rotation_c_t=best_rot,
            error_px=best_err,
            ambiguous=ambiguous,
            min_edge_px=min_e,
            mean_edge_px=mean_e,
            corners=corners_arr,
            alt_rotation_c_t=alt_rot,
            alt_error_px=alt_err,
        ),
        "ambiguous" if ambiguous else "ok",
    )


class OpenCVAprilTagDetector:
    name = "opencv"

    def __init__(self) -> None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def detect(self, rgb: np.ndarray) -> list[tuple[int, np.ndarray]]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        corners, ids, _ = self.detector.detectMarkers(gray)
        return [] if ids is None else [(int(i), c.reshape(4, 2)) for i, c in zip(ids.flatten(), corners)]

    def close(self) -> None:
        pass


class AprilTag3Detector:
    name = "apriltag3"

    def __init__(self, *, decimate: float = 1.0, decode_sharpening: float = 0.25) -> None:
        from pupil_apriltags import Detector as NativeDetector

        self.native = NativeDetector(
            families="tag36h11",
            nthreads=2,
            quad_decimate=float(decimate),
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=float(decode_sharpening),
        )
        # Workaround for pupil-apriltags 1.0.4.post11 casting decode_sharpening to int in __init__.
        self.native.tag_detector_ptr.contents.decode_sharpening = float(decode_sharpening)

    def detect(self, rgb: np.ndarray) -> list[tuple[int, np.ndarray]]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        # Fixed corner permutation matching OpenCV's tag36h11 canonical basis (+x right, +y up, +z front).
        return [
            (int(tag.tag_id), np.asarray(tag.corners, dtype=float)[[1, 0, 3, 2]])
            for tag in self.native.detect(gray, estimate_tag_pose=False)
        ]

    def close(self) -> None:
        native = getattr(self, "native", None)
        if native is not None and getattr(native, "tag_detector_ptr", None) is not None:
            native.libc.apriltag_detector_destroy.restype = None
            native.libc.apriltag_detector_destroy(native.tag_detector_ptr)
            native.tag_detector_ptr = None
            for family in native.tag_families.values():
                native.libc.tag36h11_destroy.restype = None
                native.libc.tag36h11_destroy(family)
            native.tag_families.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def create_detector(name: str = "apriltag3", *, decimate: float = 1.0, decode_sharpening: float = 0.25):
    key = str(name).strip().lower()
    if key in ("apriltag3", "pupil", "pupil_apriltags"):
        try:
            return AprilTag3Detector(decimate=decimate, decode_sharpening=decode_sharpening)
        except ImportError:
            return OpenCVAprilTagDetector()
    if key in ("opencv", "aruco"):
        return OpenCVAprilTagDetector()
    raise ValueError(f"未知 AprilTag 检测器：{name}")


def detect_tags_in_frame(
    rgb: np.ndarray,
    detector,
    k: np.ndarray,
    d: np.ndarray,
    tag_sizes_mm: dict[int, float],
    *,
    min_edge_px: float = 16.0,
    max_reproj_px: float = 3.0,
) -> dict[int, dict]:
    """Detect configured tags in one RGB frame; rejects duplicate IDs cleanly."""
    raw = detector.detect(rgb)
    counts: dict[int, int] = {}
    for tid, _ in raw:
        counts[tid] = counts.get(tid, 0) + 1
    results: dict[int, dict] = {}
    for tid, corners in raw:
        if tid not in tag_sizes_mm:
            continue
        if counts[tid] > 1:
            results[tid] = {"tag_id": tid, "valid": False, "reason": "duplicate_id"}
            continue
        pose, status = estimate_tag_pose(
            tid,
            corners,
            tag_sizes_mm[tid],
            k,
            d,
            min_edge_px=min_edge_px,
            max_reproj_px=max_reproj_px,
        )
        if pose is None:
            results[tid] = {"tag_id": tid, "valid": False, "reason": status}
        else:
            results[tid] = {
                "tag_id": tid,
                "valid": True,
                "status": status,
                "ambiguous": bool(pose.ambiguous),
                "error_px": float(pose.error_px),
                "min_edge_px": float(pose.min_edge_px),
                "mean_edge_px": float(pose.mean_edge_px),
                "tvec_m": pose.tvec.tolist(),
                "rvec": pose.rvec.tolist(),
                "R_camera_from_tag": pose.rotation_c_t.tolist(),
                "alt_R_camera_from_tag": None if pose.alt_rotation_c_t is None else pose.alt_rotation_c_t.tolist(),
                "alt_error_px": pose.alt_error_px,
                "corners_px": pose.corners.tolist(),
            }
    return results


def detect_session_apriltags(
    session_dir: Path,
    *,
    tag_sizes_mm: dict[int, float] | None = None,
    detector_name: str = "apriltag3",
    decimate: float = 1.0,
    min_edge_px: float = 16.0,
    max_reproj_px: float = 3.0,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Batch-detect AprilTags across all saved RGB frames of a WT901 fusion session."""
    session = Path(session_dir)
    out = output_path or (session / "apriltag.jsonl")
    if out.is_file() and not overwrite:
        return out
    calib_path = session / "camera_calibration.json"
    cam_jsonl = session / "camera.jsonl"
    if not calib_path.is_file() or not cam_jsonl.is_file():
        raise FileNotFoundError(f"会话缺少 camera_calibration.json 或 camera.jsonl：{session}")
    calibration = json.loads(calib_path.read_text(encoding="utf-8"))
    sizes = (
        {int(k): float(v) for k, v in tag_sizes_mm.items()}
        if tag_sizes_mm is not None
        else {tid: DEFAULT_TAG_SIZE_MM for tid in DEFAULT_PART_TO_TAG_ID.values()}
    )
    detector = create_detector(detector_name, decimate=decimate)
    k = d = None
    try:
        with cam_jsonl.open(encoding="utf-8") as src, out.open("w", encoding="utf-8") as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                frame_rel = row.get("frame")
                frame_path = session / frame_rel
                bgr = cv2.imread(str(frame_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if k is None:
                    k, d = camera_model(calibration, rgb.shape)
                tags = detect_tags_in_frame(
                    rgb,
                    detector,
                    k,
                    d,
                    sizes,
                    min_edge_px=min_edge_px,
                    max_reproj_px=max_reproj_px,
                )
                record = {
                    "captured_mono_ns": int(row["captured_mono_ns"]),
                    "frame": frame_rel,
                    "detector": detector.name,
                    "tags": {str(tid): val for tid, val in tags.items()},
                }
                dst.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        detector.close()
    return out
