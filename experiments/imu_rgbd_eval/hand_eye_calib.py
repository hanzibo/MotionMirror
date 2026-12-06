#!/usr/bin/env python3
"""Stage 0: Independent small-amplitude AX=XB hand-eye calibration for Tag-to-IMU R_ST.

Because each 80x80 mm AprilTag is rigidly glued to a WT901 IMU at an arbitrary
in-plane/out-of-plane angle:
    R_CT(t) = Q @ R_WS(t) @ R_ST
For any two nearby frames (t_a, t_b) in a short capture (10-20 s, negligible gyro drift):
    A_ab = R_WS(t_a)^T R_WS(t_b)
    B_ab = R_CT(t_a)^T R_CT(t_b)
    => A_ab @ R_ST = R_ST @ B_ab
    => log(A_ab) = R_ST @ log(B_ab)
Camera-to-world Q cancels identically: R_ST is calibrated completely independently of
wearing calibration and RGB-D fusion calibration, and only needs gentle ~25-35 deg
rotations facing the camera (zero self-occlusion).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "OptUSBProj-ubuntu"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from apriltag_ref import (  # noqa: E402
    DEFAULT_PART_TO_TAG_ID,
    DEFAULT_TAG_SIZE_MM,
    axis_mapping_to_matrix,
    detect_session_apriltags,
    nearest_orthogonal_mapping,
    project_so3,
    rotation_angle_deg,
)


@dataclass
class HandEyeResult:
    part: str
    device_id: str
    tag_id: int
    size_mm: float
    R_sensor_from_tag: np.ndarray
    nearest_axis_mapping: tuple[str, str, str]
    gluing_misalignment_deg: float
    pair_count: int
    valid_frame_count: int
    median_residual_deg: float
    p90_residual_deg: float
    excitation_singular_values: list[float]
    accepted: bool
    reason: str
    method: str = "ax_xb_svd_irls"

    def to_dict(self) -> dict:
        return {
            "part": self.part,
            "device_id": self.device_id,
            "tag_id": int(self.tag_id),
            "size_mm": float(self.size_mm),
            "R_sensor_from_tag": self.R_sensor_from_tag.tolist(),
            "nearest_axis_mapping": list(self.nearest_axis_mapping),
            "gluing_misalignment_deg": float(self.gluing_misalignment_deg),
            "pair_count": int(self.pair_count),
            "valid_frame_count": int(self.valid_frame_count),
            "median_residual_deg": float(self.median_residual_deg),
            "p90_residual_deg": float(self.p90_residual_deg),
            "excitation_singular_values": [float(v) for v in self.excitation_singular_values],
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "method": self.method,
        }


def solve_hand_eye_rotation(
    timestamps_ns: np.ndarray,
    imu_rotations_ws: np.ndarray,
    tag_rotations_ct: np.ndarray,
    *,
    min_dt_s: float = 0.25,
    max_dt_s: float = 2.5,
    min_rot_deg: float = 10.0,
    max_pairs: int = 800,
    huber_deg: float = 3.0,
) -> tuple[np.ndarray, dict]:
    """Solve R_ST from synchronized (R_WS, R_CT) sequences via rotational AX=XB + IRLS."""
    t_ns = np.asarray(timestamps_ns, dtype=np.int64)
    r_ws = np.asarray(imu_rotations_ws, dtype=float)
    r_ct = np.asarray(tag_rotations_ct, dtype=float)
    n = len(t_ns)
    if n < 6 or r_ws.shape != (n, 3, 3) or r_ct.shape != (n, 3, 3):
        raise ValueError("有效同步帧不足（至少需要 6 帧）")

    # Build informative frame pairs with non-trivial rotation and short dt (minimal gyro drift).
    raw_pairs = []
    stride = max(1, n // 90)
    indices = list(range(0, n, stride))
    for idx_i, i in enumerate(indices):
        for j in indices[idx_i + 1 :]:
            dt_s = (t_ns[j] - t_ns[i]) / 1e9
            if dt_s < min_dt_s:
                continue
            if dt_s > max_dt_s:
                break
            a_mat = r_ws[i].T @ r_ws[j]
            b_mat = r_ct[i].T @ r_ct[j]
            w_s = Rotation.from_matrix(project_so3(a_mat)).as_rotvec()
            w_t = Rotation.from_matrix(project_so3(b_mat)).as_rotvec()
            ang_s = math.degrees(float(np.linalg.norm(w_s)))
            ang_t = math.degrees(float(np.linalg.norm(w_t)))
            if ang_s < min_rot_deg or ang_t < min_rot_deg:
                continue
            # Reject gross angle-magnitude mismatches (e.g., IPPE planar flip or bad sync).
            if abs(ang_s - ang_t) > max(8.0, 0.35 * max(ang_s, ang_t)):
                continue
            raw_pairs.append((w_s, w_t))

    if len(raw_pairs) < 8:
        raise ValueError(
            f"有效旋转对不足（仅 {len(raw_pairs)} 对；需要至少 8 对 >= {min_rot_deg:g}° 的清晰转动）"
        )
    if len(raw_pairs) > max_pairs:
        step = len(raw_pairs) / max_pairs
        raw_pairs = [raw_pairs[int(k * step)] for k in range(max_pairs)]

    ws_mat = np.array([p[0] for p in raw_pairs], dtype=float)  # (M, 3)
    wt_mat = np.array([p[1] for p in raw_pairs], dtype=float)  # (M, 3)

    # Check 2+ independent rotation axes via SVD of unit rotation axes.
    wt_unit = wt_mat / np.linalg.norm(wt_mat, axis=1, keepdims=True)
    _, sv, _ = np.linalg.svd(wt_unit, full_matrices=False)
    sv_ratio = float(sv[1] / max(sv[0], 1e-9)) if len(sv) >= 2 else 0.0
    if sv_ratio < 0.22:
        raise ValueError(
            f"旋转轴激励不足（第二/第一奇异值比={sv_ratio:.2f}<0.22）；"
            "请做至少两个不共线方向的小幅转动（如俯仰 + 左右摆动/滚转）"
        )

    # Wahba / Kabsch SVD with Huber IRLS on angular direction residuals.
    weights = np.ones(len(raw_pairs), dtype=float)
    r_st = np.eye(3)
    delta_rad = math.radians(max(0.5, huber_deg))
    for _ in range(15):
        h = (ws_mat * weights[:, None]).T @ wt_mat
        r_next = project_so3(h)
        pred_ws = (r_next @ wt_mat.T).T
        res_vec = np.linalg.norm(pred_ws - ws_mat, axis=1)
        weights = np.where(res_vec <= delta_rad, 1.0, delta_rad / np.maximum(res_vec, 1e-6))
        if rotation_angle_deg(r_st, r_next) < 1e-4:
            r_st = r_next
            break
        r_st = r_next

    # Compute interpretable per-pair rotation-axis / rotation-vector residuals in degrees.
    pred_ws = (r_st @ wt_mat.T).T
    residuals_deg = np.degrees(np.linalg.norm(pred_ws - ws_mat, axis=1))
    median_deg = float(np.median(residuals_deg))
    p90_deg = float(np.percentile(residuals_deg, 90))
    return r_st, {
        "pair_count": len(raw_pairs),
        "median_residual_deg": median_deg,
        "p90_residual_deg": p90_deg,
        "excitation_singular_values": [float(x) for x in sv],
        "sv2_over_sv1": sv_ratio,
    }


def calibrate_session_hand_eye(
    session_dir: Path,
    *,
    part_to_tag_id: dict[str, int] | None = None,
    tag_sizes_mm: dict[int, float] | None = None,
    parts: list[str] | None = None,
    detector_name: str = "apriltag3",
    min_edge_px: float = 20.0,
    max_reproj_px: float = 1.5,
    reject_ambiguous: bool = True,
    use_live_runtime: bool = True,
) -> dict:
    """Run Stage 0 hand-eye calibration on a WT901 recorded session."""
    from optusbproj_ubuntu.analysis_context import AnalysisContext
    from optusbproj_ubuntu.rgbd_fusion import load_live_series, load_six_axis

    session = Path(session_dir)
    context = AnalysisContext(session)
    manifest = context.manifest
    assignments = manifest.get("assignments_at_start", {})
    mapping = dict(DEFAULT_PART_TO_TAG_ID if part_to_tag_id is None else part_to_tag_id)
    sizes = {
        int(tid): float((tag_sizes_mm or {}).get(int(tid), (tag_sizes_mm or {}).get(str(tid), DEFAULT_TAG_SIZE_MM)))
        for tid in mapping.values()
    }
    target_parts = list(parts) if parts else [p for p in mapping if assignments.get(p)]
    if not target_parts:
        raise ValueError("录制会话中没有已分配设备的目标上肢部位")

    tag_jsonl = detect_session_apriltags(
        session,
        tag_sizes_mm=sizes,
        detector_name=detector_name,
        overwrite=False,
    )
    tag_rows = [json.loads(line) for line in tag_jsonl.open(encoding="utf-8") if line.strip()]
    origin = int(manifest["started_mono_ns"])
    neutral_ns = (origin, origin + 2_000_000_000)

    results = {}
    for part in target_parts:
        device_id = assignments.get(part)
        tag_id = int(mapping[part])
        size_mm = float(sizes[tag_id])
        if not device_id:
            results[part] = HandEyeResult(
                part, "", tag_id, size_mm, np.eye(3), ("+X", "+Y", "+Z"), 0.0,
                0, 0, 999.0, 999.0, [], False, "部位未分配 IMU 设备"
            ).to_dict()
            continue
        try:
            if use_live_runtime and (session / "runtime_pose.jsonl").is_file():
                series, _, _, _ = load_live_series(session, device_id, neutral_ns, context=context)
            else:
                series, _, _, _ = load_six_axis(session, device_id, neutral_ns=neutral_ns)
            ts_list, ws_list, ct_list = [], [], []
            for row in tag_rows:
                tag_info = row.get("tags", {}).get(str(tag_id))
                if not tag_info or not tag_info.get("valid"):
                    continue
                if reject_ambiguous and tag_info.get("ambiguous"):
                    continue
                if float(tag_info.get("min_edge_px", 0.0)) < min_edge_px:
                    continue
                if float(tag_info.get("error_px", 999.0)) > max_reproj_px:
                    continue
                stamp = int(row["captured_mono_ns"])
                r_ws = series.at(stamp)
                if r_ws is None:
                    continue
                ts_list.append(stamp)
                ws_list.append(r_ws)
                ct_list.append(np.asarray(tag_info["R_camera_from_tag"], dtype=float))

            r_st, stats = solve_hand_eye_rotation(
                np.asarray(ts_list, dtype=np.int64),
                np.asarray(ws_list, dtype=float),
                np.asarray(ct_list, dtype=float),
            )
            labels, _, misalign = nearest_orthogonal_mapping(r_st)
            accepted = bool(stats["median_residual_deg"] <= 3.5 and stats["p90_residual_deg"] <= 7.0)
            reason = (
                "通过"
                if accepted
                else f"手眼残差偏大（中位 {stats['median_residual_deg']:.2f}° / P90 {stats['p90_residual_deg']:.2f}°）"
            )
            results[part] = HandEyeResult(
                part=part,
                device_id=device_id,
                tag_id=tag_id,
                size_mm=size_mm,
                R_sensor_from_tag=r_st,
                nearest_axis_mapping=labels,
                gluing_misalignment_deg=misalign,
                pair_count=stats["pair_count"],
                valid_frame_count=len(ts_list),
                median_residual_deg=stats["median_residual_deg"],
                p90_residual_deg=stats["p90_residual_deg"],
                excitation_singular_values=stats["excitation_singular_values"],
                accepted=accepted,
                reason=reason,
            ).to_dict()
        except Exception as exc:
            results[part] = HandEyeResult(
                part, device_id, tag_id, size_mm, np.eye(3), ("+X", "+Y", "+Z"), 0.0,
                0, 0, 999.0, 999.0, [], False, str(exc)
            ).to_dict()

    return {
        "format": "wt901-apriltag-imu-extrinsics-v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_session": str(session.resolve()),
        "detector": detector_name,
        "parts": results,
    }


def make_manual_extrinsics(
    part_to_tag_id: dict[str, int],
    part_to_device_id: dict[str, str],
    part_to_axis_mapping: dict[str, tuple[str, str, str]],
    *,
    tag_sizes_mm: dict[int, float] | None = None,
) -> dict:
    """Create a discrete 90-degree manual fallback extrinsics bundle."""
    parts = {}
    for part, tag_id in part_to_tag_id.items():
        mapping = tuple(part_to_axis_mapping[part])
        r_st = axis_mapping_to_matrix(mapping)
        size_mm = float((tag_sizes_mm or {}).get(int(tag_id), DEFAULT_TAG_SIZE_MM))
        parts[part] = HandEyeResult(
            part=part,
            device_id=str(part_to_device_id.get(part, "")),
            tag_id=int(tag_id),
            size_mm=size_mm,
            R_sensor_from_tag=r_st,
            nearest_axis_mapping=mapping,
            gluing_misalignment_deg=0.0,
            pair_count=0,
            valid_frame_count=0,
            median_residual_deg=0.0,
            p90_residual_deg=0.0,
            excitation_singular_values=[],
            accepted=True,
            reason="手动90°离散轴映射（不含手工粘贴微偏角）",
            method="manual_discrete_90deg",
        ).to_dict()
    return {
        "format": "wt901-apriltag-imu-extrinsics-v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_session": None,
        "detector": "manual",
        "parts": parts,
    }


def save_extrinsics(bundle: dict, output_path: Path, *, merge_existing: bool = True) -> Path:
    """Save extrinsics JSON, optionally preserving previously calibrated parts."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if merge_existing and out.is_file():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            merged_parts = dict(old.get("parts", {}))
            for part, data in bundle.get("parts", {}).items():
                if data.get("accepted") or part not in merged_parts:
                    merged_parts[part] = data
            bundle = {**bundle, "parts": merged_parts}
        except Exception:
            pass
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: 独立小幅运动手眼标定 Tag-to-IMU R_ST")
    parser.add_argument("session", type=Path, help="短时手眼标定录制目录（含 imu.csv / camera.jsonl / frames）")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "hardware" / "tag_imu_extrinsics.json",
        help="输出外参 JSON 路径",
    )
    parser.add_argument("--parts", nargs="*", default=None, help="只标定指定部位（默认全部已分配部位）")
    parser.add_argument("--detector", default="apriltag3", choices=("apriltag3", "opencv"))
    parser.add_argument("--raw-imu", action="store_true", help="强制从 imu.csv 重新积分而非读取 runtime_pose.jsonl")
    parser.add_argument("--no-merge", action="store_true", help="覆盖而非合并已有外参文件")
    args = parser.parse_args()

    bundle = calibrate_session_hand_eye(
        args.session,
        parts=args.parts,
        detector_name=args.detector,
        use_live_runtime=not args.raw_imu,
    )
    saved = save_extrinsics(bundle, args.output, merge_existing=not args.no_merge)
    print(f"已保存 Tag-IMU 手眼外参：{saved}")
    for part, data in bundle["parts"].items():
        print(
            f"  {part:16s} Tag {data['tag_id']} IMU {data['device_id']:>6s} | "
            f"accepted={data['accepted']} | mapping={data['nearest_axis_mapping']} "
            f"(粘歪 {data['gluing_misalignment_deg']:.2f}°) | "
            f"residual={data['median_residual_deg']:.2f}°/{data['p90_residual_deg']:.2f}° | {data['reason']}"
        )


if __name__ == "__main__":
    main()
