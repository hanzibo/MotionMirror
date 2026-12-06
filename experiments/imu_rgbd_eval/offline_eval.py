#!/usr/bin/env python3
"""Stage 3: Causal 4-condition offline evaluation & periodic-checkpoint drift analysis.

Evaluates the exact same recorded IMU + RGB-D session under:
  1. imu_only       — 6-axis gyro+gravity propagation (no visual updates)
  2. rgbd_only      — direct RGB-D segment directions (reported with missing rate)
  3. ungated_fusion — quality/observability/consistency gates disabled, same dynamics
  4. gated_fusion   — full reliability-gated visual heading correction
Plus optional single-family gate ablations and multi-participant bootstrap aggregation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "OptUSBProj-ubuntu"
for _p in (REPO_ROOT, PKG_ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apriltag_ref import (  # noqa: E402
    DEFAULT_PART_TO_TAG_ID,
    DEFAULT_TAG_SIZE_MM,
    angle_deg,
    camera_model,
    detect_session_apriltags,
    estimate_tag_pose,
    project_so3,
    robust_mean_rotation,
    rotation_angle_deg,
    swing_twist_about_axis,
    unit,
)


MAIN_CONDITIONS = ("imu_only", "rgbd_only", "ungated_fusion", "gated_fusion")
ABLATION_CONDITIONS = (
    "gated_fusion_unlimited",
    "ablation_no_visual_quality",
    "ablation_no_observability",
    "ablation_no_consistency",
)


@dataclass(frozen=True)
class GatePolicy:
    name: str
    use_visual_updates: bool = True
    rgbd_only: bool = False
    check_visual_quality: bool = True
    check_observability: bool = True
    check_consistency: bool = True
    min_confidence: float = 0.6
    min_support: float = 0.7
    max_length_rel_err: float = 0.25
    min_horizontal_norm: float = 0.35
    max_tilt_diff_deg: float = 15.0
    max_innovation_deg: float = 30.0
    min_innovation_deg: float = 1.0
    tau_s: float = 3.0
    max_rate_deg_s: float = 3.0
    max_offset_deg: float | None = 30.0
    max_visual_age_ms: float = 500.0


def build_policies(params: dict, *, include_ablations: bool = False) -> list[GatePolicy]:
    common = dict(
        min_confidence=float(params.get("min_keypoint_confidence", 0.6)),
        min_support=float(params.get("min_depth_support", 0.7)),
        max_length_rel_err=float(params.get("max_bone_length_rel_err", 0.25)),
        min_horizontal_norm=float(params.get("min_horizontal_norm", 0.35)),
        max_tilt_diff_deg=float(params.get("max_tilt_diff_deg", 15.0)),
        max_innovation_deg=float(params.get("max_innovation_deg", 30.0)),
        min_innovation_deg=float(params.get("min_innovation_deg", 1.0)),
        tau_s=float(params.get("tau_s", 3.0)),
        max_rate_deg_s=float(params.get("max_rate_deg_s", 3.0)),
        max_offset_deg=float(params.get("max_offset_deg", 30.0)),
        max_visual_age_ms=float(params.get("max_visual_age_ms", 500.0)),
    )
    policies = [
        GatePolicy(name="imu_only", use_visual_updates=False, **common),
        GatePolicy(name="rgbd_only", use_visual_updates=False, rgbd_only=True, **common),
        GatePolicy(
            name="ungated_fusion",
            use_visual_updates=True,
            check_visual_quality=False,
            check_observability=False,
            check_consistency=False,
            **common,
        ),
        GatePolicy(name="gated_fusion", use_visual_updates=True, **common),
    ]
    if include_ablations:
        unlimited_common = dict(common, max_offset_deg=None)
        policies.extend(
            [
                GatePolicy(name="gated_fusion_unlimited", use_visual_updates=True, **unlimited_common),
                GatePolicy(name="ablation_no_visual_quality", check_visual_quality=False, **common),
                GatePolicy(name="ablation_no_observability", check_observability=False, **common),
                GatePolicy(name="ablation_no_consistency", check_consistency=False, **common),
            ]
        )
    return policies


def extract_visual_direction(
    row: dict,
    part: str,
    expected_length: float | None,
    policy: GatePolicy,
) -> tuple[np.ndarray | None, str]:
    from optusbproj_ubuntu.rgbd_fusion import ARM_SEGMENTS

    a, b = ARM_SEGMENTS[part]
    valid = row.get("valid") or []
    if len(valid) <= max(a, b) or not valid[a] or not valid[b]:
        return None, "invalid_endpoints"
    xyz = np.asarray(row["points_camera_m"], dtype=float)
    if xyz.shape[0] <= max(a, b) or not np.isfinite(xyz[[a, b]]).all():
        return None, "non_finite_endpoints"
    d = xyz[b] - xyz[a]
    length = float(np.linalg.norm(d))
    if not np.isfinite(length) or length < 0.08:
        return None, "degenerate_bone_length"
    if policy.check_visual_quality:
        indices = (5, 6, 7, 8, 9, 10, 11, 12)
        conf = row.get("confidence") or []
        if len(conf) > max(indices[a], indices[b]):
            if min(float(conf[indices[a]]), float(conf[indices[b]])) < policy.min_confidence:
                return None, "low_keypoint_confidence"
        supp = row.get("support") or []
        if len(supp) > max(a, b):
            if min(float(supp[a]), float(supp[b])) < policy.min_support:
                return None, "low_depth_support"
        if expected_length is not None and expected_length > 0:
            if abs(length / expected_length - 1.0) > policy.max_length_rel_err:
                return None, "bone_length_outlier"
    return unit(d), "ok"


class PolicyHeadingCorrector:
    """Parameterized causal heading corrector supporting gated, ungated & ablation policies."""

    def __init__(self, up_camera: np.ndarray, policy: GatePolicy) -> None:
        self.up = unit(up_camera)
        self.policy = policy
        self.offset_rad = 0.0
        self.last_update_s: float | None = None
        self.limit_reached = False
        self.bound_exceeded_count = 0

    def rotation(self) -> np.ndarray:
        return Rotation.from_rotvec(self.up * math.remainder(self.offset_rad, 2.0 * math.pi)).as_matrix()

    def update(
        self,
        time_s: float,
        predicted_direction: np.ndarray,
        observed_direction: np.ndarray,
    ) -> tuple[bool, str, float | None]:
        if self.last_update_s is not None and time_s <= self.last_update_s:
            return False, "out_of_order_timestamp", None
        dt = 0.1 if self.last_update_s is None else min(0.25, time_s - self.last_update_s)
        self.last_update_s = time_s

        p = unit(self.rotation() @ unit(predicted_direction))
        d = unit(observed_direction)
        ph = p - self.up * float(p @ self.up)
        dh = d - self.up * float(d @ self.up)
        ph_norm = float(np.linalg.norm(ph))
        dh_norm = float(np.linalg.norm(dh))
        if min(ph_norm, dh_norm) < 1e-6:
            return False, "degenerate_vertical", None
        if self.policy.check_observability and min(ph_norm, dh_norm) < self.policy.min_horizontal_norm:
            return False, "near_vertical_unobservable", None

        tilt_diff = abs(
            math.asin(float(np.clip(p @ self.up, -1.0, 1.0)))
            - math.asin(float(np.clip(d @ self.up, -1.0, 1.0)))
        )
        if self.policy.check_consistency and tilt_diff > math.radians(self.policy.max_tilt_diff_deg):
            return False, "tilt_disagreement", None

        ph_u, dh_u = ph / ph_norm, dh / dh_norm
        innovation = math.atan2(float(self.up @ np.cross(ph_u, dh_u)), float(ph_u @ dh_u))
        innov_deg = math.degrees(innovation)

        if self.policy.check_consistency:
            if abs(innovation) > math.radians(self.policy.max_innovation_deg):
                return False, "innovation_too_large", innov_deg
            if abs(innovation) < math.radians(self.policy.min_innovation_deg):
                return False, "deadband", innov_deg

        alpha = 1.0 if self.policy.tau_s <= 0 else (1.0 - math.exp(-dt / self.policy.tau_s))
        max_step = math.radians(self.policy.max_rate_deg_s) * dt
        delta = float(np.clip(alpha * innovation, -max_step, max_step))
        candidate = self.offset_rad + delta
        if self.policy.max_offset_deg is not None:
            max_off = math.radians(self.policy.max_offset_deg)
            if abs(candidate) > max_off:
                self.limit_reached = True
                self.bound_exceeded_count += 1
                return False, "cumulative_bound_reached", innov_deg

        self.offset_rad = candidate
        self.limit_reached = False
        return True, "applied", innov_deg


def load_phase_intervals(session_dir: Path) -> dict[str, list[dict]]:
    """Parse phase_markers.jsonl into paired intervals: checkpoint, occlusion, recovery, near_vertical."""
    path = session_dir / "phase_markers.jsonl"
    intervals: dict[str, list[dict]] = {
        "checkpoint": [],
        "occlusion": [],
        "recovery": [],
        "near_vertical": [],
        "motion_unobstructed": [],
    }
    if not path.is_file():
        return intervals
    open_starts: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            phase = str(row.get("phase", ""))
            if phase.endswith("_start"):
                base = phase[: -len("_start")]
                open_starts[base] = row
            elif phase.endswith("_end"):
                base = phase[: -len("_end")]
                start = open_starts.pop(base, None)
                if start is not None and base in intervals:
                    intervals[base].append(
                        {
                            "id": (start.get("extra") or {}).get("step_id") or f"{base}_{len(intervals[base])}",
                            "label": start.get("label", ""),
                            "start_ns": int(start["mono_ns"]),
                            "end_ns": int(row["mono_ns"]),
                            "start_s": float(start.get("elapsed_s", 0.0)),
                            "end_s": float(row.get("elapsed_s", 0.0)),
                        }
                    )
    return intervals


def _load_calibration_bundle(session_dir: Path, manifest: dict, calibration_json: Path | None) -> tuple[dict, np.ndarray]:
    """Load per-part Q, bone_axis_sensor, bone_length_m, and camera_up."""
    if calibration_json is not None and calibration_json.is_file():
        raw = json.loads(calibration_json.read_text(encoding="utf-8"))
        cam = raw.get("camera", raw)
        up_c = unit(cam["camera_up"])
        return cam.get("parts", {}), up_c

    fusion_start = manifest.get("fusion_at_start") or {}
    if fusion_start:
        parts = {}
        up_candidates = []
        for part, entry in fusion_start.items():
            cal = entry.get("calibration", entry)
            parts[part] = cal
            if "Q_camera_from_imu_world" in cal and "up_world" in cal:
                q = np.asarray(cal["Q_camera_from_imu_world"], dtype=float)
                up_candidates.append(unit(q @ unit(cal["up_world"])))
        if up_candidates:
            return parts, unit(np.mean(up_candidates, axis=0))
    raise ValueError(
        "会话 manifest.json 中缺少 fusion_at_start 标定，请传入 --calibration 指向联合标定 report.json"
    )


def _compute_recovery_time(
    records: list[dict],
    occ_end_ns: int,
    *,
    threshold_deg: float = 10.0,
    hold_s: float = 1.0,
    horizon_s: float = 30.0,
) -> dict:
    """Operational recovery criterion: first time post-occlusion staying < threshold_deg for hold_s."""
    window = [
        r
        for r in records
        if occ_end_ns <= r["captured_mono_ns"] <= occ_end_ns + int(horizon_s * 1e9)
        and r.get("dir_error_deg") is not None
    ]
    if not window:
        return {"recovered": False, "recovery_time_s": None, "reason": "no_valid_reference_in_window"}
    hold_ns = int(hold_s * 1e9)
    streak_start = None
    for idx, rec in enumerate(window):
        err = rec["dir_error_deg"]
        if err < threshold_deg:
            if streak_start is None:
                streak_start = rec["captured_mono_ns"]
            if rec["captured_mono_ns"] - streak_start >= hold_ns:
                return {
                    "recovered": True,
                    "recovery_time_s": float((streak_start - occ_end_ns) / 1e9),
                    "reason": "ok",
                }
        else:
            streak_start = None
    return {
        "recovered": False,
        "recovery_time_s": None,
        "min_error_deg": float(min(r["dir_error_deg"] for r in window)),
        "reason": "threshold_not_maintained",
    }


def _summary_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median_deg": None, "mean_deg": None, "p90_deg": None, "iqr_deg": None}
    arr = np.asarray(values, dtype=float)
    q25, q50, q75, q90 = np.percentile(arr, [25, 50, 75, 90])
    return {
        "n": int(len(arr)),
        "median_deg": float(q50),
        "mean_deg": float(np.mean(arr)),
        "p90_deg": float(q90),
        "iqr_deg": float(q75 - q25),
    }


def evaluate_session(
    session_dir: Path,
    output_dir: Path,
    *,
    config_path: Path | None = None,
    extrinsics_path: Path | None = None,
    calibration_json: Path | None = None,
    include_ablations: bool = False,
    use_live_runtime: bool = True,
    force_redetect: bool = False,
    r_rgbd_from_ref: np.ndarray | None = None,
) -> dict:
    """Run full causal evaluation on one recorded session and write JSON/JSONL artifacts."""
    from optusbproj_ubuntu.analysis_context import AnalysisContext
    from optusbproj_ubuntu.rgbd_fusion import load_live_series, load_six_axis

    session = Path(session_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = {}
    if config_path and Path(config_path).is_file():
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tag_cfg = cfg.get("apriltag", {})
    fusion_params = cfg.get("fusion_frozen_params", {})
    recovery_cfg = cfg.get("recovery_criterion", {})

    context = AnalysisContext(session)
    manifest = context.manifest
    sess_tag_cfg = manifest.get("apriltag_config") or {}
    part_to_tag = sess_tag_cfg.get("part_to_tag_id") or tag_cfg.get("part_to_tag_id") or DEFAULT_PART_TO_TAG_ID
    raw_sizes = sess_tag_cfg.get("tag_sizes_mm") or tag_cfg.get("tag_sizes_mm") or {}
    default_size = float(sess_tag_cfg.get("default_size_mm", tag_cfg.get("default_size_mm", DEFAULT_TAG_SIZE_MM)))
    sizes = {
        int(tid): float(raw_sizes.get(int(tid), raw_sizes.get(str(tid), default_size)))
        for tid in part_to_tag.values()
    }
    detector_name = str(sess_tag_cfg.get("detector", tag_cfg.get("detector", "apriltag3")))
    eval_q = tag_cfg.get("eval_quality", {})
    min_edge_eval = float(eval_q.get("min_edge_px", 24.0))
    max_reproj_eval = float(eval_q.get("max_reproj_px", 1.5))
    reject_ambig = bool(eval_q.get("reject_ambiguous", True))
    cp_max_gyro_dps = float(eval_q.get("checkpoint_max_gyro_dps", 15.0))

    # Load or run AprilTag detection cache (read-only optical reference).
    tag_jsonl = session / "apriltag.jsonl"
    if not tag_jsonl.is_file() or force_redetect:
        detect_session_apriltags(
            session,
            tag_sizes_mm=sizes,
            detector_name=detector_name,
            overwrite=force_redetect,
        )
    tags_by_stamp: dict[int, dict] = {}
    with tag_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            tags_by_stamp[int(row["captured_mono_ns"])] = row.get("tags", {})

    # Optional external camera rotation (default Identity for single Orbbec Gemini 336L).
    r_cam_align = np.eye(3) if r_rgbd_from_ref is None else project_so3(r_rgbd_from_ref)

    # Load Stage 0 hardware R_ST extrinsics if available.
    ext_parts = {}
    if extrinsics_path and Path(extrinsics_path).is_file():
        ext_parts = json.loads(Path(extrinsics_path).read_text(encoding="utf-8")).get("parts", {})

    cal_parts, up_camera = _load_calibration_bundle(session, manifest, calibration_json)
    intervals = load_phase_intervals(session)
    checkpoints = intervals["checkpoint"]
    occlusions = intervals["occlusion"]
    origin_ns = int(manifest["started_mono_ns"])

    vision_rows = context.vision
    if not vision_rows:
        raise ValueError(f"会话缺少 vision.jsonl：{session}")
    vision_rows = sorted(vision_rows, key=lambda r: int(r["captured_mono_ns"]))

    # Build quick per-device gyro norm lookup from imu.csv for static checkpoint gating.
    gyro_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    imu_csv = session / "imu.csv"
    if imu_csv.is_file():
        import csv

        by_dev: dict[str, list[tuple[int, float]]] = {}
        with imu_csv.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                g = math.sqrt(float(r["gyro_x"]) ** 2 + float(r["gyro_y"]) ** 2 + float(r["gyro_z"]) ** 2)
                by_dev.setdefault(r["device_id"], []).append((int(r["host_recv_mono_ns"]), g))
        for dev, items in by_dev.items():
            items.sort(key=lambda x: x[0])
            gyro_series[dev] = (
                np.array([x[0] for x in items], dtype=np.int64),
                np.array([x[1] for x in items], dtype=float),
            )

    def gyro_at(device_id: str, stamp_ns: int) -> float | None:
        entry = gyro_series.get(device_id)
        if entry is None or len(entry[0]) == 0:
            return None
        ts, vals = entry
        idx = int(np.searchsorted(ts, stamp_ns))
        if idx >= len(ts):
            idx = len(ts) - 1
        elif idx > 0 and abs(ts[idx - 1] - stamp_ns) < abs(ts[idx] - stamp_ns):
            idx -= 1
        if abs(int(ts[idx]) - stamp_ns) > 100_000_000:
            return None
        return float(vals[idx])

    # Load IMU series for all calibrated parts.
    assignments = manifest.get("assignments_at_start", {})
    neutral_ns = (origin_ns, origin_ns + 2_000_000_000)
    imu_data: dict[str, dict] = {}
    for part, cal in cal_parts.items():
        if not cal.get("accepted", True):
            continue
        device_id = cal.get("device_id") or assignments.get(part)
        if not device_id or part not in part_to_tag:
            continue
        if use_live_runtime and (session / "runtime_pose.jsonl").is_file():
            series, up_w, _, _ = load_live_series(session, device_id, neutral_ns, context=context)
        else:
            series, up_w, _, _ = load_six_axis(session, device_id, neutral_ns=neutral_ns)
        q = project_so3(np.asarray(cal["Q_camera_from_imu_world"], dtype=float))
        bone = unit(cal["bone_axis_sensor"])
        bone_len = cal.get("bone_length_m")
        ext = ext_parts.get(part)
        r_st = project_so3(np.asarray(ext["R_sensor_from_tag"], dtype=float)) if (ext and ext.get("accepted")) else None
        imu_data[part] = {
            "device_id": device_id,
            "tag_id": int(part_to_tag[part]),
            "series": series,
            "Q": q,
            "bone": bone,
            "bone_length_m": None if bone_len is None else float(bone_len),
            "R_ST": r_st,
            "up_world": up_w,
        }

    if not imu_data:
        raise ValueError("没有可用的已标定上肢部位进行评估")

    # Optional camera intrinsics for on-the-fly IPPE alt-candidate recovery on cached apriltag.jsonl
    cam_k = cam_d = None
    calib_file = session / "camera_calibration.json"
    if calib_file.is_file():
        try:
            cam_cal = json.loads(calib_file.read_text(encoding="utf-8"))
            intr = cam_cal.get("color_intrinsic") or {}
            if intr.get("width") and intr.get("height"):
                cam_k, cam_d = camera_model(cam_cal, (int(intr["height"]), int(intr["width"]), 3))
        except Exception:
            cam_k = cam_d = None

    # Helper to fetch valid high-quality AprilTag pose with heading-free IPPE gravity-tilt disambiguation.
    # Uses ONLY gravity tilt (accelerometer-stabilized vertical, identical across all 4 conditions)
    # to reject/disambiguate planar-mirror IPPE flips on slightly bowed tags without circularity.
    ippe_stats = {p: {"disambiguated": 0, "tilt_rejected": 0} for p in imu_data}
    up_camera_true_by_part: dict[str, np.ndarray] = {}

    def _raw_tag_entry(part: str, stamp_ns: int) -> tuple[dict | None, str]:
        tid = str(imu_data[part]["tag_id"])
        tags = tags_by_stamp.get(stamp_ns)
        if not tags or tid not in tags:
            return None, "tag_missing"
        info = tags[tid]
        if not info.get("valid"):
            return None, str(info.get("reason", "tag_invalid"))
        if reject_ambig and info.get("ambiguous"):
            return None, "tag_ambiguous"
        if float(info.get("min_edge_px", 0.0)) < min_edge_eval:
            return None, "tag_edge_small"
        if float(info.get("error_px", 999.0)) > max_reproj_eval:
            return None, "tag_reproj_large"
        return info, "ok"

    def _alt_tag_rot(part: str, tag_info: dict) -> tuple[np.ndarray | None, float | None]:
        if tag_info.get("alt_R_camera_from_tag") is not None:
            return (
                r_cam_align @ project_so3(np.asarray(tag_info["alt_R_camera_from_tag"], dtype=float)),
                tag_info.get("alt_error_px"),
            )
        if cam_k is not None and cam_d is not None and tag_info.get("corners_px") is not None:
            tid = int(imu_data[part]["tag_id"])
            pose, _ = estimate_tag_pose(
                tid,
                np.asarray(tag_info["corners_px"], dtype=float),
                sizes[tid],
                cam_k,
                cam_d,
                min_edge_px=min_edge_eval,
                max_reproj_px=max(max_reproj_eval, 3.0),
            )
            if pose is not None and pose.alt_rotation_c_t is not None:
                return r_cam_align @ project_so3(pose.alt_rotation_c_t), pose.alt_error_px
        return None, None

    def valid_tag_rot(part: str, stamp_ns: int, *, r_ws: np.ndarray | None = None, allow_disambig: bool = True) -> tuple[np.ndarray | None, str]:
        tag_info, status = _raw_tag_entry(part, stamp_ns)
        if tag_info is None:
            return None, status
        r_ct = r_cam_align @ project_so3(np.asarray(tag_info["R_camera_from_tag"], dtype=float))
        if not allow_disambig or r_ws is None:
            return r_ct, "ok"
        r_st_eff = imu_data[part].get("R_ST_effective")
        up_true = up_camera_true_by_part.get(part)
        if r_st_eff is None or up_true is None:
            return r_ct, "ok"
        # Pure gravity vector in sensor frame S (depends only on accelerometer tilt, zero heading/fusion!)
        g_sensor = unit(r_ws.T @ imu_data[part]["up_world"])
        g_cam_primary = unit(r_ct @ r_st_eff.T @ g_sensor)
        tilt_err_primary = angle_deg(g_cam_primary, up_true)
        if tilt_err_primary <= 15.0:
            return r_ct, "ok"
        alt_r_ct, alt_err_px = _alt_tag_rot(part, tag_info)
        if alt_r_ct is not None and (alt_err_px is None or float(alt_err_px) <= max(max_reproj_eval, 1.5)):
            g_cam_alt = unit(alt_r_ct @ r_st_eff.T @ g_sensor)
            if angle_deg(g_cam_alt, up_true) <= 12.0:
                ippe_stats[part]["disambiguated"] += 1
                return alt_r_ct, "ippe_disambiguated"
        ippe_stats[part]["tilt_rejected"] += 1
        return None, "tag_ippe_tilt_outlier"

    # Compute per-part CP0 (initial anchor) mean R_CT, mean R_CS_pure, and true hardware gravity vertical in camera frame.
    cp0_window = (
        (checkpoints[0]["start_ns"], checkpoints[0]["end_ns"])
        if checkpoints
        else (origin_ns, origin_ns + 10_000_000_000)
    )
    for part, info in imu_data.items():
        ct_rots, cs_rots, ws_rots = [], [], []
        for row in vision_rows:
            stamp = int(row["captured_mono_ns"])
            if not cp0_window[0] <= stamp <= cp0_window[1]:
                continue
            r_ct, _ = valid_tag_rot(part, stamp, allow_disambig=False)
            r_ws = info["series"].at(stamp)
            if r_ct is not None and r_ws is not None:
                ct_rots.append(r_ct)
                cs_rots.append(info["Q"] @ r_ws)
                ws_rots.append(r_ws)
        if ct_rots:
            mean_ct, _ = robust_mean_rotation(ct_rots)
            mean_cs, _ = robust_mean_rotation(cs_rots)
            mean_ws, _ = robust_mean_rotation(ws_rots)
            info["cp0_R_CT"] = mean_ct
            info["cp0_R_CS"] = mean_cs
            info["cp0_samples"] = len(ct_rots)
            # If R_ST unavailable, anchor tag bone axis & R_ST at CP0 (Method A fallback).
            if info["R_ST"] is None:
                info["R_ST_effective"] = project_so3(mean_cs.T @ mean_ct)
                info["reference_mode"] = "cp0_neutral_anchor"
            else:
                info["R_ST_effective"] = info["R_ST"]
                info["reference_mode"] = "hand_eye_r_st"
            # True physical vertical in camera frame inferred from CP0 static tag + IMU gravity.
            q_tag_cp0 = mean_ct @ info["R_ST_effective"].T @ mean_ws.T
            up_camera_true_by_part[part] = unit(q_tag_cp0 @ info["up_world"])
        else:
            info["cp0_R_CT"] = None
            info["cp0_R_CS"] = None
            info["cp0_samples"] = 0
            info["R_ST_effective"] = info["R_ST"]
            info["reference_mode"] = "hand_eye_r_st" if info["R_ST"] is not None else "unavailable"
            up_camera_true_by_part[part] = up_camera

    # Pre-resolve reference AprilTag poses ONCE identically for all compared conditions!
    resolved_tags: dict[str, dict[int, tuple[np.ndarray | None, str]]] = {p: {} for p in imu_data}
    for part, info in imu_data.items():
        for row in vision_rows:
            stamp = int(row["captured_mono_ns"])
            r_ws = info["series"].at(stamp)
            resolved_tags[part][stamp] = valid_tag_rot(part, stamp, r_ws=r_ws, allow_disambig=True)

    policies = build_policies(fusion_params, include_ablations=include_ablations)
    condition_summaries: dict[str, dict] = {}
    timeline_by_condition: dict[str, dict[str, list[dict]]] = {}

    # Processing duration & source-to-output age diagnostics (condition-independent).
    inf_ms = [float(r["inference_ms"]) for r in vision_rows if r.get("inference_ms") is not None]
    age_ms = [
        float((int(r["completed_mono_ns"]) - int(r["captured_mono_ns"])) / 1e6)
        for r in vision_rows
        if r.get("completed_mono_ns") and r.get("captured_mono_ns")
    ]

    for policy in policies:
        part_results = {}
        pooled_dir_errs = []
        pooled_heading_errs = []
        pooled_cp_dir_errs = []
        pooled_cp_heading_errs = []
        timeline_by_condition[policy.name] = {}

        for part, info in imu_data.items():
            corrector = PolicyHeadingCorrector(up_camera, policy)
            gates = Counter()
            records = []
            rgbd_valid_count = 0
            tag_valid_count = 0

            for row in vision_rows:
                stamp = int(row["captured_mono_ns"])
                completed = int(row.get("completed_mono_ns", stamp))
                t_s = (stamp - origin_ns) / 1e9
                r_ws = info["series"].at(stamp)
                r_ct, tag_reason = resolved_tags[part][stamp]
                if r_ct is not None:
                    tag_valid_count += 1

                # Reference bone direction & orientation from AprilTag (never fed to corrector!).
                ref_dir = None
                ref_r_cs = None
                if r_ct is not None and info["R_ST_effective"] is not None:
                    ref_r_cs = r_ct @ info["R_ST_effective"].T
                    ref_dir = unit(ref_r_cs @ info["bone"])

                # Estimate for current policy (causal: evaluated BEFORE applying current frame's update?
                # Wait: for online fusion, after update completes at completed_mono_ns, the estimate incorporates
                # current frame; we record both causal post-update and offset clearly).
                est_dir = None
                est_r_cs = None
                applied = False
                reason = "imu_only"
                innovation = None

                if policy.rgbd_only:
                    d_obs, reason = extract_visual_direction(row, part, info["bone_length_m"], GatePolicy("raw", check_visual_quality=False))
                    if d_obs is not None:
                        rgbd_valid_count += 1
                        est_dir = d_obs
                    gates[reason] += 1
                else:
                    if r_ws is None:
                        reason = "imu_gap"
                        gates[reason] += 1
                    else:
                        pure_r_cs = info["Q"] @ r_ws
                        pred_dir = unit(pure_r_cs @ info["bone"])
                        if policy.use_visual_updates:
                            obs_age_ms = (completed - stamp) / 1e6
                            if obs_age_ms > policy.max_visual_age_ms or obs_age_ms < 0:
                                reason = "visual_stale_or_future"
                            else:
                                d_obs, v_reason = extract_visual_direction(row, part, info["bone_length_m"], policy)
                                if d_obs is None:
                                    reason = v_reason
                                else:
                                    rgbd_valid_count += 1
                                    applied, reason, innovation = corrector.update(t_s, pred_dir, d_obs)
                        gates[reason] += 1
                        est_r_cs = corrector.rotation() @ pure_r_cs
                        est_dir = unit(est_r_cs @ info["bone"])

                dir_err = angle_deg(est_dir, ref_dir) if (est_dir is not None and ref_dir is not None) else None
                abs_heading_err = None
                abs_tilt_err = None
                abs_so3_err = None
                rel_heading_drift = None
                rel_tilt_drift = None

                if est_r_cs is not None and ref_r_cs is not None:
                    e_abs = est_r_cs @ ref_r_cs.T
                    abs_heading_err, abs_tilt_err = swing_twist_about_axis(e_abs, up_camera)
                    abs_so3_err = rotation_angle_deg(est_r_cs, ref_r_cs)

                if est_r_cs is not None and r_ct is not None and info["cp0_R_CT"] is not None:
                    delta_tag = r_ct @ info["cp0_R_CT"].T
                    delta_est = est_r_cs @ info["cp0_R_CS"].T
                    e_rel = delta_est @ delta_tag.T
                    rel_heading_drift, rel_tilt_drift = swing_twist_about_axis(e_rel, up_camera)

                # Horizontal norm of reference segment (for non-vertical heading error subset).
                ref_horiz = (
                    float(np.linalg.norm(ref_dir - up_camera * float(ref_dir @ up_camera)))
                    if ref_dir is not None
                    else None
                )
                g_dps = gyro_at(info["device_id"], stamp)

                records.append(
                    {
                        "captured_mono_ns": stamp,
                        "time_s": float(t_s),
                        "dir_error_deg": dir_err,
                        "abs_heading_error_deg": abs_heading_err,
                        "abs_tilt_error_deg": abs_tilt_err,
                        "abs_so3_error_deg": abs_so3_err,
                        "rel_heading_drift_deg": rel_heading_drift,
                        "rel_tilt_drift_deg": rel_tilt_drift,
                        "ref_horizontal_norm": ref_horiz,
                        "offset_deg": float(math.degrees(corrector.offset_rad)),
                        "applied": bool(applied),
                        "reason": reason,
                        "innovation_deg": innovation,
                        "tag_reason": tag_reason,
                        "gyro_dps": g_dps,
                    }
                )

            timeline_by_condition[policy.name][part] = records

            # Continuous valid-frame summaries
            all_dir = [r["dir_error_deg"] for r in records if r["dir_error_deg"] is not None]
            nonvert_heading = [
                abs(r["rel_heading_drift_deg"] if r["rel_heading_drift_deg"] is not None else r["abs_heading_error_deg"])
                for r in records
                if (r["rel_heading_drift_deg"] is not None or r["abs_heading_error_deg"] is not None)
                and (r["ref_horizontal_norm"] is None or r["ref_horizontal_norm"] >= 0.35)
            ]
            all_so3 = [r["abs_so3_error_deg"] for r in records if r["abs_so3_error_deg"] is not None]
            pooled_dir_errs.extend(all_dir)
            pooled_heading_errs.extend(nonvert_heading)

            # Tier 1: Periodic Static Checkpoint summaries (CP0..CP5)
            cp_summaries = []
            for cp_idx, cp in enumerate(checkpoints):
                cp_rows = [
                    r
                    for r in records
                    if cp["start_ns"] <= r["captured_mono_ns"] <= cp["end_ns"]
                    and r["dir_error_deg"] is not None
                    and (r["gyro_dps"] is None or r["gyro_dps"] <= cp_max_gyro_dps)
                ]
                entry_rows = [r for r in cp_rows if r["captured_mono_ns"] <= cp["start_ns"] + 1_500_000_000]
                dir_vals = [r["dir_error_deg"] for r in cp_rows]
                entry_dir_vals = [r["dir_error_deg"] for r in entry_rows]
                head_signed = [
                    r["rel_heading_drift_deg"] if r["rel_heading_drift_deg"] is not None else r["abs_heading_error_deg"]
                    for r in cp_rows
                    if (r["rel_heading_drift_deg"] is not None or r["abs_heading_error_deg"] is not None)
                ]
                head_abs = [abs(v) for v in head_signed]
                tilt_vals = [
                    r["rel_tilt_drift_deg"] if r["rel_tilt_drift_deg"] is not None else r["abs_tilt_error_deg"]
                    for r in cp_rows
                    if (r["rel_tilt_drift_deg"] is not None or r["abs_tilt_error_deg"] is not None)
                ]
                so3_vals = [r["abs_so3_error_deg"] for r in cp_rows if r["abs_so3_error_deg"] is not None]
                offset_vals = [r["offset_deg"] for r in cp_rows]
                if cp_idx > 0:
                    pooled_cp_dir_errs.extend(dir_vals)
                    pooled_cp_heading_errs.extend(head_abs)
                cp_summaries.append(
                    {
                        "id": cp["id"],
                        "label": cp["label"],
                        "mid_time_s": float(0.5 * (cp["start_s"] + cp["end_s"])),
                        "valid_frames": len(cp_rows),
                        "dir_error_median_deg": float(np.median(dir_vals)) if dir_vals else None,
                        "entry_dir_error_median_deg": float(np.median(entry_dir_vals)) if entry_dir_vals else None,
                        "heading_drift_signed_median_deg": float(np.median(head_signed)) if head_signed else None,
                        "heading_drift_abs_median_deg": float(np.median(head_abs)) if head_abs else None,
                        "tilt_error_median_deg": float(np.median(tilt_vals)) if tilt_vals else None,
                        "so3_error_median_deg": float(np.median(so3_vals)) if so3_vals else None,
                        "fusion_offset_median_deg": float(np.median(offset_vals)) if offset_vals else None,
                    }
                )

            # Occlusion recovery times
            recoveries = [
                {
                    "occlusion_id": occ["id"],
                    "occlusion_end_s": occ["end_s"],
                    **_compute_recovery_time(
                        records,
                        occ["end_ns"],
                        threshold_deg=float(recovery_cfg.get("threshold_deg", 10.0)),
                        hold_s=float(recovery_cfg.get("hold_seconds", 1.0)),
                    ),
                }
                for occ in occlusions
            ]

            part_results[part] = {
                "device_id": info["device_id"],
                "tag_id": info["tag_id"],
                "reference_mode": info["reference_mode"],
                "total_frames": len(records),
                "tag_valid_frames": tag_valid_count,
                "tag_coverage": float(tag_valid_count / max(1, len(records))),
                "rgbd_valid_coverage": float(rgbd_valid_count / max(1, len(records))),
                "continuous_dir_error": _summary_stats(all_dir),
                "continuous_nonvert_heading_error": _summary_stats(nonvert_heading),
                "continuous_so3_error": _summary_stats(all_so3),
                "checkpoints": cp_summaries,
                "occlusion_recoveries": recoveries,
                "gates": dict(gates),
                "final_offset_deg": float(math.degrees(corrector.offset_rad)),
                "bound_exceeded_count": int(corrector.bound_exceeded_count),
            }

        # Aggregate checkpoint medians pooled across all 4 parts at each CP index
        pooled_checkpoints = []
        for cp_idx, cp in enumerate(checkpoints):
            part_dir_meds = [
                part_results[p]["checkpoints"][cp_idx]["dir_error_median_deg"]
                for p in part_results
                if part_results[p]["checkpoints"][cp_idx]["dir_error_median_deg"] is not None
            ]
            part_head_meds = [
                part_results[p]["checkpoints"][cp_idx]["heading_drift_abs_median_deg"]
                for p in part_results
                if part_results[p]["checkpoints"][cp_idx]["heading_drift_abs_median_deg"] is not None
            ]
            pooled_checkpoints.append(
                {
                    "id": cp["id"],
                    "mid_time_s": float(0.5 * (cp["start_s"] + cp["end_s"])),
                    "parts_with_valid_tag": len(part_dir_meds),
                    "pooled_dir_error_median_deg": float(np.median(part_dir_meds)) if part_dir_meds else None,
                    "pooled_heading_abs_median_deg": float(np.median(part_head_meds)) if part_head_meds else None,
                }
            )

        condition_summaries[policy.name] = {
            "pooled_continuous_dir_error": _summary_stats(pooled_dir_errs),
            "pooled_continuous_heading_error": _summary_stats(pooled_heading_errs),
            "pooled_post_cp0_checkpoint_dir_error": _summary_stats(pooled_cp_dir_errs),
            "pooled_post_cp0_checkpoint_heading_error": _summary_stats(pooled_cp_heading_errs),
            "pooled_checkpoints": pooled_checkpoints,
            "parts": part_results,
        }

    summary = {
        "format": "wt901-imu-rgbd-apriltag-eval-v1",
        "source_session": str(session.resolve()),
        "experiment_meta": manifest.get("experiment_meta"),
        "software_provenance": manifest.get("software_provenance"),
        "camera_up": up_camera.tolist(),
        "camera_up_true_by_part": {p: up_camera_true_by_part[p].tolist() for p in imu_data},
        "ippe_disambiguation_stats": ippe_stats,
        "parts_evaluated": list(imu_data.keys()),
        "part_to_tag_id": {p: imu_data[p]["tag_id"] for p in imu_data},
        "checkpoint_count": len(checkpoints),
        "occlusion_count": len(occlusions),
        "intervals": intervals,
        "latency_diagnostics": {
            "inference_ms_median": float(np.median(inf_ms)) if inf_ms else None,
            "inference_ms_p90": float(np.percentile(inf_ms, 90)) if inf_ms else None,
            "source_to_output_age_ms_median": float(np.median(age_ms)) if age_ms else None,
            "source_to_output_age_ms_p90": float(np.percentile(age_ms, 90)) if age_ms else None,
        },
        "conditions": condition_summaries,
    }

    (out / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Write compact per-frame timeline for plotting
    with (out / "eval_timeline.jsonl").open("w", encoding="utf-8") as stream:
        for cond_name, by_part in timeline_by_condition.items():
            for part, rows in by_part.items():
                for rec in rows:
                    stream.write(
                        json.dumps({"condition": cond_name, "part": part, **rec}, allow_nan=False) + "\n"
                    )
    return summary


def bootstrap_paired_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Participant-level paired difference (A - B) with 95% percentile bootstrap CI."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n": 0, "mean_diff": None, "median_diff": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_diff_deg": float(np.mean(diff)),
        "median_diff_deg": float(np.median(diff)),
        "ci95_deg": [float(lo), float(hi)],
    }


def aggregate_summaries(summary_paths: list[Path], output_path: Path) -> dict:
    """Pool trial summaries at participant level and compute paired bootstrap 95% CIs."""
    by_subject: dict[str, dict[str, list[float]]] = {}
    for p in summary_paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        meta = data.get("experiment_meta") or {}
        subject = str(meta.get("subject") or Path(p).parent.name)
        for cond, cdata in data.get("conditions", {}).items():
            # Prefer post-CP0 checkpoint median if checkpoints exist, else continuous median.
            med = cdata.get("pooled_post_cp0_checkpoint_dir_error", {}).get("median_deg")
            if med is None:
                med = cdata.get("pooled_continuous_dir_error", {}).get("median_deg")
            if med is not None:
                by_subject.setdefault(subject, {}).setdefault(cond, []).append(float(med))

    subject_medians = {
        subj: {cond: float(np.median(vals)) for cond, vals in conds.items()}
        for subj, conds in sorted(by_subject.items())
    }
    comparisons = {}
    for label, a_key, b_key in (
        ("gated_minus_imu_only", "gated_fusion", "imu_only"),
        ("gated_minus_ungated", "gated_fusion", "ungated_fusion"),
        ("gated_minus_rgbd_only", "gated_fusion", "rgbd_only"),
    ):
        paired = [
            (conds[a_key], conds[b_key])
            for conds in subject_medians.values()
            if a_key in conds and b_key in conds
        ]
        if paired:
            a_arr = np.array([x[0] for x in paired], dtype=float)
            b_arr = np.array([x[1] for x in paired], dtype=float)
            comparisons[label] = bootstrap_paired_ci(a_arr, b_arr)

    agg = {
        "format": "wt901-imu-rgbd-apriltag-aggregate-v1",
        "sources": [str(Path(p).resolve()) for p in summary_paths],
        "participant_count": len(subject_medians),
        "participant_medians_deg": subject_medians,
        "paired_bootstrap_comparisons": comparisons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: IMU+RGB-D 四路因果离线评估与定点漂移分析")
    parser.add_argument("session", nargs="?", type=Path, help="单个实验录制目录")
    parser.add_argument("--output", type=Path, required=True, help="评估输出目录（或 --aggregate 时的输出 JSON）")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "protocol_config.json")
    parser.add_argument("--extrinsics", type=Path, default=None, help="Stage 0 tag_imu_extrinsics.json")
    parser.add_argument("--calibration", type=Path, default=None, help="可选：外部联合标定 report.json")
    parser.add_argument("--ablations", action="store_true", help="同时运行单项门控消融实验")
    parser.add_argument("--raw-imu", action="store_true", help="从 imu.csv 重算 6 轴姿态而非读取 runtime_pose.jsonl")
    parser.add_argument("--force-redetect", action="store_true", help="忽略已有 apriltag.jsonl 重新检测")
    parser.add_argument("--aggregate", nargs="+", type=Path, default=None, help="聚合多个 eval_summary.json 并做 Bootstrap")
    args = parser.parse_args()

    if args.aggregate:
        agg = aggregate_summaries(args.aggregate, args.output)
        print(f"已聚合 {agg['participant_count']} 位受试者 -> {args.output}")
        for k, v in agg["paired_bootstrap_comparisons"].items():
            print(f"  {k}: mean={v['mean_diff_deg']:.2f}° 95% CI={v['ci95_deg']}")
        return

    if args.session is None:
        parser.error("请提供 session 目录或使用 --aggregate")

    summary = evaluate_session(
        args.session,
        args.output,
        config_path=args.config,
        extrinsics_path=args.extrinsics,
        calibration_json=args.calibration,
        include_ablations=args.ablations,
        use_live_runtime=not args.raw_imu,
        force_redetect=args.force_redetect,
    )
    print(f"评估完成：{args.output / 'eval_summary.json'}")
    for cond, cdata in summary["conditions"].items():
        cp_med = cdata["pooled_post_cp0_checkpoint_dir_error"]["median_deg"]
        cp_head = cdata["pooled_post_cp0_checkpoint_heading_error"]["median_deg"]
        cont_med = cdata["pooled_continuous_dir_error"]["median_deg"]
        fmt = lambda v: "N/A" if v is None else f"{v:.2f}°"
        print(
            f"  {cond:28s} | 定点方向误差={fmt(cp_med):>7s} | 定点航向误差={fmt(cp_head):>7s} | 全程有效帧方向={fmt(cont_med):>7s}"
        )


if __name__ == "__main__":
    main()
