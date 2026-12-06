"""End-to-end synthetic & GUI tests for the AprilTag IMU+RGB-D validation pipeline."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "experiments" / "imu_rgbd_eval"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from apriltag_ref import (  # noqa: E402
    DEFAULT_PART_TO_TAG_ID,
    angle_deg,
    axis_mapping_to_matrix,
    nearest_orthogonal_mapping,
    rotation_angle_deg,
    swing_twist_about_axis,
    unit,
)
from hand_eye_calib import solve_hand_eye_rotation  # noqa: E402
from offline_eval import aggregate_summaries, evaluate_session  # noqa: E402
from plot_report import generate_report_assets  # noqa: E402


class TestAprilTagHandEyeAndGeometry(unittest.TestCase):
    def test_ax_xb_recovers_arbitrary_tilted_tag_rotation_with_outliers(self) -> None:
        rng = np.random.default_rng(7)
        # Arbitrary unknown camera-from-world Q
        q = Rotation.from_euler("xyz", [18.0, -25.0, 142.0], degrees=True).as_matrix()
        # Glued tag: discrete (-Y, +Z, -X) plus 4.5 deg physical tilt error
        base_ortho = axis_mapping_to_matrix(("-Y", "+Z", "-X"))
        tilt = Rotation.from_rotvec(unit([1.0, -2.0, 0.5]) * math.radians(4.5)).as_matrix()
        r_st_true = base_ortho @ tilt

        n = 120
        ts = np.arange(n, dtype=np.int64) * 100_000_000  # 10 Hz for 12 s
        t_s = ts / 1e9
        r_ws = np.zeros((n, 3, 3))
        r_ct = np.zeros((n, 3, 3))
        for i, t in enumerate(t_s):
            rot = Rotation.from_euler(
                "xyz",
                [28.0 * math.sin(0.9 * t), 24.0 * math.cos(0.7 * t), 20.0 * math.sin(0.5 * t + 0.6)],
                degrees=True,
            ).as_matrix()
            r_ws[i] = rot
            noise = Rotation.from_rotvec(rng.normal(0.0, math.radians(0.15), size=3)).as_matrix()
            r_ct[i] = q @ rot @ r_st_true @ noise

        # Inject 6 gross IPPE planar-flip outliers
        for bad in (15, 33, 55, 72, 91, 108):
            r_ct[bad] = r_ct[bad] @ Rotation.from_euler("x", 65.0, degrees=True).as_matrix()

        r_est, stats = solve_hand_eye_rotation(ts, r_ws, r_ct)
        err_deg = rotation_angle_deg(r_est, r_st_true)
        self.assertLess(err_deg, 0.5)
        self.assertLess(stats["median_residual_deg"], 1.0)

        labels, _, misalign = nearest_orthogonal_mapping(r_est)
        self.assertEqual(labels, ("-Y", "+Z", "-X"))
        self.assertAlmostEqual(misalign, 4.5, delta=0.5)

    def test_single_axis_excitation_is_rejected(self) -> None:
        q = np.eye(3)
        r_st = axis_mapping_to_matrix(("+Y", "-X", "+Z"))
        ts = np.arange(60, dtype=np.int64) * 100_000_000
        r_ws = np.array([Rotation.from_euler("z", 35.0 * math.sin(0.2 * i), degrees=True).as_matrix() for i in range(60)])
        r_ct = np.array([q @ r @ r_st for r in r_ws])
        with self.assertRaises(ValueError):
            solve_hand_eye_rotation(ts, r_ws, r_ct)

    def test_swing_twist_and_rst_cancellation(self) -> None:
        up_c = unit([0.05, -0.99, 0.12])
        r_st = Rotation.from_euler("xyz", [37.0, -112.0, 64.0], degrees=True).as_matrix()
        r_cs0 = Rotation.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True).as_matrix()
        motion = Rotation.from_euler("xyz", [-15.0, 42.0, -28.0], degrees=True).as_matrix()
        r_cs_true = motion @ r_cs0
        drift = Rotation.from_rotvec(up_c * math.radians(18.5)).as_matrix()
        r_cs_drifted = drift @ r_cs_true

        r_ct0 = r_cs0 @ r_st
        r_ct1 = r_cs_true @ r_st
        delta_tag = r_ct1 @ r_ct0.T
        delta_est = r_cs_drifted @ r_cs0.T
        e_rel = delta_est @ delta_tag.T
        heading_deg, tilt_deg = swing_twist_about_axis(e_rel, up_c)
        self.assertAlmostEqual(heading_deg, 18.5, places=4)
        self.assertAlmostEqual(tilt_deg, 0.0, places=4)


class TestSynthetic5MinCheckpointsAndEval(unittest.TestCase):
    def _build_synthetic_session(
        self,
        root: Path,
        *,
        drift_deg_per_min: float = 4.0,
        inject_ippe_flips: bool = False,
    ) -> tuple[Path, Path]:
        from optusbproj_ubuntu.fusion_recording import IMU_FIELDS
        from optusbproj_ubuntu.rgbd_pose import NAMES

        session = root / "trial_01"
        session.mkdir(parents=True)
        (session / "frames").mkdir()

        origin_ns = 1_000_000_000_000
        total_s = 300.0  # 5 minutes
        dt_imu_s = 0.05  # 20 Hz IMU (< 100 ms max_gap_ms)
        vis_stride = 10  # 2 Hz vision / AprilTag frames (601 frames)
        n = int(total_s / dt_imu_s) + 1
        up_c = unit([0.0, -1.0, 0.0])  # Camera optical Y-down -> up is -Y
        up_w = unit([0.0, 0.0, 1.0])
        q_mat = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()  # maps W +Z to C -Y
        self.assertLess(angle_deg(q_mat @ up_w, up_c), 1e-6)

        parts = ("left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm")
        devices = {p: f"DEV{i+1}" for i, p in enumerate(parts)}
        bone_sensor = unit([1.0, 0.0, 0.0])  # horizontal in IMU frame when neutral=I
        # Arbitrary distinct glued R_ST per part
        r_st_map = {
            "left_upper_arm": Rotation.from_euler("xyz", [92.0, 3.0, -1.5], degrees=True).as_matrix(),
            "right_upper_arm": Rotation.from_euler("xyz", [-88.0, 2.0, 181.0], degrees=True).as_matrix(),
            "left_forearm": Rotation.from_euler("xyz", [1.0, 91.5, -2.5], degrees=True).as_matrix(),
            "right_forearm": Rotation.from_euler("xyz", [179.0, -3.0, 92.0], degrees=True).as_matrix(),
        }

        # Write Stage 0 extrinsics JSON
        ext_path = root / "tag_imu_extrinsics.json"
        ext_bundle = {
            "format": "wt901-apriltag-imu-extrinsics-v1",
            "parts": {
                p: {
                    "part": p,
                    "device_id": devices[p],
                    "tag_id": DEFAULT_PART_TO_TAG_ID[p],
                    "size_mm": 80.0,
                    "R_sensor_from_tag": r_st_map[p].tolist(),
                    "accepted": True,
                }
                for p in parts
            },
        }
        ext_path.write_text(json.dumps(ext_bundle), encoding="utf-8")

        # Checkpoints every 60s (duration 6s), plus occlusion [140..155s] and near-vertical [200..215s]
        checkpoints = [
            (0.0, 6.0, "cp0_start"),
            (60.0, 66.0, "cp1_1min"),
            (120.0, 126.0, "cp2_2min"),
            (180.0, 186.0, "cp3_3min"),
            (240.0, 246.0, "cp4_4min"),
            (294.0, 300.0, "cp5_end"),
        ]
        occlusion = (140.0, 155.0)
        near_vertical = (200.0, 215.0)

        with (session / "phase_markers.jsonl").open("w", encoding="utf-8") as mf:
            for s, e, cid in checkpoints:
                mf.write(json.dumps({"mono_ns": origin_ns + int(s * 1e9), "elapsed_s": s, "phase": "checkpoint_start", "label": cid, "extra": {"step_id": cid}}) + "\n")
                mf.write(json.dumps({"mono_ns": origin_ns + int(e * 1e9), "elapsed_s": e, "phase": "checkpoint_end", "label": cid, "extra": {"step_id": cid}}) + "\n")
            mf.write(json.dumps({"mono_ns": origin_ns + int(occlusion[0] * 1e9), "elapsed_s": occlusion[0], "phase": "occlusion_start", "label": "occ", "extra": {"step_id": "occ_1"}}) + "\n")
            mf.write(json.dumps({"mono_ns": origin_ns + int(occlusion[1] * 1e9), "elapsed_s": occlusion[1], "phase": "occlusion_end", "label": "occ", "extra": {"step_id": "occ_1"}}) + "\n")
            mf.write(json.dumps({"mono_ns": origin_ns + int(near_vertical[0] * 1e9), "elapsed_s": near_vertical[0], "phase": "near_vertical_start", "label": "nv", "extra": {"step_id": "nv_1"}}) + "\n")
            mf.write(json.dumps({"mono_ns": origin_ns + int(near_vertical[1] * 1e9), "elapsed_s": near_vertical[1], "phase": "near_vertical_end", "label": "nv", "extra": {"step_id": "nv_1"}}) + "\n")

        # Write IMU CSV, runtime_pose.jsonl, vision.jsonl, apriltag.jsonl
        fusion_at_start = {}
        for p in parts:
            fusion_at_start[p] = {
                "calibration": {
                    "device_id": devices[p],
                    "accepted": True,
                    "reference_epoch": 1,
                    "up_world": up_w.tolist(),
                    "Q_camera_from_imu_world": q_mat.tolist(),
                    "bone_axis_sensor": bone_sensor.tolist(),
                    "bone_length_m": 0.30,
                },
                "offset_deg": 0.0,
            }
        manifest = {
            "format": "wt901-fusion-session-v2",
            "started_mono_ns": origin_ns,
            "ended_mono_ns": origin_ns + int(total_s * 1e9),
            "retained_until_mono_ns": origin_ns + int(total_s * 1e9),
            "assignments_at_start": devices,
            "fusion_at_start": fusion_at_start,
            "apriltag_config": {
                "detector": "apriltag3",
                "default_size_mm": 80.0,
                "part_to_tag_id": dict(DEFAULT_PART_TO_TAG_ID),
                "tag_sizes_mm": {str(v): 80.0 for v in DEFAULT_PART_TO_TAG_ID.values()},
            },
            "experiment_meta": {"dataset": "dev", "subject": "P01", "session": "session_01", "trial": "trial_01"},
        }
        (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with (
            (session / "imu.csv").open("w", newline="", encoding="utf-8") as imu_f,
            (session / "runtime_pose.jsonl").open("w", encoding="utf-8") as rt_f,
            (session / "vision.jsonl").open("w", encoding="utf-8") as vis_f,
            (session / "apriltag.jsonl").open("w", encoding="utf-8") as tag_f,
        ):
            imu_w = csv.DictWriter(imu_f, fieldnames=IMU_FIELDS)
            imu_w.writeheader()

            vis_idx = 0
            for i in range(n):
                t = i * dt_imu_s
                stamp = origin_ns + int(round(t * 1e9))
                in_occ = occlusion[0] <= t <= occlusion[1]
                in_nv = near_vertical[0] <= t <= near_vertical[1]
                in_cp = any(s <= t <= e for s, e, _ in checkpoints)

                # Linear IMU heading drift: configurable deg/min
                drift_deg = drift_deg_per_min * (t / 60.0)
                drift_w = Rotation.from_rotvec(up_w * math.radians(drift_deg)).as_matrix()

                # True segment pose in IMU world W:
                # Near-vertical during near_vertical window; comfortable raised ~35 deg oblique otherwise
                if in_nv:
                    true_r_ws = Rotation.from_euler("y", 82.0, degrees=True).as_matrix()
                elif in_cp:
                    true_r_ws = Rotation.from_euler("zy", [20.0, 15.0], degrees=True).as_matrix()
                else:
                    true_r_ws = Rotation.from_euler("zy", [25.0 * math.sin(0.2 * t), 20.0 * math.cos(0.15 * t)], degrees=True).as_matrix()

                # Write IMU + runtime rows for all 4 devices at 20 Hz
                drifted_r_ws = drift_w @ true_r_ws
                for p in parts:
                    dev = devices[p]
                    imu_row = {f: 0 for f in IMU_FIELDS}
                    imu_row.update(
                        host_recv_mono_ns=stamp,
                        host_record_mono_ns=stamp,
                        device_id=dev,
                        acc_z=1.0,
                        gyro_x=0.0 if in_cp else 25.0,
                    )
                    imu_w.writerow(imu_row)
                    rt_f.write(
                        json.dumps(
                            {
                                "host_recv_mono_ns": stamp,
                                "device_id": dev,
                                "epoch": 1,
                                "up_world": up_w.tolist(),
                                "orientation_by_mode": {"gyro_tilt": drifted_r_ws.tolist()},
                            }
                        )
                        + "\n"
                    )

                if i % vis_stride != 0:
                    continue
                vis_idx += 1

                # Build RGB-D 8 keypoints (shoulders/elbows/wrists/hips) consistent with true_r_ws
                true_dir_c = unit(q_mat @ true_r_ws @ bone_sensor)
                if in_occ:
                    # Corrupted RGB-D outlier (+45 deg heading error, low conf & low depth support)
                    obs_dir_c = unit(Rotation.from_rotvec(up_c * math.radians(45.0)).as_matrix() @ true_dir_c)
                    conf_val = 0.25
                    supp_val = 0.20
                else:
                    obs_dir_c = true_dir_c
                    conf_val = 0.92
                    supp_val = 0.95

                pts = np.zeros((8, 3), dtype=float)
                pts[0] = [-0.2, 0.0, 1.4]  # left_shoulder
                pts[1] = [0.2, 0.0, 1.4]   # right_shoulder
                pts[2] = pts[0] + 0.30 * obs_dir_c  # left_elbow
                pts[3] = pts[1] + 0.30 * obs_dir_c  # right_elbow
                pts[4] = pts[2] + 0.30 * obs_dir_c  # left_wrist
                pts[5] = pts[3] + 0.30 * obs_dir_c  # right_wrist
                pts[6] = [-0.15, 0.5, 1.4]
                pts[7] = [0.15, 0.5, 1.4]
                conf133 = [conf_val] * 133
                vis_f.write(
                    json.dumps(
                        {
                            "format": "rgbd-surface-joints-v1",
                            "captured_mono_ns": stamp,
                            "completed_mono_ns": stamp + 25_000_000,
                            "frame": f"frames/{vis_idx:08d}.jpg",
                            "keypoints_xy": [[0.0, 0.0]] * 133,
                            "confidence": conf133,
                            "joint_names": list(NAMES),
                            "points_camera_m": pts.tolist(),
                            "valid": [True] * 8,
                            "reasons": ["ok"] * 8,
                            "depth_pixels": [1400.0] * 8,
                            "support": [supp_val] * 8,
                            "spread_mm": [2.0] * 8,
                            "bone_lengths_m": {p: 0.30 for p in parts},
                            "inference_ms": 14.2,
                            "diagnostics": {},
                        }
                    )
                    + "\n"
                )

                # AprilTag reference: cleanly visible at checkpoints & recovery/unobstructed; missing during occlusion
                tags_dict = {}
                if not in_occ:
                    for p in parts:
                        r_ct_true = q_mat @ true_r_ws @ r_st_map[p]
                        tid = str(DEFAULT_PART_TO_TAG_ID[p])
                        entry = {
                            "tag_id": int(tid),
                            "valid": True,
                            "status": "ok",
                            "ambiguous": False,
                            "error_px": 0.35,
                            "min_edge_px": 34.0,
                            "mean_edge_px": 35.0,
                            "R_camera_from_tag": r_ct_true.tolist(),
                        }
                        if inject_ippe_flips and p == "left_upper_arm" and t >= 60.0:
                            # Simulate planar-mirror IPPE flip: primary flipped 55 deg, alt holds true pose
                            r_ct_flip = r_ct_true @ Rotation.from_euler("x", 55.0, degrees=True).as_matrix()
                            if vis_idx == 180:
                                # Single unrecoverable tilt outlier (both candidates invalid)
                                entry["R_camera_from_tag"] = r_ct_flip.tolist()
                                entry["alt_R_camera_from_tag"] = r_ct_flip.tolist()
                                entry["alt_error_px"] = 0.45
                            else:
                                entry["R_camera_from_tag"] = r_ct_flip.tolist()
                                entry["alt_R_camera_from_tag"] = r_ct_true.tolist()
                                entry["alt_error_px"] = 0.40
                        tags_dict[tid] = entry
                tag_f.write(json.dumps({"captured_mono_ns": stamp, "frame": f"frames/{vis_idx:08d}.jpg", "tags": tags_dict}) + "\n")

        return session, ext_path

    def test_4_condition_replay_checkpoints_ablations_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session, ext_path = self._build_synthetic_session(root)
            out_dir = root / "analysis"
            summary = evaluate_session(
                session,
                out_dir,
                config_path=EVAL_ROOT / "protocol_config.json",
                extrinsics_path=ext_path,
                include_ablations=True,
                use_live_runtime=True,
            )

            conds = summary["conditions"]
            imu_cp5 = conds["imu_only"]["pooled_checkpoints"][-1]["pooled_heading_abs_median_deg"]
            gated_cp5 = conds["gated_fusion"]["pooled_checkpoints"][-1]["pooled_heading_abs_median_deg"]
            ungated_cp3 = conds["ungated_fusion"]["pooled_checkpoints"][3]["pooled_heading_abs_median_deg"]
            gated_cp3 = conds["gated_fusion"]["pooled_checkpoints"][3]["pooled_heading_abs_median_deg"]

            # IMU-only drifts to ~20 deg at 5 min; Gated stays near 0 deg
            self.assertAlmostEqual(imu_cp5, 20.0, delta=0.5)
            self.assertLess(gated_cp5, 1.5)
            # Right after occlusion (CP3 at 3 min), Ungated suffers distortion whereas Gated rejected bad frames
            self.assertLess(gated_cp3, 2.0)
            self.assertGreater(
                conds["ungated_fusion"]["parts"]["left_upper_arm"]["gates"].get("applied", 0),
                conds["gated_fusion"]["parts"]["left_upper_arm"]["gates"].get("applied", 0),
            )
            self.assertGreater(
                conds["gated_fusion"]["parts"]["left_upper_arm"]["gates"].get("low_keypoint_confidence", 0),
                0,
            )
            self.assertGreater(
                conds["gated_fusion"]["parts"]["left_upper_arm"]["gates"].get("near_vertical_unobservable", 0),
                0,
            )
            self.assertIn("ablation_no_visual_quality", conds)
            self.assertIn("ablation_no_observability", conds)
            self.assertIn("ablation_no_consistency", conds)
            self.assertLess(ungated_cp3, 35.0)

            # Generate figures & LaTeX/Markdown tables
            fig_dir = generate_report_assets(out_dir / "eval_summary.json", out_dir / "figures")
            for fname in (
                "fig1_checkpoint_drift.png",
                "fig1_checkpoint_drift.svg",
                "fig2_condition_comparison.png",
                "fig3_gate_rejections_and_timeline.png",
                "fig4_ablation_summary.png",
                "summary_tables.md",
                "summary_tables.tex",
            ):
                self.assertTrue((fig_dir / fname).is_file(), f"missing {fname}")

            # Aggregate bootstrap check
            agg = aggregate_summaries([out_dir / "eval_summary.json"], root / "agg.json")
            self.assertEqual(agg["participant_count"], 1)
            self.assertIn("gated_minus_imu_only", agg["paired_bootstrap_comparisons"])
            self.assertLess(agg["paired_bootstrap_comparisons"]["gated_minus_imu_only"]["mean_diff_deg"], -5.0)

    def test_ippe_disambiguation_and_unlimited_cumulative_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # +12 deg/min => +60 deg drift at 5 min (exceeds default +/-30 deg bound)
            session, ext_path = self._build_synthetic_session(
                root,
                drift_deg_per_min=12.0,
                inject_ippe_flips=True,
            )
            out_dir = root / "analysis_opt_a"
            summary = evaluate_session(
                session,
                out_dir,
                config_path=EVAL_ROOT / "protocol_config.json",
                extrinsics_path=ext_path,
                include_ablations=True,
                use_live_runtime=True,
            )

            # 1) IPPE gravity-tilt disambiguation rescues flipped frames and rejects unrecoverable outlier
            ippe = summary["ippe_disambiguation_stats"]["left_upper_arm"]
            self.assertGreater(ippe["disambiguated"], 200)
            self.assertEqual(ippe["tilt_rejected"], 1)

            conds = summary["conditions"]
            self.assertIn("gated_fusion_unlimited", conds)
            imu_lua_cp5 = conds["imu_only"]["parts"]["left_upper_arm"]["checkpoints"][-1]
            # CP0 midpoint (3s) -> CP5 midpoint (297s) = 4.9 min => 4.9 * 12 = 58.8 deg relative drift
            self.assertAlmostEqual(imu_lua_cp5["heading_drift_abs_median_deg"], 58.8, delta=0.5)
            self.assertLess(imu_lua_cp5["tilt_error_median_deg"], 1.0)

            # 2) Default +/-30 deg bound saturates near 28.8 deg residual while unlimited tracks full drift
            gated_cp5 = conds["gated_fusion"]["parts"]["right_forearm"]["checkpoints"][-1]
            unlim_cp5 = conds["gated_fusion_unlimited"]["parts"]["right_forearm"]["checkpoints"][-1]
            self.assertGreater(
                conds["gated_fusion"]["parts"]["right_forearm"]["gates"].get("cumulative_bound_reached", 0),
                0,
            )
            self.assertEqual(
                conds["gated_fusion_unlimited"]["parts"]["right_forearm"]["gates"].get("cumulative_bound_reached", 0),
                0,
            )
            self.assertAlmostEqual(gated_cp5["heading_drift_abs_median_deg"], 28.8, delta=2.0)
            self.assertLess(unlim_cp5["heading_drift_abs_median_deg"], 3.0)
            self.assertLess(abs(unlim_cp5["fusion_offset_median_deg"] + 59.4), 3.0)


class TestLightweightRecorderAndGUI(unittest.TestCase):
    def test_recorder_save_depth_maps_false_and_markers_and_replay(self) -> None:
        from optusbproj_ubuntu.fusion_capture import CameraObservation, RGBDData
        from optusbproj_ubuntu.fusion_recording import FusionSessionRecorder
        from optusbproj_ubuntu.fusion_replay import FusionSessionReplay
        from wt901.protocol import AttitudePacket

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom_trial"
            rec = FusionSessionRecorder(
                Path(tmp),
                session_dir=target,
                save_depth_maps=False,
                jpeg_quality=92,
                tail_trim_seconds=0.0,
                experiment_meta={"subject": "P01", "trial": "trial_01"},
                apriltag_config={"part_to_tag_id": dict(DEFAULT_PART_TO_TAG_ID)},
            )
            stamp = rec.started_mono_ns
            pkt = AttitudePacket(
                device_id="D1", year=26, month=12, day=6, hour=14, minute=0, second=0, millisecond=50,
                acc_x=0.0, acc_y=0.0, acc_z=1.0, gyro_x=0.0, gyro_y=0.0, gyro_z=0.0,
                roll=0.0, pitch=0.0, yaw=0.0, mag_x=0.0, mag_y=0.0, mag_z=0.0,
                temperature=25.0, battery_v=4.1, rssi=-50, version=1,
            )
            rec.write_imu(stamp, pkt)
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            calib = {"color_intrinsic": {"width": 64, "height": 48, "fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0}}
            rgbd = RGBDData(np.zeros((48, 64), dtype=np.uint16), np.zeros((48, 64), dtype=np.float32), calib, {})
            rec.write_camera(CameraObservation(stamp, "orbbec", rgb, None, None, rgbd, calib, {}))
            rec.write_marker("checkpoint_start", "CP0", {"step_id": "cp0"})
            rec.write_marker("checkpoint_end", "CP0", {"step_id": "cp0"})
            rec.close()

            self.assertFalse((target / "depth").exists())
            self.assertTrue((target / "phase_markers.jsonl").is_file())
            manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["save_depth_maps"])
            self.assertEqual(manifest["jpeg_quality"], 92)
            self.assertEqual(manifest["phase_markers"], 2)
            self.assertEqual(manifest["apriltag_config"]["part_to_tag_id"]["left_upper_arm"], 23)

            # Confirm FusionSessionReplay cleanly loads the lightweight recording
            replay = FusionSessionReplay(target)
            try:
                pkts = replay.poll_timed(now=replay._started_at + 1.0)
                frames = replay.take_camera()
                self.assertEqual(len(pkts), 1)
                self.assertEqual(len(frames), 1)
                self.assertIsNone(frames[0].rgbd)
            finally:
                replay.close()

    def test_apriltag_experiment_dialog_defaults_and_edits(self) -> None:
        from PySide6 import QtWidgets
        from types import SimpleNamespace
        from optusbproj_ubuntu.apriltag_experiment_gui import AprilTagExperimentDialog

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        live_set = {"111"}
        owner = SimpleNamespace(
            engine=SimpleNamespace(
                assignments={"left_upper_arm": "111", "right_upper_arm": "222"},
                algorithm_modes={"left_upper_arm": "gyro_rgbd", "right_upper_arm": "gyro_tilt"},
                packets={"111": SimpleNamespace(battery_v=4.12)},
                is_live=lambda dev, max_age=2.0: dev in live_set,
            ),
            session=None,
            last_rgbd_observation=None,
            apriltag_experiment_config=None,
            _experiment_record_options=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "protocol_config.json"
            dlg = AprilTagExperimentDialog(owner, config_path=cfg_path)
            try:
                self.assertIn("在线", dlg._imu_labels["left_upper_arm"].text())
                self.assertIn("4.12V", dlg._imu_labels["left_upper_arm"].text())
                self.assertIn("RGB-D融合", dlg._imu_labels["left_upper_arm"].text())
                self.assertIn("离线", dlg._imu_labels["right_upper_arm"].text())
                self.assertEqual(dlg._imu_labels["left_forearm"].text(), "未绑定")
                self.assertIn("IMU 在线 (1/4", dlg.imu_status_bar.text())

                # Simulate right_upper_arm IMU powering on
                live_set.add("222")
                dlg._refresh_imu_status()
                self.assertIn("在线", dlg._imu_labels["right_upper_arm"].text())
                self.assertIn("IMU 在线 (2/4", dlg.imu_status_bar.text())

                cfg = dlg.current_apriltag_config()
                self.assertEqual(cfg["part_to_tag_id"], {
                    "left_upper_arm": 23,
                    "right_upper_arm": 20,
                    "left_forearm": 22,
                    "right_forearm": 21,
                })
                self.assertEqual(cfg["tag_sizes_mm"]["23"], 80.0)
                dlg._id_spins["left_upper_arm"].setValue(25)
                dlg._on_save_config()
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["apriltag"]["part_to_tag_id"]["left_upper_arm"], 25)
                self.assertEqual(owner.apriltag_experiment_config["part_to_tag_id"]["left_upper_arm"], 25)
            finally:
                dlg.shutdown()
                dlg.close()
                dlg.deleteLater()
        app.processEvents()

    def test_live_camera_preview_annotation_and_standalone_window(self) -> None:
        from PySide6 import QtWidgets
        from types import SimpleNamespace
        from optusbproj_ubuntu.apriltag_experiment_gui import (
            AprilTagExperimentDialog,
            annotate_apriltag_qimage,
        )

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        rgb = np.full((240, 320, 3), 30, dtype=np.uint8)
        k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
        d = np.zeros(8, dtype=float)
        found = {
            23: {
                "tag_id": 23,
                "valid": True,
                "ambiguous": False,
                "min_edge_px": 36.0,
                "error_px": 0.35,
                "rvec": [0.1, -0.2, 0.05],
                "tvec_m": [0.0, 0.0, 1.4],
                "corners_px": [[120.0, 90.0], [160.0, 90.0], [160.0, 130.0], [120.0, 130.0]],
            },
            20: {
                "tag_id": 20,
                "valid": True,
                "ambiguous": True,
                "min_edge_px": 22.0,
                "error_px": 0.9,
                "rvec": [0.0, 0.0, 0.0],
                "tvec_m": [0.1, 0.0, 1.5],
                "corners_px": [[200.0, 100.0], [222.0, 100.0], [222.0, 122.0], [200.0, 122.0]],
            },
        }
        cfg = {"part_to_tag_id": dict(DEFAULT_PART_TO_TAG_ID), "tag_sizes_mm": {"23": 80.0, "20": 80.0}}
        img_normal = annotate_apriltag_qimage(rgb, found, cfg, k=k, d=d, mirror=False, banner_text="CP1")
        img_mirror = annotate_apriltag_qimage(rgb, found, cfg, k=k, d=d, mirror=True, banner_text="CP1")
        self.assertEqual((img_normal.width(), img_normal.height()), (320, 240))
        self.assertEqual((img_mirror.width(), img_mirror.height()), (320, 240))

        obs = SimpleNamespace(
            frame_rgb=rgb,
            calibration={
                "color_intrinsic": {"width": 320, "height": 240, "fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0},
                "color_distortion": {"model": "OB_DISTORTION_NONE"},
            },
        )
        owner = SimpleNamespace(
            engine=SimpleNamespace(assignments={}),
            session=None,
            last_rgbd_observation=obs,
            apriltag_experiment_config=None,
            _experiment_record_options=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            dlg = AprilTagExperimentDialog(owner, config_path=Path(tmp) / "protocol_config.json")
            try:
                # Embedded preview receives frame regardless of active tab
                dlg.tabs.setCurrentIndex(2)
                dlg._poll_live_tags()
                self.assertIsNotNone(dlg.preview_canvas._image)

                # Pop out standalone preview window & check mirror sync + frame routing
                dlg._toggle_standalone_preview()
                self.assertTrue(dlg._preview_detached)
                self.assertIsNotNone(dlg._standalone_preview)
                self.assertTrue(dlg._standalone_preview.isVisible())
                dlg._standalone_preview.mirror_check.setChecked(False)
                self.assertFalse(dlg.mirror_preview_check.isChecked())
                dlg._poll_live_tags()
                self.assertIsNotNone(dlg._standalone_preview.canvas._image)

                # Closing standalone window docks preview back cleanly
                dlg._standalone_preview.close()
                app.processEvents()
                self.assertFalse(dlg._preview_detached)
                self.assertEqual(dlg.popout_preview_btn.text(), "独立窗口预览")
            finally:
                dlg.shutdown()
                dlg.close()
                dlg.deleteLater()
        app.processEvents()

    def test_solo_full_auto_pipeline_all_pass_and_partial_fail_abort(self) -> None:
        from PySide6 import QtCore, QtWidgets
        from types import SimpleNamespace
        from optusbproj_ubuntu.apriltag_experiment_gui import AprilTagExperimentDialog

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        class FakeCombinedDialog(QtCore.QObject):
            analysis_completed = QtCore.Signal(dict)
            analysis_failed = QtCore.Signal(str)

            def __init__(self, should_pass: bool) -> None:
                super().__init__()
                from optusbproj_ubuntu.calibration_pose_guide import CalibrationPoseGuideWidget
                self.should_pass = should_pass
                self.analysis_path = Path("/tmp/fake_calib")
                self.auto_experiment_checkbox = QtWidgets.QCheckBox()
                self.auto_experiment_checkbox.setChecked(True)
                self.pose_guide = CalibrationPoseGuideWidget()
                self.applied_called = False
                self.hidden = False
                self.shown = False

            def apply_all_passed_silent(self):
                self.applied_called = True
                if self.should_pass:
                    return True, "已自动应用并切换 4/4 部位至陀螺＋加计＋RGB-D"
                return False, "存在未通过部位：左前臂相机未通过"

            def hide(self):
                self.hidden = True

            def show(self):
                self.shown = True

            def raise_(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            started_sessions = []

            class FakeSession:
                def __init__(self, path: Path) -> None:
                    self.path = path
                    self.markers = []

                def write_marker(self, phase, label="", extra=None):
                    entry = {"elapsed_s": 0.0, "phase": phase, "label": label, "extra": extra}
                    self.markers.append(entry)
                    return entry

            def fake_start_session():
                opts = owner._experiment_record_options or {}
                p = Path(opts.get("session_dir", Path(tmp) / "sess"))
                p.mkdir(parents=True, exist_ok=True)
                owner.session = FakeSession(p)
                started_sessions.append(opts)
                return True

            def fake_stop_session(auto=False):
                owner.session = None

            live_cb = QtWidgets.QCheckBox()
            freeze_cb = QtWidgets.QCheckBox()
            freeze_cb.setChecked(True)
            owner = SimpleNamespace(
                engine=SimpleNamespace(assignments={}),
                session=None,
                last_rgbd_observation=None,
                apriltag_experiment_config=None,
                _experiment_record_options=None,
                live_compare_checkbox=live_cb,
                freeze_fusion=freeze_cb,
                _start_session=fake_start_session,
                _stop_session=fake_stop_session,
            )

            dlg = AprilTagExperimentDialog(owner, config_path=Path(tmp) / "protocol_config.json")
            try:
                custom_root = Path(tmp) / "ext_data"
                dlg.data_root_edit.setText(str(custom_root))
                dlg.auto_popout_check.setChecked(False)
                dlg.auto_delay_spin.setValue(8)

                # Case 1: Partial failure strictly aborts automation
                bad_calib = FakeCombinedDialog(should_pass=False)
                dlg.arm_calibration_handoff(bad_calib)
                bad_calib.analysis_completed.emit({})
                self.assertTrue(bad_calib.applied_called)
                self.assertIsNone(dlg._auto_stage)
                self.assertFalse(live_cb.isChecked())
                self.assertTrue(bad_calib.shown)
                self.assertEqual(len(started_sessions), 0)

                # Case 2: All 4 parts pass -> seamlessly hands off pose guide window -> AprilTag preview window
                dlg.auto_popout_check.setChecked(True)
                good_calib = FakeCombinedDialog(should_pass=True)
                dlg.arm_calibration_handoff(good_calib)
                self.assertIsNotNone(good_calib.pose_guide.standalone_window)
                self.assertTrue(good_calib.pose_guide.standalone_window.isVisible())
                good_calib.analysis_completed.emit({})
                self.assertTrue(good_calib.applied_called)
                self.assertTrue(good_calib.hidden)
                self.assertFalse(good_calib.pose_guide.standalone_window.isVisible())
                self.assertIsNotNone(dlg._standalone_preview)
                self.assertTrue(dlg._standalone_preview.isVisible())
                self.assertFalse(freeze_cb.isChecked())
                self.assertTrue(live_cb.isChecked())
                self.assertEqual(dlg._auto_stage, "post_calib_countdown")
                self.assertEqual(dlg._mode, "auto_countdown")

                # Simulate 8s countdown expiring -> auto-starts scripted 5-min trial
                dlg._auto_countdown_end = 0.0
                dlg._tick_script()
                self.assertEqual(dlg._mode, "trial")
                self.assertEqual(dlg._auto_stage, "recording_trial")
                self.assertEqual(len(started_sessions), 1)
                self.assertEqual(
                    started_sessions[0]["experiment_meta"]["calibration_report_path"],
                    "/tmp/fake_calib/report.json",
                )
                self.assertTrue(
                    Path(started_sessions[0]["session_dir"]).is_relative_to(custom_root)
                )
            finally:
                dlg.shutdown()
                dlg.close()
                dlg.deleteLater()
        app.processEvents()

    def test_calibration_pose_guide_standalone_window_mirrors_state_and_scales(self) -> None:
        from PySide6 import QtWidgets
        from optusbproj_ubuntu.calibration_pose_guide import CalibrationPoseGuideWidget

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        guide = CalibrationPoseGuideWidget()
        try:
            guide.resize(720, 248)
            guide.set_state(
                phase="hold",
                step_key="oblique",
                step_title="双臂斜前举",
                scope="bilateral",
                step_index=2,
                total_steps=8,
                remaining_s=3.2,
                duration_s=4.0,
                next_title="双臂侧举",
            )
            self.assertIsNotNone(guide.popout_button)
            guide.toggle_standalone_window()
            win = guide.standalone_window
            self.assertIsNotNone(win)
            self.assertTrue(win.isVisible())
            self.assertEqual(win.guide.state.step_key, "oblique")
            self.assertAlmostEqual(win.guide.state.remaining_s, 3.2, places=3)

            # Live updates on embedded guide automatically mirror to standalone window
            guide.set_state(
                phase="prepare",
                step_key="lateral",
                step_title="双臂侧举",
                scope="bilateral",
                step_index=3,
                total_steps=8,
                remaining_s=2.5,
                duration_s=4.0,
            )
            self.assertEqual(win.guide.state.step_key, "lateral")
            self.assertEqual(win.guide.state.phase, "prepare")

            # Standalone window scales cleanly at large second-monitor resolution
            win.resize(1360, 680)
            app.processEvents()
            self.assertGreater(win.guide._ui_scale(), 1.5)
            pix = win.guide.grab()
            self.assertFalse(pix.isNull())

            win.close()
            app.processEvents()
            self.assertEqual(guide.popout_button.text(), "独立大窗")
        finally:
            guide.close()
            guide.deleteLater()
        app.processEvents()

    def test_pose_engine_deepcopy_succeeds_with_active_cython_vqf(self) -> None:
        from copy import deepcopy
        from optusbproj_ubuntu.pose import PoseEngine
        from wt901.protocol import AttitudePacket
        from wt901_viz.imu_backends import vqf_available

        engine = PoseEngine({"left_upper_arm": "D1", "right_upper_arm": "D2"})
        for i in range(30):
            for dev in ("D1", "D2"):
                pkt = AttitudePacket(
                    device_id=dev, year=26, month=12, day=6, hour=16, minute=0, second=0, millisecond=i * 20,
                    acc_x=0.0, acc_y=0.0, acc_z=1.0, gyro_x=1.5, gyro_y=-0.8, gyro_z=0.5,
                    roll=0.0, pitch=0.0, yaw=0.0, mag_x=0.0, mag_y=0.0, mag_z=0.0,
                    temperature=25.0, battery_v=4.1, rssi=-50, version=1,
                )
                engine.feed(pkt, 100.0 + i * 0.02)

        clone = deepcopy(engine)
        if vqf_available():
            orig_vqf = engine._alternative_filters["D1"]["vqf"]
            clone_vqf = clone._alternative_filters["D1"]["vqf"]
            self.assertIsNotNone(orig_vqf.filter)
            self.assertIsNotNone(clone_vqf.filter)
            self.assertTrue(np.allclose(orig_vqf.filter.getQuat6D(), clone_vqf.filter.getQuat6D()))
            # Advancing clone must not mutate original Cython filter state
            clone.feed(
                AttitudePacket(
                    device_id="D1", year=26, month=12, day=6, hour=16, minute=0, second=0, millisecond=620,
                    acc_x=0.0, acc_y=0.0, acc_z=1.0, gyro_x=120.0, gyro_y=0.0, gyro_z=0.0,
                    roll=0.0, pitch=0.0, yaw=0.0, mag_x=0.0, mag_y=0.0, mag_z=0.0,
                    temperature=25.0, battery_v=4.1, rssi=-50, version=1,
                ),
                100.62,
            )
            self.assertFalse(np.allclose(orig_vqf.filter.getQuat6D(), clone_vqf.filter.getQuat6D()))


if __name__ == "__main__":
    unittest.main()
