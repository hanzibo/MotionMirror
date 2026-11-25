"""Pack recorded SAM MHR observations into a floor-relative VRM scene replay."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optusbproj_ubuntu.sam_visual_preview import JOINTS, rotations
from optusbproj_ubuntu.skeleton import PARTS


def camera_matrix(k):
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.]])


def smooth(value, dt, seconds=.12):
    size = (3,) + (1,) * (value.ndim - 1)
    return gaussian_filter1d(median_filter(value, size=size, mode="nearest"),
                             seconds / dt, axis=0, mode="nearest")


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError("姿态方向退化")
    return v / norm


def support_intervals(time, toes, basis, reference):
    """Estimate support from toe height and floor-relative speed in the source pose."""
    spans = {"left": [], "right": []}
    segments = np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > .25) + 1)
    stance_height = np.median(toes[reference] @ basis[2], axis=0)
    for rows in segments:
        if len(rows) < 5:
            continue
        times = time[rows]
        sigma = .08 / np.median(np.diff(times))
        projected = gaussian_filter1d(toes[rows] @ basis.T, sigma, axis=0, mode="nearest")
        speed = np.linalg.norm(np.gradient(projected[..., :2], times, axis=0), axis=-1)
        supported = (speed < .15) & (np.abs(projected[..., 2] - stance_height) < .04)
        for side, mask in zip(spans, supported.T):
            boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            for start, stop in boundaries.reshape(-1, 2):
                if times[stop - 1] - times[start] >= .24:
                    spans[side].append([round(float(times[start]), 5), round(float(times[stop - 1]), 5)])
    return spans


class DepthSamples:
    """Subsample calibrated depth into color-camera coordinates using the stored D2C."""
    def __init__(self, recording):
        self.recording = recording
        self.rows = {}
        for line in (recording / "frames.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.rows[row["frame"]] = row
        c = json.loads((recording / "camera.json").read_text())["raw_calibration"]
        k = c["depth_intrinsics"]
        self.color_k = camera_matrix(c["color_intrinsics"])
        self.y, self.x = np.mgrid[0:k["height"]:3, 0:k["width"]:3]
        pixels = np.column_stack((self.x.ravel(), self.y.ravel())).astype(float)
        dist = np.array([c["depth_distortion"].get(name, 0.)
                         for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
        rays = cv2.undistortPoints(pixels, camera_matrix(k), dist).reshape(-1, 2)
        self.rays = np.column_stack((rays, np.ones(len(rays)))) @ np.asarray(c["depth_to_color_R"]).T
        self.offset = np.asarray(c["depth_to_color_t_m"])

    def cloud(self, frame, *, bottom=False):
        row = self.rows[int(frame)]
        path = (self.recording / row["depth"]).resolve()
        path.relative_to(self.recording)
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f"无效深度帧 {frame}")
        depth = raw[self.y, self.x].ravel() * row["depth_scale_mm"] / 1000.
        good = (depth > .15) & (depth < 8)
        if bottom:
            good &= self.y.ravel() >= raw.shape[0] * .70
        return self.rays[good] * depth[good, None] + self.offset

    def floor(self, frames):
        cloud = np.concatenate([self.cloud(frame, bottom=True) for frame in frames])
        rng = np.random.default_rng(901)
        if len(cloud) < 300:
            raise ValueError("初始深度帧没有足够地面采样")
        subsample = cloud[rng.choice(len(cloud), min(len(cloud), 5000), replace=False)]
        winner, count = None, 0
        for _ in range(220):
            a, b, c = subsample[rng.choice(len(subsample), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            if np.linalg.norm(normal) < 1e-6:
                continue
            normal = unit(normal)
            if abs(normal[1]) < .8:
                continue
            offset = float(a @ normal)
            support = np.count_nonzero(np.abs(subsample @ normal - offset) < .018)
            if support > count:
                count, winner = support, (normal, offset)
        if winner is None or count < .20 * len(subsample):
            raise ValueError("深度数据未找到可信的地面平面")
        normal, offset = winner
        inliers = cloud[np.abs(cloud @ normal - offset) < .018]
        center = inliers.mean(0)
        _, _, vt = np.linalg.svd(inliers - center, full_matrices=False)
        normal = vt[-1] if vt[-1, 1] < 0 else -vt[-1]
        return normal, float(center @ normal), len(inliers) / len(cloud)

    def torso_surface(self, frame, xy):
        """Measure a patch between the hip and shoulder midpoints, as visible surface."""
        shoulder = xy[[5, 6]].mean(0)
        hip = xy[[9, 10]].mean(0)
        axis = hip - shoulder
        length = np.linalg.norm(axis)
        width = (np.linalg.norm(xy[5] - xy[6]) + np.linalg.norm(xy[9] - xy[10])) / 2
        if length < 15 or width < 8:
            return np.nan
        direction = axis / length
        side = np.array([-direction[1], direction[0]])
        cloud = self.cloud(frame)
        projected = cloud @ self.color_k.T
        pixels = projected[:, :2] / projected[:, 2:]
        delta = pixels - (shoulder + axis * .55)
        ellipse = ((delta @ direction) / (length * .18))**2 + ((delta @ side) / (width * .24))**2
        sample = cloud[ellipse < 1., 2]
        if len(sample) < 12 or (np.percentile(sample, 75) - np.percentile(sample, 25)) > .20:
            return np.nan
        return np.median(sample)


def make_replay(recording, predictions, output, use_depth=True):
    with np.load(predictions) as data:
        t = data["time"].astype(float)
        if t.ndim != 1 or len(t) < 5 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("姿态序列时间戳无效")
        t -= t[0]
        frame = data["frame"]
        landmarks = data["pred_keypoints_3d"] + data["pred_cam_t"][:, None]
        joint = data["pred_joint_coords"] + data["pred_cam_t"][:, None]
        rot = np.stack([rotations(SimpleNamespace(diagnostics={"raw_mhr127_rotations": r}))
                        for r in data["pred_global_rots"]])
        pixels = data["pred_keypoints_2d"]
        inference_s = data["inference_s"]
    dt = float(np.median(np.diff(t)))
    start = t < 1.65
    if start.sum() < 5:
        raise ValueError("录制需要至少 5 帧初始站立参考")
    depth = DepthSamples(recording)
    up, plane_offset, support = depth.floor(frame[start][::max(1, start.sum() // 5)])
    # Fix the ground basis once; sideways is defined by the subject at the reference pose.
    shoulder = unit(landmarks[:, 5] - landmarks[:, 6])
    hip = unit(landmarks[:, 9] - landmarks[:, 10])
    reference_left = np.median(shoulder[start], axis=0)
    left = unit(reference_left - up * (reference_left @ up))
    forward = np.cross(left, up)
    basis = np.stack([forward, left, up])
    lateral = .70 * shoulder + .30 * hip
    lateral = unit(lateral - (lateral @ up)[:, None] * up)
    facing = np.cross(lateral, up)
    measured_yaw = np.unwrap(np.arctan2(facing @ left, facing @ forward))
    yaw = smooth(measured_yaw, dt)
    yaw -= np.median(yaw[start])

    pelvis = joint[:, JOINTS["pelvis"]].astype(float)
    torso = landmarks[:, [5, 6]].mean(1) * .45 + landmarks[:, [9, 10]].mean(1) * .55
    surface = np.array([depth.torso_surface(f, xy) for f, xy in zip(frame, pixels)])
    observed = np.isfinite(surface)
    if observed[start].sum() < 5:
        raise ValueError("站立参考的躯干区域没有足够的深度数据")
    # Use relative changes in surface depth. The surface does not measure the internal pelvis.
    bias = np.nanmedian((torso[:, 2] - surface)[start])
    z_error = surface + bias - torso[:, 2]
    accepted = observed & (np.abs(z_error) < .8)
    raw_pelvis = pelvis.copy()
    if use_depth and accepted.any():
        # Ramp corrections down over missing sections, holding even the last measurement only nearby.
        indices = np.flatnonzero(accepted)
        correction = np.interp(t, t[indices], z_error[indices])
        samples = t[indices]
        right = np.searchsorted(samples, t)
        gap = np.minimum(np.abs(t - samples[np.maximum(right - 1, 0)]),
                         np.abs(t - samples[np.minimum(right, len(samples) - 1)]))
        correction *= np.clip((.4 - gap) / .25, 0., 1.)
        pelvis *= (1 + correction / pelvis[:, 2])[:, None]

    def ground_path(points):
        horizontal = points @ basis[:2].T
        origin = np.median(horizontal[start], axis=0)
        # Three.js right/forward = WT901 left/forward with the avatar facing the camera.
        return (horizontal - origin)[:, [1, 0]]

    raw_path = ground_path(raw_pelvis)
    path = smooth(ground_path(pelvis), dt)
    path -= np.median(path[start], axis=0)
    names = [p.key for p in PARTS]
    indices = [JOINTS[name] for name in names]
    refs = Rotation.from_matrix(rot[start][:, indices].reshape(-1, 3, 3))
    refs = refs.as_quat().reshape(-1, len(names), 4)
    ref_rot = np.stack([Rotation.from_quat(part).mean().as_matrix() for part in refs.transpose(1, 0, 2)])
    absolute = basis @ rot[:, indices] @ ref_rot.transpose(0, 2, 1) @ basis.T
    # The actor root already supplies the yaw. Strip it from segment orientations exactly once.
    local = Rotation.from_rotvec(-yaw[:, None] * [0, 0, 1]).as_matrix()[:, None] @ absolute
    quat = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(len(t), len(names), 4)
    output.mkdir(parents=True, exist_ok=True)
    label = "SAM + RGB-D" if use_depth else "SAM 单目"
    name = json.loads((recording / "sequence.json").read_text()).get("name", recording.name)
    replay = {"schema": "wt901_vrm_replay_v1", "name": f"{name} · {label}", "parts": names,
              "support": support_intervals(t, landmarks[:, [15, 18]], basis, start),
              "frames": [[round(float(time), 5), *np.round(xz, 5).tolist(), round(float(angle), 6),
                          *np.round(q, 6).ravel().tolist()] for time, xz, angle, q in zip(t, path, yaw, quat)]}
    target = output / ("turn-depth.json" if use_depth else "turn-sam.json")
    target.write_text(json.dumps(replay, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    end = t > 19
    p95_radius = lambda p, mask: float(np.percentile(np.linalg.norm(p[mask]-np.median(p[mask], axis=0), axis=1), 95))
    depth_change = surface - np.nanmedian(surface[start])
    model_change = torso[:, 2] - np.median(torso[start, 2])
    metrics = dict(
        frames=len(t), duration_s=float(t[-1]), fps=1/dt, median_inference_ms=float(np.median(inference_s)*1000),
        floor_normal_cv=up.tolist(), floor_camera_height_m=-plane_offset, floor_inlier_fraction=support,
        depth_valid_frames=int(observed.sum()), depth_used_frames=int(accepted.sum()) if use_depth else 0,
        body_depth_change_rmse_m=float(np.sqrt(np.nanmean((depth_change-model_change)**2))),
        raw_range_xz_m=np.ptp(raw_path, axis=0).tolist(), playback_range_xz_m=np.ptp(path, axis=0).tolist(),
        yaw_range_deg=np.rad2deg([yaw.min(), yaw.max()]).tolist(),
        stationary_start_raw_p95_m=p95_radius(raw_path, start), stationary_start_playback_p95_m=p95_radius(path, start),
        stationary_end_raw_p95_m=p95_radius(raw_path, end) if end.sum() >= 2 else None,
        stationary_end_playback_p95_m=p95_radius(path, end) if end.sum() >= 2 else None,
        end_offset_xz_m=np.median(path[end], axis=0).tolist() if end.any() else None)
    target.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(target.with_suffix(".trace.npz"), t=t, frame=frame, path=path, raw_path=raw_path,
                        yaw=yaw, torso_depth_model=model_change, torso_depth_sensor=depth_change,
                        depth_accepted=accepted, foot_keypoints=landmarks[:, 13:21],
                        floor_normal=up, plane_offset=plane_offset, basis=basis)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--monocular", action="store_true", help="compare without applying the depth correction")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(make_replay(args.recording.resolve(), args.predictions, args.output, not args.monocular), indent=2))
