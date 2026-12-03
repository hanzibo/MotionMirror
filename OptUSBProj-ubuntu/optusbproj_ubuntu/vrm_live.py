"""Causal Gemini/SAM tracking for the VRM scene only."""

from math import atan2, exp, pi

import numpy as np
from scipy.spatial.transform import Rotation

from .sam_visual_preview import JOINTS, rotations
from .skeleton import PARTS

PART_INDICES = [JOINTS[part.key] for part in PARTS]
GAP_NS = 350_000_000
CALIBRATION_NS = 2_000_000_000


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6:
        raise ValueError("身体方向无效")
    return v / length


def fit_floor(cloud):
    rng = np.random.default_rng(901)
    if len(cloud) < 200:
        raise ValueError("画面下方没有足够的地面深度")
    cloud = cloud[rng.choice(len(cloud), min(len(cloud), 1600), replace=False)]
    a, b, c = (cloud[rng.integers(len(cloud), size=96)] for _ in range(3))
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    valid = (lengths > 1e-5) & (np.abs(normals[:, 1]) > .8 * lengths)
    if not valid.any():
        raise ValueError("画面下方没有找到地面")
    normals = normals[valid] / lengths[valid, None]
    normals *= np.where(normals[:, 1:2] < 0, 1, -1)
    offsets = np.einsum("ij,ij->i", normals, a[valid])
    residual = np.abs(np.einsum("ij,kj->ik", normals, cloud) - offsets[:, None])
    scores = (residual < .025).sum(axis=1)
    scores[(offsets > -.25) | (offsets < -2.5)] = 0
    best = scores.argmax()
    if scores[best] < len(cloud) * .25:
        raise ValueError("地面深度不连续，请让地面占据画面下方")
    inliers = cloud[residual[best] < .025]
    if np.ptp(inliers[:, 0]) < .35 or np.ptp(inliers[:, 2]) < .3:
        raise ValueError("可见地面范围太小")
    center = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - center, full_matrices=False)
    up = vt[-1] if vt[-1, 1] < 0 else -vt[-1]
    return up, float(up @ center)


def camera_floor(observation):
    import cv2
    from .rgbd_pose import camera_matrix, distortion_coefficients

    depth = observation.rgbd.raw_depth
    calibration = observation.calibration
    y, x = np.mgrid[int(depth.shape[0] * .65):depth.shape[0]:5, 0:depth.shape[1]:5]
    values = depth[y, x] * observation.timing["raw_depth_scale_mm"] / 1000
    valid = (values > .25) & (values < 6)
    pixels = np.column_stack((x[valid], y[valid])).astype(float)
    if len(pixels) < 200:
        raise ValueError("请让 Gemini 看见脚边地面")
    rays = cv2.undistortPoints(pixels, camera_matrix(calibration["depth_intrinsic"]),
                              distortion_coefficients(calibration["depth_distortion"])).reshape(-1, 2)
    points = np.column_stack((rays, np.ones(len(rays)))) * values[valid, None]
    d2c = calibration["depth_to_color"]
    cloud = points @ np.asarray(d2c["rotation"]).T + np.asarray(d2c["translation_mm"]) / 1000
    return fit_floor(cloud)


class LiveVrmMotion:
    def __init__(self):
        self.reset()

    def reset(self):
        self.basis = None
        self.samples = []
        self.stamp = None
        self.contact = np.zeros(2, dtype=bool)
        self.still = np.zeros(2)
        self.sliding = np.zeros(2)
        self.interrupted = False

    def interrupt(self):
        if self.basis is None:
            self.samples.clear()
        self.interrupted = True

    def update(self, estimate, floor):
        stamp = estimate.captured_mono_ns
        if self.stamp is not None and stamp <= self.stamp:
            return None, "等待新相机帧"
        gap = self.interrupted or self.stamp is None or stamp - self.stamp > GAP_NS
        dt = .067 if gap else (stamp - self.stamp) / 1e9
        self.stamp = stamp
        self.interrupted = False

        from .visual_pose_filter import gated_pose

        d = estimate.diagnostics
        gated = gated_pose(estimate)
        translation = np.asarray(gated.get("camera_translation_m", d["pred_cam_t"]), dtype=float)
        landmarks = np.asarray(gated.get("landmarks_local_m", d["raw_mhr70"]), dtype=float) + translation
        pelvis = np.asarray(d["raw_mhr127"][JOINTS["pelvis"]], dtype=float) + translation
        filtered = d.get("visual_pose_filter", {})
        if filtered.get("version") == 1 and filtered.get("source_ns") == stamp and "pelvis_camera_m" in filtered:
            pelvis = np.asarray(filtered["pelvis_camera_m"], dtype=float)
        toes = landmarks[[15, 18]]
        segments = rotations(estimate)[PART_INDICES]
        if not np.isfinite(landmarks).all() or not np.isfinite(pelvis).all() or pelvis[2] < .3:
            raise ValueError("等待有效的全身三维姿态")
        upper = unit(landmarks[5] - landmarks[6])
        lower = unit(landmarks[9] - landmarks[10])
        lateral = .7 * upper + .3 * lower
        if self.basis is None:
            if gap:
                self.samples.clear()
            up, offset = floor
            if np.any(np.abs(toes @ up - offset) > .28):
                raise ValueError("脚尖与地面深度不符，请自然站立并保持全身入镜")
            self.samples.append((stamp, pelvis, toes, upper, segments))
            elapsed = stamp - self.samples[0][0]
            if elapsed < CALIBRATION_NS or len(self.samples) < 8:
                return None, f"自然下垂并站稳 · 已采集 {elapsed / 1e9:.1f} / 2.0 s"
            _, hips, feet, shoulders, rests = zip(*self.samples)
            hips = np.asarray(hips)
            # Model-space depth itself can drift by a few centimeters while stationary.
            if np.max(np.ptp(hips, axis=0)) > .16 or np.max(np.ptp(feet, axis=0)) > .18:
                self.samples.clear()
                return None, "参考期间移动过大 · 请站稳重新采集"
            reference_left = np.mean(shoulders, axis=0)
            left = unit(reference_left - up * (reference_left @ up))
            self.basis = np.stack([np.cross(left, up), left, up])
            self.origin = np.median(hips, axis=0)
            self.toe_reference = np.median(feet, axis=0) @ up
            self.standing_height = float(self.origin @ up - np.mean(self.toe_reference))
            if not .25 <= self.standing_height <= 1.5:
                self.reset()
                raise ValueError("骨盆到脚尖的参考高度无效，请站直重新采集")
            self.rest = np.stack([Rotation.from_matrix(r).mean().as_matrix()
                                  for r in np.asarray(rests).transpose(1, 0, 2, 3)])
            self.samples.clear()
            self.path = np.zeros(2)
            self.yaw = 0.
            gap = True

        forward, left, up = self.basis
        candidate = (pelvis - self.origin) @ self.basis[[1, 0]].T
        facing = np.cross(unit(lateral - up * (lateral @ up)), up)
        yaw = atan2(facing @ left, facing @ forward)
        if np.linalg.norm(candidate - self.path) > .65:
            raise ValueError("位置突变 · 保持画面，必要时重新校准")
        blend = 1 - exp(-dt / .075)
        change = (candidate - self.path) * blend
        # Limit resumption to a continuous trajectory even after a short dropout.
        self.path += change * min(1., 2.2 * dt / max(1e-9, np.linalg.norm(change)))
        turn = (yaw - self.yaw + pi) % (2 * pi) - pi
        self.yaw += float(np.clip(turn * blend, -5 * dt, 5 * dt))
        # Keep this dimensionless so the avatar can scale it to its own legs.
        pelvis_height = float((pelvis - self.origin) @ up / self.standing_height)

        if gap:
            self.filtered_toes = toes.copy()
            self.contact[:] = False
            self.still[:] = 0
            self.sliding[:] = 0
        else:
            previous = self.filtered_toes.copy()
            self.filtered_toes += (toes - previous) * (1 - exp(-dt / .065))
            speed = np.linalg.norm((self.filtered_toes - previous) @ self.basis[:2].T, axis=1) / dt
            height = np.abs(self.filtered_toes @ up - self.toe_reference)
            rise = toes @ up - self.toe_reference
            # A low step may never reach the old 8.5 cm release threshold.
            # Release early when upward and horizontal motion agree.
            lifted = (rise > .045) | ((rise > .025) & (speed > .28))
            enter = (speed < .15) & (height < .055) & ~lifted
            # A single lateral spike can be prediction noise. Clear vertical
            # lift-off still releases support immediately.
            self.sliding = np.where(speed > .28, self.sliding + dt, 0.)
            leave = (self.sliding >= .10) | (height > .085) | lifted
            self.still = np.where(enter, self.still + dt, 0.)
            self.contact = (self.contact & ~leave) | (self.still >= .13)

        absolute = self.basis @ segments @ self.rest.transpose(0, 2, 1) @ self.basis.T
        unturn = Rotation.from_rotvec([0, 0, -self.yaw]).as_matrix()
        quats = Rotation.from_matrix(unturn @ absolute).as_quat()
        return dict(x=float(self.path[0]), z=float(self.path[1]), yaw=self.yaw, resumed=gap,
                    pelvis_height=float(np.clip(pelvis_height, -.85, .6)),
                    support=self.contact.tolist(),
                    rotations={part.key: quat.tolist() for part, quat in zip(PARTS, quats)}), ""
