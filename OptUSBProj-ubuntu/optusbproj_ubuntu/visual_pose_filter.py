"""Filter a normalized visual frame once, before any motion consumer reads it."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

import numpy as np

from .rgbd_pose import MODEL_SOURCES
from .rotation_one_euro import DEFAULT_ROTATION_FILTER, RotationOneEuro

PARAMETERS = ('min_cutoff_hz', 'beta', 'd_cutoff_hz')
DEFAULTS = {'rotation': (True, *DEFAULT_ROTATION_FILTER),
            'translation': (False, 1.5, 5., 1.)}
MAX_GAP_NS = 500_000_000
MODES = {'raw': '原始姿态', 'one_euro': 'One Euro', 'visual_gate': '视觉门控 v2'}
GATE_VERSION = 'vg-aniso-so3-v2'


def gated_pose(estimate):
    result = estimate.diagnostics.get('visual_pose_filter', {})
    if (result.get('algorithm') == GATE_VERSION
            and result.get('source_ns') == estimate.captured_mono_ns):
        return result
    return {}


class VisualPoseFilter:
    def __init__(self, settings=None):
        self.settings = {}
        self.selection = ('one_euro', 0)
        self.configure(dict(DEFAULTS, **(settings or {})))
        self.reset()

    def configure(self, settings):
        mode = settings.get('mode', 'one_euro')
        if mode not in MODES:
            raise ValueError('未知视觉滤波方案')
        settings = {name: tuple(settings[name]) for name in DEFAULTS}
        for enabled, cutoff, beta, velocity in settings.values():
            if (type(enabled) is not bool or not np.isfinite([cutoff, beta, velocity]).all()
                    or not .01 <= cutoff <= 100
                    or not 0 <= beta <= 100 or not .01 <= velocity <= 100):
                raise ValueError('视觉滤波参数超出有效范围')
        if settings['rotation'] != self.settings.get('rotation'):
            self.rotation = RotationOneEuro(*settings['rotation'][1:])
        if settings['translation'] != self.settings.get('translation'):
            self.reset_translation()
        self.settings = settings
        if mode != self.selection[0]:
            self.selection = (mode, self.selection[1] + 1)
            self.reset()

    def reset_stream(self):
        self.selection = (self.selection[0], self.selection[1] + 1)
        self.reset()

    def reset(self):
        self.rotation.reset()
        self.key = self.stamp = self.result = None
        self.reset_translation()

    def reset_translation(self):
        self.position = self.raw_position = self.velocity = None

    def apply(self, estimate, now_ns=None):
        from .sam_visual_preview import JOINTS, rotations

        info = estimate.diagnostics
        if self.selection[0] != 'one_euro':
            return
        source = info.get('observation_source')
        if source not in MODEL_SOURCES:
            return
        stamp = estimate.captured_mono_ns
        age = (time.monotonic_ns() if now_ns is None else now_ns) - stamp
        if not -100_000_000 <= age <= MAX_GAP_NS or not np.all(estimate.valid):
            info.pop('visual_pose_filter', None)
            self.reset()
            return
        key = (source, info.get('vision_epoch'), info.get('target_id'),
               (info.get('sam_transport') or {}).get('session_id'))
        if self.key == key and stamp == self.stamp:
            if self.result is not None:
                info['visual_pose_filter'] = self.result
            return
        if (self.key != key or info.get('reid_recovered')
                or self.stamp is not None and not 0 < stamp - self.stamp <= MAX_GAP_NS):
            self.reset()

        info.pop('visual_pose_filter', None)
        try:
            raw = rotations(estimate, filtered=False)
        except (KeyError, ValueError, TypeError):
            self.reset()
            return

        dt = None if self.stamp is None else (stamp - self.stamp) / 1e9
        result = dict(version=1, source_ns=stamp, config={
            channel: dict(enabled=values[0], **dict(zip(PARAMETERS, values[1:])))
            for channel, values in self.settings.items()})
        if self.settings['rotation'][0]:
            indices = list(JOINTS.values())
            result['joint_indices'] = indices
            result['rotations_cv'] = self.rotation.update(raw[indices], stamp).tolist()
        if self.settings['translation'][0]:
            try:
                root = (np.asarray(info['raw_mhr127'][JOINTS['pelvis']], float)
                        + np.asarray(info['pred_cam_t'], float))
                if root.shape != (3,) or not np.isfinite(root).all() or root[2] < .3:
                    raise ValueError('骨盆位置无效')
                result['pelvis_camera_m'] = self._translation(root, dt).tolist()
            except (KeyError, ValueError, TypeError, IndexError):
                self.reset_translation()
        self.key, self.stamp, self.result = key, stamp, result
        info['visual_pose_filter'] = result

    def _translation(self, raw, dt):
        if self.raw_position is None or dt is None:
            self.position = raw.copy()
            self.velocity = np.zeros(3)
        else:
            _, cutoff, beta, velocity_cutoff = self.settings['translation']
            alpha = RotationOneEuro.alpha
            velocity = (raw - self.raw_position) / dt
            self.velocity += alpha(velocity_cutoff, dt) * (velocity - self.velocity)
            self.position += alpha(cutoff + beta * np.linalg.norm(self.velocity), dt) * (raw - self.position)
        self.raw_position = raw
        return self.position


def load_studio_gate(studio):
    path = Path(studio) / 'studio/body/temporal_stabilizer.py'
    if not path.is_file():
        raise ValueError('所选 Studio 缺少视觉门控 v2，请更新 Studio 或选择其他滤波方案。')
    spec = spec_from_file_location('_wt901_studio_temporal_stabilizer', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TemporalPoseStabilizer.for_mhr127(), module.VisualGatedMeshStabilizer()


class VisualGate:
    """Runs in the pose worker with the same undistorted image used for inference."""

    def __init__(self, studio):
        self.studio = studio
        self.filters = None
        self.key = None
        self.box = None
        self.last_gates = None
        self.last_stamp = None
        self.last_box = None
        self.last_pelvis = None

    def reset(self):
        if self.filters is not None:
            for stage in self.filters:
                stage.reset()
        self.key = self.box = None
        self.last_gates = self.last_stamp = self.last_box = self.last_pelvis = None

    def apply(self, estimate, pose, bgr, key, box=None):
        from .person_target import overlap

        started = time.perf_counter()
        if self.filters is None:
            self.filters = load_studio_gate(self.studio)
        pose_filter, landmarks_filter = self.filters
        points = np.asarray(pose['pred_keypoints_2d'], dtype=np.float32)
        height, width = bgr.shape[:2]
        limits = np.array([width, height], dtype=np.float32)
        if box is None:
            valid = (np.isfinite(points) & (points > 0) & (points < limits)).all(axis=1)
            if valid.sum() < 4:
                raise ValueError('视觉门控缺少有效的人体关键点')
            low, high = points[valid].min(axis=0), points[valid].max(axis=0)
            pad = np.maximum((high - low) * .12, 16)
            box = np.concatenate((low - pad, high + pad))
        box = np.clip(np.asarray(box, dtype=np.float32), 0, np.tile(limits, 2))
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            raise ValueError('视觉门控人体框无效')
        key = (key, bgr.shape[:2])
        if self.box is None or key != self.key or overlap(self.box, box) < .3:
            self.reset()
        self.key, self.box = key, box
        stamp = estimate.captured_mono_ns
        # All WT901 worker adapters supply SAM-native rotations here.
        axes = np.array([1., -1., -1.])[:, None]
        raw_camera = pose['pred_cam_t']
        joints, rotations, camera = pose_filter.step(
            bgr, pose['pred_joint_coords'], axes * pose['pred_global_rots'],
            raw_camera, box, stamp / 1e9, points)
        landmarks, _ = landmarks_filter.step(
            None, pose['pred_keypoints_3d'], raw_camera, box, stamp / 1e9,
            points, external_gates=pose_filter.last_gates)
        if not all(np.isfinite(v).all() for v in (joints, rotations, camera, landmarks)):
            raise ValueError('视觉门控输出无效')
        from .sam_visual_preview import JOINTS

        self.last_gates = np.asarray(pose_filter.last_gates, dtype=np.float64).copy()
        self.last_stamp = stamp
        self.last_box = box.copy()
        self.last_pelvis = np.asarray(joints[JOINTS['pelvis']], dtype=np.float32).reshape(3).copy()

        estimate.diagnostics['visual_pose_filter'] = dict(
            version=1, algorithm=GATE_VERSION, source_ns=stamp,
            joint_indices=list(range(127)), rotations_cv=rotations.tolist(),
            joints_local_m=joints.tolist(), landmarks_local_m=landmarks.tolist(),
            camera_translation_m=camera.tolist(),
            pelvis_camera_m=(joints[JOINTS['pelvis']] + camera).tolist(),
            gate=float(np.max(pose_filter.last_gates)),
            processing_ms=(time.perf_counter() - started) * 1000)
        estimate.completed_mono_ns = time.monotonic_ns()
