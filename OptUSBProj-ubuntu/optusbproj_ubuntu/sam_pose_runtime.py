"""Pure-vision pose runtime, independent of window visibility and robot output."""
import time
from .scene_robot_state import sides_from_transforms, StaleImuInput


class SamPoseRuntime:
    def __init__(self):
        self.context_check = None
        self.ref = None
        self.epoch = None
        self.rotation_filter = None
        self.active = set()
        self.revision = 0
        self.key = None
        self.matrices = None
        self.estimate = None
        self.error = '请打开纯 SAM 预览并倒计时采集视觉参考'

    def reset(self):
        self.revision += 1
        self.key = None

    def invalidate(self, reason):
        self.ref = None
        self.reset()
        self.error = reason

    def bind(self, estimate):
        from .sam_visual_preview import reference
        self.ref = reference(estimate)
        self.epoch = estimate.diagnostics.get('vision_epoch')
        self.reset()

    def update(self, estimate):
        from .sam_visual_preview import transforms
        self.estimate = estimate
        try:
            if self.ref is None: raise ValueError('尚未采集纯 SAM 视觉参考')
            if estimate.diagnostics.get('vision_epoch') != self.epoch:
                raise ValueError('SAM 会话变化，请重新采集视觉参考')
            key = (estimate.captured_mono_ns, self.revision)
            if key != self.key:
                self.matrices = transforms(estimate, self.ref, self.rotation_filter, self.active)
                self.key = key
            self.error = None
        except (ValueError, KeyError, TypeError) as exc:
            self.key = None
            self.error = str(exc)
        return self.matrices

    def sample(self, sides, hands, *, now=None, max_age_s=.25):
        if self.context_check is not None:
            reason = self.context_check()
            if reason: raise ValueError(reason)
        if self.error or self.estimate is None or self.key is None:
            raise ValueError(self.error or '无有效视觉姿态')
        required = {f'{s}_{p}' for s in sides for p in ('upper_arm', 'forearm')}
        required |= {f'{s}_hand' for s in hands if s in sides}
        if not required <= self.active: raise ValueError('纯 SAM 预览须启用所选手臂／手分组')
        now = time.monotonic() if now is None else now
        at = self.estimate.captured_mono_ns / 1e9
        age = now-at
        if not -.1 <= age <= max_age_s: raise StaleImuInput('SAM', '图像采集', age, source='视觉', max_age_s=max_age_s)
        sample = dict(at=at, sides=sides_from_transforms(self.matrices, sides, hands),
                      source_kind='sam', source_age_ms=age*1000,
                      source_frame_ns=self.estimate.captured_mono_ns,
                      device_ages_ms={})
        return sample, ('sam', self.epoch, self.revision)


def selected_sample(viewer, sides, hands, manual=False):
    if getattr(viewer, 'motion_source', 'imu') == 'sam':
        if getattr(viewer, 'replay_mode', False):
            raise ValueError('回放姿态仅用于显示，不能驱动机器人')
        return viewer.sam_pose_runtime.sample(sides, hands)
    from .scene_robot_state import pose_sample
    sample, signature = pose_sample(viewer.engine, sides, hands, manual)
    return sample, signature
