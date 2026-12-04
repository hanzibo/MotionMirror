"""Pure-vision pose runtime, independent of window visibility and robot output."""
import time
from .rgbd_pose import MODEL_SOURCES
from .scene_robot_state import sides_from_transforms, StaleImuInput


class SamFrameUnavailable(ValueError):
    """A missing observation within the same live Fast SAM session."""


class SamObservationStale(StaleImuInput):
    """A SAM capture timestamp outside the permitted freshness window."""


class SamPoseRuntime:
    def __init__(self):
        self.context_check = None
        self.ref = None
        self.epoch = None
        self.active = set()
        self.revision = 0
        self.key = None
        self.mapping_timing = {}
        self.matrices = None
        self.estimate = None
        self.unavailable_frame = None
        self.error = '请打开视觉 STL 预览并倒计时采集参考'

    def reset(self):
        self.revision += 1
        self.key = None

    def invalidate(self, reason):
        self.ref = None
        self.unavailable_frame = None
        self.reset()
        self.error = reason

    def bind(self, estimate):
        from .sam_visual_preview import reference
        self.ref = reference(estimate)
        epoch = estimate.diagnostics.get('vision_epoch')
        if epoch != self.epoch:
            self.unavailable_frame = None
        self.epoch = epoch
        self.reset()

    def note_unavailable(self, epoch, captured_ns, reason):
        if epoch != self.epoch:
            return False
        if self.estimate is not None and captured_ns <= self.estimate.captured_mono_ns:
            return False
        if self.unavailable_frame is not None and captured_ns <= self.unavailable_frame[0]:
            return False
        self.unavailable_frame = (captured_ns, reason)
        return True

    def update(self, estimate):
        from .sam_visual_preview import transforms
        if self.unavailable_frame is not None and estimate.captured_mono_ns > self.unavailable_frame[0]:
            self.unavailable_frame = None
        self.estimate = estimate
        try:
            if self.ref is None: raise ValueError('尚未采集视觉参考')
            if estimate.diagnostics.get('vision_epoch') != self.epoch:
                raise ValueError('视觉会话变化，请重新采集视觉参考')
            key = (estimate.captured_mono_ns, self.revision)
            if key != self.key:
                began = time.monotonic_ns()
                self.matrices = transforms(estimate, self.ref, self.active)
                self.mapping_timing = dict(stl_started_mono_ns=began, stl_completed_mono_ns=time.monotonic_ns())
                self.key = key
            self.error = None
        except (ValueError, KeyError, TypeError) as exc:
            self.key = None
            self.error = str(exc)
        return self.matrices

    def sample(self, sides, hands, *, now=None, max_age_s=.25, demo_hold=False,
               allow_instanthmr=False, allow_fab=False):
        if self.context_check is not None:
            options = {'allow_instanthmr': allow_instanthmr}
            if allow_fab:
                options['allow_fab'] = True
            reason = self.context_check(**options)
            if reason: raise ValueError(reason)
        if self.error or self.estimate is None or self.key is None:
            raise ValueError(self.error or '无有效视觉姿态')
        required = {f'{s}_{p}' for s in sides for p in ('upper_arm', 'forearm')}
        required |= {f'{s}_hand' for s in hands if s in sides}
        if not required <= self.active: raise ValueError('视觉参考配置须启用所选手臂／手分组')
        now = time.monotonic() if now is None else now
        at = self.estimate.captured_mono_ns / 1e9
        age = now-at
        single_person = self.estimate.diagnostics.get('sam_single_person') is True
        backend = self.estimate.diagnostics.get('observation_source')
        model = MODEL_SOURCES.get(backend, 'SAM')
        if backend in ('instanthmr', 'fab') and self.unavailable_frame is not None:
            raise SamFrameUnavailable(self.unavailable_frame[1])
        if demo_hold and single_person:
            if self.unavailable_frame is not None:
                raise SamFrameUnavailable(self.unavailable_frame[1])
            if age > max_age_s:
                raise SamFrameUnavailable(f'{model} 观测已过期（{age*1000:.0f} ms）')
        if not -.1 <= age <= max_age_s:
            raise SamObservationStale(model, '图像采集', age, source='视觉', max_age_s=max_age_s)
        sample = dict(at=at, sides=sides_from_transforms(self.matrices, sides, hands),
                      source_kind='sam', visual_backend=backend, source_age_ms=age*1000,
                      sam_single_person=single_person,
                      source_frame_ns=self.estimate.captured_mono_ns,
                      device_ages_ms={})
        from .scene_pipeline import visual_pipeline
        sample['pipeline'] = visual_pipeline(self.estimate, self.mapping_timing)
        return sample, ('sam', self.epoch, self.revision)


def selected_sample(viewer, sides, hands, manual=False, *, hold_stale_hands=False, demo_visual_hold=False,
                    allow_instanthmr=False, allow_fab=False):
    if getattr(viewer, 'motion_source', 'imu') in ('sam', 'sam_hand_imu'):
        if getattr(viewer, 'replay_mode', False):
            raise ValueError('回放姿态仅用于显示，不能驱动机器人')
        from .sam_hand_imu import selected_runtime
        runtime = selected_runtime(viewer)
        options = {}
        if allow_instanthmr:
            options['allow_instanthmr'] = True
        if allow_fab:
            options['allow_fab'] = True
        if hold_stale_hands and viewer.motion_source == 'sam_hand_imu':
            return runtime.sample(sides, hands, hold_stale_hands=True, **options)
        if demo_visual_hold and viewer.motion_source == 'sam':
            return runtime.sample(sides, hands, demo_hold=True, **options)
        return runtime.sample(sides, hands, **options)
    from .scene_robot_state import pose_sample
    sample, signature = pose_sample(viewer.engine, sides, hands, manual)
    return sample, signature
