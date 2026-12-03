"""SAM segments and IMU palms, with optional aligned forearm twist inference."""
import time
from dataclasses import asdict, replace
import numpy as np
from .skeleton import PART_BY_KEY, PARTS
from .forearm_twist import ForearmTwist, TwistPredictor, twist_rotation
from .axis_mapping import mapping_matrix
from .upper_arm_share import UpperArmShare, UpperArmShareConfig
from .scene_robot_state import StaleImuInput, sides_from_transforms


class SamHandImuRuntime:
    source_kind = 'sam_hand_imu'

    def __init__(self, visual, engine):
        self.visual = visual
        self.engine = engine
        self.references = {}
        self.generation = 0
        self.last_ages = {}
        self.twist_enabled = True
        self.twist_strength = .2
        self.twist_fast = True
        self.twist_time_constant = .02
        self.twist_max_speed = 720.
        self.twist_diagnostics = {}
        self._twist_solvers = {}
        self._twist_keys = {}
        self._twist_predictors = {}
        self._visual_reference = None
        self.upper_share_config = UpperArmShareConfig()
        self._upper_shares = {}

    def set_upper_share(self, **changes):
        config = replace(self.upper_share_config, **changes).validate()
        if config == self.upper_share_config: return
        self.upper_share_config = config
        self.generation += 1
        self._reset_twist()

    def set_twist_enabled(self, enabled):
        if self.twist_enabled == bool(enabled): return
        self.twist_enabled = bool(enabled)
        self.generation += 1
        self._reset_twist()

    def set_twist_strength(self, strength):
        strength = float(strength)
        if not np.isfinite(strength) or not 0. <= strength <= 1.:
            raise ValueError('前臂补偿比例须在 0–1 之间')
        if strength == self.twist_strength: return
        self.twist_strength = strength
        self.generation += 1
        self._reset_twist()

    def set_twist_response(self, *, fast=None, time_constant=None, max_speed=None):
        fast = self.twist_fast if fast is None else bool(fast)
        tau = self.twist_time_constant if time_constant is None else float(time_constant)
        speed = self.twist_max_speed if max_speed is None else float(max_speed)
        if not np.isfinite(tau) or tau < 0 or not np.isfinite(speed) or speed < 0:
            raise ValueError('补偿时间常数与限速须为非负有限数；0 表示关闭对应平滑／限速')
        if (fast, tau, speed) == (self.twist_fast, self.twist_time_constant, self.twist_max_speed): return
        self.twist_fast, self.twist_time_constant, self.twist_max_speed = fast, tau, speed
        self.generation += 1
        self._reset_twist()

    def retarget_hand_relative_rotation(self, side, matrices):
        """X1 roll actuator represents pronation as well as wrist motion.

        F_sam.T @ H == (F_sam.T @ F_corrected) @ (F_corrected.T @ H).
        Restore the allocated twist through SO(3) composition, not Euler sums.
        Keeping the pre-correction SAM frame also makes the robot target
        independent of delayed twist estimation and of display strength.
        """
        forearm = self.visual.matrices[PART_BY_KEY[side+'_forearm']][:3, :3]
        return forearm.T @ matrices[PART_BY_KEY[side+'_hand']][:3, :3]

    def _reset_twist(self):
        self._twist_solvers.clear()
        self._twist_keys.clear()
        self._twist_predictors.clear()
        self.twist_diagnostics.clear()
        self._upper_shares.clear()

    def __getattr__(self, name):
        return getattr(self.visual, name)

    @property
    def revision(self):
        return (self.visual.revision, self.generation)

    def signature(self, side):
        key = side+'_hand'; e = self.engine
        device = e.assignments.get(key)
        if not device: raise ValueError(key+' 未分配手背 IMU')
        basis = e.continuous_basis.get(key)
        if basis is None: basis = mapping_matrix(e.axis_mappings[key])
        return (device, e.epochs.get(device), e.algorithm_modes[key], basis.tobytes()), basis

    def capture(self, sides=('left', 'right'), now=None):
        now = time.monotonic() if now is None else now
        refs = {}
        for side in sides:
            sig, basis = self.signature(side)
            self.check_age(side, sig[0], now)
            current = self.engine.current_for(sig[0], sig[2])
            if current is None: raise ValueError(side+' 缺少手背姿态')
            refs[side] = (sig, basis.copy(), current.copy())
        if len({r[0][0] for r in refs.values()}) != len(refs):
            raise ValueError('左右手背必须使用不同 IMU')
        self.references = refs
        self.generation += 1
        self._reset_twist()

    def check_age(self, side, device, now, *, hold_stale_hands=False):
        age = now-self.engine.received_at.get(device, -np.inf)
        if not np.isfinite(age) or age < -.1 or (age > .25 and not hold_stale_hands):
            raise StaleImuInput(side+'_hand', device, age)
        return age

    def compose(self, hands, now, *, hold_stale_hands=False):
        if self.visual.matrices is None: raise ValueError('尚无 SAM STL 姿态')
        matrices = [m.copy() for m in self.visual.matrices]
        reference = (id(self.visual.ref), self.visual.epoch)
        if reference != self._visual_reference:
            self._reset_twist()
            self._visual_reference = reference
        ages = {}
        for side in hands:
            if side not in self.references: raise ValueError(side+' 请倒计时采集手背 IMU 参考')
            sig, basis, neutral = self.references[side]
            if self.signature(side)[0] != sig:
                raise ValueError(side+' 手背设备／算法／映射已变化，请重采参考')
            age = self.check_age(side, sig[0], now, hold_stale_hands=hold_stale_hands)
            ages[side+'_hand'] = age*1000
            current = self.engine.current_for(sig[0], sig[2])
            if current is None: raise ValueError(side+' 缺少手背姿态')
            # STL standard neutral has identity global rotation. Never use SAM palm.
            matrices[PART_BY_KEY[side+'_hand']][:3, :3] = basis @ neutral.T @ current @ basis.T
            if self.twist_enabled:
                self._apply_twist(side, matrices, sig, basis, neutral, now, held=age > .25)
        self.last_ages = ages
        return matrices, ages

    def _apply_twist(self, side, matrices, sig, basis, neutral, now, *, held=False):
        started = time.perf_counter()
        stamp_ns = self.visual.estimate.captured_mono_ns
        at = stamp_ns/1e9
        solver = self._twist_solvers.setdefault(side, ForearmTwist())
        predictor = self._twist_predictors.setdefault(side, TwistPredictor())
        forearm = matrices[PART_BY_KEY[side+'_forearm']]
        offset = PARTS[PART_BY_KEY[side+'_hand']].offset
        valid_visual = not self.visual.error and self.visual.key is not None and -.1 <= now-at <= .25
        if held:
            self.twist_diagnostics[side] = dict(status='手背 IMU 断流，保持补偿')
        elif not valid_visual:
            self.twist_diagnostics[side] = dict(status='视觉无效／过期，保持补偿')
        elif self._twist_keys.get(side) != stamp_ns:
            # A stale/out-of-order frame must never advance the temporal estimator.
            if solver.at is not None and at <= solver.at:
                self.twist_diagnostics[side] = dict(status='视觉时间倒退，保持补偿')
                predictor.valid = False
            else:
                aligned = self.engine.orientation_at(sig[0], sig[2], at)
                if aligned is None:
                    self.twist_diagnostics[side] = dict(status='无同步 IMU／间隔超过 100 ms，保持补偿')
                    predictor.valid = False
                else:
                    if solver.at is not None and at-solver.at > .5:
                        solver.at = at-.05  # Resume gradually; never jump back to zero.
                    palm = basis @ neutral.T @ aligned @ basis.T
                    _, diag = solver.solve(forearm[:3, :3], palm, offset, at,
                        time_constant=self.twist_time_constant, max_speed_deg_s=self.twist_max_speed)
                    self.twist_diagnostics[side] = diag
                    if 'target_deg' in diag:
                        diag['anchor_target_deg'] = diag['target_deg']
                        predictor.rebase(forearm[:3, :3], palm, offset, solver.state, at)
                    else:
                        predictor.valid = False
            self._twist_keys[side] = stamp_ns
        angle = solver.angle
        latest_at = self.engine.received_at[sig[0]]
        if self.twist_fast:
            angle = predictor.angle
            if not held and valid_visual and predictor.valid:
                for received, modes in self.engine.orientation_history.get(sig[0], ()):
                    if predictor.at < received <= latest_at:
                        value = modes.get(sig[2])
                        if value is None:
                            predictor.valid = False
                            predictor.status = '历史姿态算法缺失，保持补偿'
                            break
                        if not predictor.advance(basis @ neutral.T @ value @ basis.T, received): break
                # Include the latest sample, also for sources without a full history row.
                if predictor.valid:
                    value = self.engine.current_for(sig[0], sig[2])
                    predictor.advance(basis @ neutral.T @ value @ basis.T, latest_at)
                angle = predictor.output(latest_at, time_constant=self.twist_time_constant,
                                         max_speed_deg_s=self.twist_max_speed)
                self.twist_diagnostics[side]['status'] = predictor.status
            if predictor.q is not None:
                self.twist_diagnostics[side]['target_deg'] = float(np.rad2deg(predictor.q[0]))
        forearm[:3, :3] = twist_rotation(forearm[:3, :3], offset, self.twist_strength*angle)
        if self.upper_share_config.enabled:
            upper = matrices[PART_BY_KEY[side+'_upper_arm']]
            upper_offset = PARTS[PART_BY_KEY[side+'_forearm']].offset
            sharing = self._upper_shares.setdefault(side, UpperArmShare())
            if not held and valid_visual and (not self.twist_fast or predictor.valid) and 'target_deg' in self.twist_diagnostics[side]:
                shared, share_diag = sharing.update(side,
                    upper[:3, :3] @ np.asarray(upper_offset),
                    forearm[:3, :3] @ np.asarray(offset),
                    angle, now, self.upper_share_config, strength=self.twist_strength)
            else:
                shared = sharing.angle
                share_diag = dict(upper_share_deg=float(np.rad2deg(shared)), upper_policy='input invalid; hold')
            # Change U globally once. F and H remain independent global frames:
            # relative U.T@F changes without double-rotating the distal chain.
            upper[:3, :3] = twist_rotation(upper[:3, :3], upper_offset, shared)
            self.twist_diagnostics[side].update(share_diag)
        self.twist_diagnostics[side].update(angle_deg=float(np.rad2deg(self.twist_strength*angle)),
            estimated_deg=float(np.rad2deg(angle)), strength=self.twist_strength,
            fast=self.twist_fast, time_constant_s=self.twist_time_constant,
            max_speed_deg_s=self.twist_max_speed, visual_age_ms=(now-at)*1000,
            imu_age_ms=(now-latest_at)*1000, output_imu_ns=None if predictor.output_at is None else round(predictor.output_at*1e9),
            update_ms=(time.perf_counter()-started)*1000)

    def reference_record(self):
        return {side: dict(device_id=sig[0], epoch=sig[1], mode=sig[2],
                           basis=b.tolist(), neutral=n.tolist())
                for side, (sig, b, n) in self.references.items()}

    @property
    def matrices(self):
        return self.preview_pose()[0]

    def preview_pose(self):
        """Use IMU for the captured sides and SAM for the rest of the preview."""
        if not self.references:
            raise ValueError('请倒计时采集所需侧的手背 IMU 参考')
        return self.compose(tuple(self.references), time.monotonic())

    def sample(self, sides, hands, *, now=None, max_age_s=.25, hold_stale_hands=False,
               allow_instanthmr=False, allow_fab=False):
        now = time.monotonic() if now is None else now
        sample, signature = self.visual.sample(
            sides, hands, now=now, max_age_s=max_age_s,
            demo_hold=hold_stale_hands, allow_instanthmr=allow_instanthmr,
            **({'allow_fab': True} if allow_fab else {}))
        imu_sides = list(sides) if self.twist_enabled else [s for s in hands if s in sides]
        began = time.monotonic_ns()
        matrices, ages = self.compose(imu_sides, now, hold_stale_hands=hold_stale_hands)
        sample['pipeline'].update(hybrid_started_mono_ns=began, hybrid_completed_mono_ns=time.monotonic_ns())
        sample.update(sides=sides_from_transforms(matrices, sides, hands),
                      source_kind=self.source_kind, device_ages_ms=ages,
                      hold_stale_hands=hold_stale_hands,
                      held_hands=[s for s in imu_sides if ages[s+'_hand'] > 250.],
                      forearm_twist_enabled=self.twist_enabled,
                      forearm_twist_strength=self.twist_strength,
                      upper_arm_share_config=asdict(self.upper_share_config),
                      forearm_twist_response=dict(fast=self.twist_fast, time_constant_s=self.twist_time_constant,
                                                  max_speed_deg_s=self.twist_max_speed),
                      forearm_twist={s: dict(self.twist_diagnostics[s]) for s in imu_sides if s in self.twist_diagnostics},
                      hand_time_policy='latest IMU palms; camera-time SAM segments; optional host-time IMU propagated forearm twist')
        return sample, (self.source_kind, signature, self.generation,
                        tuple(self.signature(s)[0] for s in imu_sides))


def selected_runtime(viewer):
    return (viewer.sam_hand_imu_runtime if viewer.motion_source == 'sam_hand_imu'
            else viewer.sam_pose_runtime)
