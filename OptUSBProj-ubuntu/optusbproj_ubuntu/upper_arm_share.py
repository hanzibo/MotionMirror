"""Optional directional retargeting prior, not measured humeral recruitment."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class UpperArmShareConfig:
    enabled: bool = True
    early_start_deg: float = 0.
    early_gain: float = .8
    late_start_deg: float = 100.
    late_gain: float = .5
    max_angle_deg: float = 30.
    straight_full_deg: float = 5.
    straight_off_deg: float = 25.
    transition_deg: float = 10.
    time_constant_s: float = .04
    max_speed_deg_s: float = 360.
    reverse_left: bool = False
    reverse_right: bool = False

    def validate(self):
        for key, value in asdict(self).items():
            if key in ('enabled', 'reverse_left', 'reverse_right'):
                if not isinstance(value, bool): raise ValueError(key+' 须为布尔值')
            elif not np.isfinite(value) or value < 0:
                raise ValueError('上臂分担参数须为非负有限数')
        if not 0 <= self.early_gain <= 1 or not 0 <= self.late_gain <= 1:
            raise ValueError('上臂分担比例须在 0–1 之间')
        if not self.straight_full_deg < self.straight_off_deg <= 90:
            raise ValueError('伸直全开角须小于退出角，退出角不能超过 90°')
        if self.max_angle_deg > 90 or max(self.early_start_deg, self.late_start_deg) > 170:
            raise ValueError('上臂最大分担不能超过 90°，起始角不能超过 170°')
        if self.transition_deg <= 0:
            raise ValueError('分担过渡宽度须大于 0')
        return self


class UpperArmShare:
    def __init__(self):
        self.angle = 0.
        self.at = None

    def update(self, side, upper_axis, forearm_axis, residual_angle, at, config, *, strength=1.):
        c = config
        u = upper_axis / np.linalg.norm(upper_axis)
        f = forearm_axis / np.linalg.norm(forearm_axis)
        bend = float(np.rad2deg(np.arccos(np.clip(u @ f, -1., 1.))))
        t = np.clip((c.straight_off_deg-bend)/(c.straight_off_deg-c.straight_full_deg), 0., 1.)
        gate = float(t*t*(3.-2.*t))
        # Local distal axes point down in neutral. Mirror left/right; allow the
        # user to reverse either side after visually checking installation axes.
        directed = residual_angle * (1. if side == 'right' else -1.)
        if getattr(c, 'reverse_'+side): directed = -directed
        early = directed < 0.
        start = c.early_start_deg if early else c.late_start_deg
        gain = c.early_gain if early else c.late_gain
        excess = max(0., abs(np.rad2deg(residual_angle))-start)
        width = c.transition_deg
        smooth = excess*excess/(2.*width) if excess < width else excess-width/2.
        budget = min(abs(np.rad2deg(residual_angle)), gain*smooth)*strength
        budget = min(budget, c.max_angle_deg)
        target = float(np.sign(residual_angle)*np.deg2rad(budget)*gate) if c.enabled else 0.
        if self.at is None or at > self.at:
            dt = .02 if self.at is None else min(at-self.at, .1)
            self.at = at
            alpha = 1. if c.time_constant_s == 0 else -np.expm1(-dt/c.time_constant_s)
            limit = np.inf if c.max_speed_deg_s == 0 else np.deg2rad(c.max_speed_deg_s)*dt
            self.angle += float(np.clip((target-self.angle)*alpha, -limit, limit))
        return self.angle, dict(upper_share_deg=float(np.rad2deg(self.angle)),
            upper_target_deg=float(np.rad2deg(target)), elbow_bend_deg=bend,
            upper_input_deg=float(np.rad2deg(residual_angle)), upper_input_strength=float(strength),
            upper_gate=gate, upper_direction='early' if early else 'late',
            upper_policy='directional residual prior; not anatomical measurement')
