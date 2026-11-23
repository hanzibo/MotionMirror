"""Acceleration-limited joint commands for the opt-in SAM demo."""
import numpy as np

from .real_robot_trajectory import AccelerationStop, stopping_boundary
from .x1_live import NOMINAL_TICK_S


class SceneDemoMotion:
    def __init__(self, models, arm_speed, wrist_speed):
        import ruckig
        self.ruckig = ruckig
        self.planner = ruckig.Ruckig(1, NOMINAL_TICK_S)
        self.models = models
        self.speed = np.deg2rad([arm_speed]*4 + [wrist_speed]*2)
        self.acceleration = 2*self.speed
        self.velocity = {}
        self.current_acceleration = {}

    def step(self, previous, targets, *, braking=False):
        commands, velocities, accelerations = {}, {}, {}
        for side, q in targets.items():
            model = self.models[side]
            velocity_before = self.velocity.get(side, np.zeros(6))
            acceleration_before = self.current_acceleration.get(side, np.zeros(6))
            commands[side], velocities[side], accelerations[side] = np.empty((3, 6))
            for i, (position, target) in enumerate(zip(previous[side], q)):
                v, a = velocity_before[i], acceleration_before[i]
                speed, accel = self.speed[i], self.acceleration[i]
                if braking:
                    plan = AccelerationStop(position, v, accel)
                else:
                    target = float(np.clip(target, model.lower[i], model.upper[i]))
                    plan = stopping_boundary(position, v, a, target, speed, accel)
                    if plan is None:
                        r = self.ruckig
                        inp = r.InputParameter(1)
                        inp.current_position, inp.current_velocity, inp.current_acceleration = [position], [v], [a]
                        inp.target_position, inp.target_velocity, inp.target_acceleration = [target], [0.], [0.]
                        inp.max_velocity, inp.max_acceleration = [speed], [accel]
                        plan = r.Trajectory(1)
                        if int(self.planner.calculate(inp, plan)) < 0:
                            raise ValueError('仿真随动轨迹无法生成')
                extent = plan.position_extrema[0]
                if extent.min < model.lower[i]-1e-7 or extent.max > model.upper[i]+1e-7:
                    raise ValueError('仿真随动轨迹超出场景关节范围')
                (angle,), (velocity,), (acceleration,) = plan.at_time(NOMINAL_TICK_S)
                commands[side][i] = np.clip(angle, model.lower[i], model.upper[i])
                velocities[side][i] = velocity
                accelerations[side][i] = acceleration
        return commands, velocities, accelerations

    def commit(self, trajectory):
        _, velocities, accelerations = trajectory
        self.velocity.update(velocities)
        self.current_acceleration.update(accelerations)

    def moving(self):
        return any(np.any(np.abs(v) > 1e-8) for v in self.velocity.values())
