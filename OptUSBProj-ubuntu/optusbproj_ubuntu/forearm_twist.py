"""Optional, model-based forearm twist inference; not anatomical ground truth.

The two-axis wrist is a soft prior. Optional upper-arm sharing is applied
separately by the hybrid runtime; this solver only estimates forearm residual.
All angles here are radians. The axis follows the actual STL wrist offset.
"""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ForearmTwist:
    def __init__(self):
        self.state = None
        self.at = None
        self.angle = 0.

    def solve(self, forearm, palm, offset, at, *, time_constant=.08, max_speed_deg_s=180.):
        started = time.perf_counter()
        axis = np.asarray(offset, float)
        axis = axis / np.linalg.norm(axis)
        x = np.array([1., 0., 0.])
        x -= axis * (axis @ x)
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        relative = forearm.T @ palm
        rot = lambda v: Rotation.from_rotvec(v).as_matrix()

        def wrist(q):
            return rot(x*q[1]) @ rot(y*q[2])

        def error(q):
            actual = rot(-axis*q[0]) @ relative
            return Rotation.from_matrix(wrist(q).T @ actual).as_rotvec()

        # Weak SAM zero-twist and temporal priors select a continuous solution.
        previous = self.state if self.state is not None else np.zeros(3)
        def residual(q):
            return np.r_[error(q), .015*q[0], .03*(q-previous)]

        bounds = np.deg2rad([170., 90., 45.])
        fit = least_squares(residual, previous, bounds=(-bounds, bounds),
                            max_nfev=24, ftol=1e-5, xtol=1e-5, gtol=1e-5)
        if not fit.success or not np.isfinite(fit.x).all():
            return self.angle, dict(status='求解未收敛，保持补偿', angle_deg=float(np.rad2deg(self.angle)),
                                    solve_ms=(time.perf_counter()-started)*1000)
        self.state = fit.x
        dt = 0. if self.at is None else at-self.at
        self.at = at
        # Start from zero, fade in at subsequent visual frames; no frame-rate dependence.
        dt = min(max(dt, 0.), .25)
        delta = (fit.x[0]-self.angle)*(1. if time_constant == 0 else 1.-np.exp(-dt/time_constant))
        limit = np.deg2rad(max_speed_deg_s)*dt if max_speed_deg_s > 0 else np.inf
        self.angle += np.clip(delta, -limit, limit)
        actual = rot(-axis*self.angle) @ relative
        residual_deg = np.rad2deg(np.linalg.norm(
            Rotation.from_matrix(wrist(fit.x).T @ actual).as_rotvec()))
        return self.angle, dict(status='有效（模型估计）', angle_deg=float(np.rad2deg(self.angle)),
                                target_deg=float(np.rad2deg(fit.x[0])),
                                wrist_deg=np.rad2deg(fit.x[1:]).tolist(),
                                solve_ms=(time.perf_counter()-started)*1000,
                                residual_deg=float(residual_deg))


def twist_rotation(forearm, offset, angle):
    axis = forearm @ np.asarray(offset, float)
    axis /= np.linalg.norm(axis)
    return Rotation.from_rotvec(axis*angle).as_matrix() @ forearm


class TwistPredictor:
    """Propagate a historical three-axis decomposition to the latest IMU time.

    Replaying an anchor rebuilds the internal target, never the display state.
    The spatial wrist Jacobian separates axial from the two swing increments.
    It remains a model-based allocation, not a measured anatomical rotation.
    """
    def __init__(self):
        self.q = None
        self.at = None
        self.angle = 0.
        self.output_at = None
        self.status = '等待历史锚点'
        self.valid = False

    def rebase(self, forearm, palm, offset, q, at):
        self.forearm = forearm.copy()
        self.palm = palm.copy()
        self.q = np.asarray(q).copy()
        self.at = at
        self.axis = np.asarray(offset, float) / np.linalg.norm(offset)
        self.u = np.array([1., 0., 0.])
        self.u -= self.axis*(self.axis @ self.u)
        self.u /= np.linalg.norm(self.u)
        self.v = np.cross(self.axis, self.u)
        self.valid = True
        self.status = 'IMU 高频传播'

    def _jacobian(self, q):
        axial = Rotation.from_rotvec(self.axis*q[0]).as_matrix()
        flex = Rotation.from_rotvec(self.u*q[1]).as_matrix()
        return np.column_stack((self.axis, axial@self.u, axial@flex@self.v))

    def advance(self, palm, at):
        if not self.valid: return False
        if at == self.at: return True
        if at < self.at or at-self.at > .100000001:
            self.valid = False
            self.status = 'IMU 传播间隔无效，保持补偿'
            return False
        rv = self.forearm.T @ Rotation.from_matrix(palm @ self.palm.T).as_rotvec()
        # Keep each integration increment small, including during anchor replay.
        steps = max(1, int(np.ceil(np.linalg.norm(rv)/.08)))
        if steps > 16:
            self.valid = False
            self.status = 'IMU 旋转跳变，保持补偿'
            return False
        increment = rv/steps
        bounds = np.deg2rad([170., 90., 45.])
        for _ in range(steps):
            J = self._jacobian(self.q)
            if np.linalg.svd(J, compute_uv=False)[-1] < .1:
                self.valid = False
                self.status = '手腕分解接近奇异，保持补偿'
                return False
            velocity = np.linalg.solve(J, increment)
            mid = self.q+.5*velocity
            Jmid = self._jacobian(mid)
            if np.linalg.svd(Jmid, compute_uv=False)[-1] < .1:
                self.valid = False
                self.status = '手腕分解接近奇异，保持补偿'
                return False
            self.q = np.clip(self.q+np.linalg.solve(Jmid, increment), -bounds, bounds)
        self.palm = palm.copy()
        self.at = at
        return True

    def output(self, at, *, time_constant, max_speed_deg_s):
        if not self.valid: return self.angle
        # At most one display update per new IMU packet. Anchor replay must
        # not apply smoothing again to historical samples or move time backward.
        if self.output_at is not None and at <= self.output_at: return self.angle
        dt = .02 if self.output_at is None else min(at-self.output_at, .1)
        self.output_at = at
        alpha = 1. if time_constant == 0 else 1.-np.exp(-dt/time_constant)
        delta = (self.q[0]-self.angle)*alpha
        limit = np.deg2rad(max_speed_deg_s)*dt if max_speed_deg_s > 0 else np.inf
        self.angle += np.clip(delta, -limit, limit)
        return self.angle
