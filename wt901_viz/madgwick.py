"""Madgwick 2010 six-axis normalized-gradient filter (report eqs. 25/26/43).

Independent NumPy implementation of the published equations, not modern Fusion.
Inputs: device seconds, deg/s, g. Output maps sensor to its initial frame.
No magnetometer or bias estimator. Zero gyro still permits gravity correction.
"""
import numpy as np


def quaternion_rotation(q):
    w, x, y, z = q
    return np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                     (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                     (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))


class MadgwickBackend:
    def __init__(self, beta=0.1, max_gap_s=0.2):
        if not np.isfinite([beta, max_gap_s]).all() or beta < 0 or max_gap_s <= 0:
            raise ValueError('beta must be nonnegative and gap limit positive')
        self.beta, self.max_gap_s = beta, max_gap_s
        self.quaternion = np.array([1., 0., 0., 0.])
        self.rotation = np.eye(3)
        self.up = None
        self.bias = np.zeros(3)  # Interface only; six-axis filter does not estimate bias.
        self.previous_time = None
        self.gap_count = 0
        self._gauge = np.eye(3)

    def update(self, stamp, gyro_dps, acc_g):
        gyro, acc = np.asarray(gyro_dps, float), np.asarray(acc_g, float)
        if gyro.shape != (3,) or acc.shape != (3,) or not np.isfinite(np.r_[stamp, gyro, acc]).all():
            raise ValueError('invalid measurement')
        if self.previous_time is not None and stamp <= self.previous_time:
            raise ValueError('timestamps must increase')
        dt = None if self.previous_time is None else stamp-self.previous_time
        norm = np.linalg.norm(acc)
        v = acc/norm if norm > 1e-9 else None
        if self.up is None:
            if v is not None:
                # Shortest rotation taking initial measured up to world +Z.
                q = np.r_[1+v[2], v[1], -v[0], 0.]
                if np.linalg.norm(q) < 1e-8:
                    q = np.array([0., 1., 0., 0.])
                self.quaternion = q/np.linalg.norm(q)
                self._gauge = quaternion_rotation(self.quaternion).T
                self.up = v.copy()
            self.previous_time = stamp
            return self.rotation.copy()
        if dt is not None and dt > self.max_gap_s:
            self.gap_count += 1
        elif dt is not None:
            w, x, y, z = self.quaternion
            gx, gy, gz = np.deg2rad(gyro)
            derivative = .5*np.array([-x*gx-y*gy-z*gz,
                w*gx+y*gz-z*gy, w*gy-x*gz+z*gx, w*gz+x*gy-y*gx])
            if v is not None:
                residual = np.array([2*(x*z-w*y), 2*(w*x+y*z), 1-2*(x*x+y*y)])-v
                jacobian = np.array([[-2*y, 2*z, -2*w, 2*x],
                                     [2*x, 2*w, 2*z, 2*y], [0., -4*x, -4*y, 0.]])
                gradient = jacobian.T@residual
                length = np.linalg.norm(gradient)
                if length > 1e-12:
                    derivative -= self.beta*gradient/length
            q = self.quaternion+derivative*dt
            self.quaternion = q/np.linalg.norm(q)
            self.rotation = self._gauge@quaternion_rotation(self.quaternion)
        self.previous_time = stamp
        return self.rotation.copy()
