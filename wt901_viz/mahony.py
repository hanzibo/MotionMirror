"""Six-axis Mahony explicit complementary observer, SO(3) implementation.

Based on Mahony/Hamel/Pflimlin (IEEE TAC 2008), equations 32 and 48.
R maps sensor coordinates to the initial frame. WT static acceleration is up.
Inputs: seconds, degrees/s, g. Internal gyro bias: radians/s.
No magnetometer, vendor attitude, motion gates or static bias pre-fit.
"""
import numpy as np
from wt901_viz.so3_filter import rotation_step


class MahonyIMU:
    def __init__(self, kp=1.0, ki=0.3):
        if not np.isfinite([kp, ki]).all() or kp < 0 or ki < 0:
            raise ValueError('gains must be finite and nonnegative')
        self.kp, self.ki = kp, ki
        self.rotation = np.eye(3)
        self.bias = np.zeros(3)
        self.up = None
        self.previous_time = None
        self.previous_gyro = None

    def update(self, stamp, gyro_dps, acc_g):
        gyro, acc = np.asarray(gyro_dps, float), np.asarray(acc_g, float)
        if gyro.shape != (3,) or acc.shape != (3,) or not np.isfinite(np.r_[stamp, gyro, acc]).all():
            raise ValueError('invalid measurement')
        if self.previous_time is not None and stamp <= self.previous_time:
            raise ValueError('timestamps must increase')
        norm = np.linalg.norm(acc)
        v = acc / norm if norm > 1e-9 else None
        if self.up is None and v is not None:
            self.up = self.rotation @ v
        if self.previous_time is not None:
            dt = stamp - self.previous_time
            # Same trapezoidal measured gyro as the existing estimator.
            rate = np.deg2rad((self.previous_gyro + gyro) * .5)
            error = np.zeros(3) if v is None else np.cross(v, self.rotation.T @ self.up)
            # Explicit integration: attitude uses old bias, then bias advances.
            self.rotation = self.rotation @ rotation_step((rate-self.bias+self.kp*error)*dt)
            self.bias -= self.ki * error * dt
        self.previous_time, self.previous_gyro = stamp, gyro.copy()
        return self.rotation.copy()
