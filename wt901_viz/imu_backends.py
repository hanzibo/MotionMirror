"""Online six-axis alternatives; inputs: device seconds, deg/s, g.

No vendor attitude or magnetometer. Long gaps are held, not reconstructed.
VQF's causal uniform grid interpolates only between already received samples;
no future sample is awaited and no extrapolation is used.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .mahony import MahonyIMU


@lru_cache(maxsize=1)
def vqf_available() -> bool:
    try:
        from vqf import VQF  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def quaternion_rotation(q):
    """Scalar-first quaternion: sensor axes -> earth axes."""
    w, x, y, z = np.asarray(q, float)
    return np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                     (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                     (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))


class MahonyBackend(MahonyIMU):
    """GUI default Kp=1, Ki=0; trials did not show a stable integral benefit."""
    def __init__(self, kp=1.0, ki=0.0, max_gap_s=0.2):
        super().__init__(kp, ki)
        self.max_gap_s = max_gap_s
        self.gap_count = 0

    def update(self, stamp, gyro_dps, acc_g):
        if self.previous_time is not None and stamp-self.previous_time > self.max_gap_s:
            # Validate via the core without integrating the unknown interval.
            previous_time, previous_gyro = self.previous_time, self.previous_gyro
            self.previous_time = None
            try:
                result = super().update(stamp, gyro_dps, acc_g)
            except ValueError:
                self.previous_time, self.previous_gyro = previous_time, previous_gyro
                raise
            self.gap_count += 1
            return result
        return super().update(stamp, gyro_dps, acc_g)


class VQFBackend:
    def __init__(self, sample_period_s=None, max_gap_s=0.2):
        from vqf import VQF
        self._factory = VQF
        if sample_period_s is not None and not 0.005 <= sample_period_s <= max_gap_s:
            raise ValueError('VQF sampling period must be between 5 and 200 ms')
        self.sample_period_s = sample_period_s
        self.max_gap_s = max_gap_s
        self.filter = None
        self.rotation = np.eye(3)
        self.up = None
        self.bias = np.zeros(3)
        self.previous_time = None
        self.previous_gyro = None
        self.previous_acc = None
        self.next_time = None
        self._gauge = None
        self.rest_detected = False
        self.gap_count = 0
        self.last_grid_age_s = 0.0
        self._warmup = []

    def __deepcopy__(self, memo):
        from copy import deepcopy
        clone = self.__class__(sample_period_s=self.sample_period_s, max_gap_s=self.max_gap_s)
        memo[id(self)] = clone
        if self.filter is not None:
            new_filter = self._factory(self.sample_period_s)
            new_filter.state = deepcopy(self.filter.state, memo)
            clone.filter = new_filter
        else:
            clone.filter = None
        clone.rotation = deepcopy(self.rotation, memo)
        clone.up = deepcopy(self.up, memo)
        clone.bias = deepcopy(self.bias, memo)
        clone.previous_time = self.previous_time
        clone.previous_gyro = deepcopy(self.previous_gyro, memo)
        clone.previous_acc = deepcopy(self.previous_acc, memo)
        clone.next_time = self.next_time
        clone._gauge = deepcopy(self._gauge, memo)
        clone.rest_detected = self.rest_detected
        clone.gap_count = self.gap_count
        clone.last_grid_age_s = self.last_grid_age_s
        clone._warmup = deepcopy(self._warmup, memo)
        return clone

    def _sample(self, gyro, acc):
        self.filter.update(np.deg2rad(gyro), acc*9.80665)
        raw = quaternion_rotation(self.filter.getQuat6D())
        if self._gauge is None:
            self._gauge = raw.T
            self.up = self._gauge @ np.array((0., 0., 1.))
        self.rotation = self._gauge @ raw
        self.bias = np.asarray(self.filter.getBiasEstimate()[0]).copy()
        self.rest_detected = bool(self.filter.getRestDetected())

    def update(self, stamp, gyro_dps, acc_g):
        gyro, acc = np.asarray(gyro_dps, float), np.asarray(acc_g, float)
        if gyro.shape != (3,) or acc.shape != (3,) or not np.isfinite(np.r_[stamp, gyro, acc]).all():
            raise ValueError('invalid measurement')
        if self.previous_time is not None and stamp <= self.previous_time:
            raise ValueError('timestamps must increase')
        if self.filter is None:
            self._warmup.append((stamp, gyro.copy(), acc.copy()))
            # Infer a robust nominal period from 15 device intervals. A single
            # lost initial packet must not permanently select a slower grid.
            if len(self._warmup) >= 16 or (self.sample_period_s is not None and len(self._warmup) >= 2):
                intervals = np.diff([row[0] for row in self._warmup])
                valid = intervals[(intervals >= .0049) & (intervals <= self.max_gap_s)]
                if self.sample_period_s is not None or len(valid):
                    self.sample_period_s = self.sample_period_s or max(.005, round(float(np.median(valid)), 3))
                    self.filter = self._factory(self.sample_period_s)
                    first, *remaining = self._warmup
                    self._sample(first[1], first[2])
                    self.previous_time, self.previous_gyro, self.previous_acc = first
                    self.next_time = first[0]+self.sample_period_s
                    self._warmup = []
                    for at, rate, acceleration in remaining:
                        self.update(at, rate, acceleration)
                    return self.rotation.copy()
                self._warmup = self._warmup[-16:]
            self.previous_time, self.previous_gyro, self.previous_acc = stamp, gyro.copy(), acc.copy()
            return self.rotation.copy()
        if self.previous_time is not None:
            dt = stamp-self.previous_time
            if dt > self.max_gap_s:
                self.gap_count += 1
                self.next_time = stamp + (self.sample_period_s or .02)
            else:
                # At most 41 steps for the supported period and gap cap.
                while self.next_time <= stamp+1e-9:
                    alpha = float(np.clip((self.next_time-self.previous_time)/dt, 0., 1.))
                    self._sample(self.previous_gyro*(1-alpha)+gyro*alpha,
                                 self.previous_acc*(1-alpha)+acc*alpha)
                    self.next_time += self.sample_period_s
                self.last_grid_age_s = max(0., stamp-(self.next_time-self.sample_period_s))
        self.previous_time, self.previous_gyro, self.previous_acc = stamp, gyro.copy(), acc.copy()
        return self.rotation.copy()
