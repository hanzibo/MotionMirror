"""Causal speed-adaptive SO(3) low-pass, inspired by Casiez et al. CHI 2012.

Angular speed is rad/s. Each global rotation has an independent scalar speed
state; no Euler angles, matrix element averaging, future frames or GPU work.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_ROTATION_FILTER = (.5, 1., 1.)


class RotationOneEuro:
    def __init__(self, min_cutoff=.5, beta=1., d_cutoff=1., max_gap_s=.5):
        if not all(math.isfinite(x) for x in (min_cutoff,beta,d_cutoff,max_gap_s)) or min_cutoff<=0 or beta<0 or d_cutoff<=0 or max_gap_s<=0:
            raise ValueError('截止频率与间断期限须为正数，速度响应须非负')
        self.min_cutoff=min_cutoff;self.beta=beta;self.d_cutoff=d_cutoff;self.max_gap_s=max_gap_s
        self.reset()

    def reset(self):
        self.stamp=None;self.raw=None;self.filtered=None;self.speed=None

    @staticmethod
    def alpha(cutoff,dt):
        value=2*np.pi*cutoff*dt
        return value/(1+value)

    def update(self, matrices, stamp_ns):
        r=np.asarray(matrices,dtype=float)
        if r.ndim!=3 or r.shape[1:]!=(3,3) or not np.isfinite(r).all() or not np.allclose(r@r.transpose(0,2,1),np.eye(3),atol=1e-3) or np.any(np.linalg.det(r)<.99):
            raise ValueError('滤波输入必须为有限 SO(3) 旋转')
        stamp=int(stamp_ns)
        if self.stamp==stamp:return self.filtered.copy()
        dt=None if self.stamp is None else (stamp-self.stamp)/1e9
        if dt is None or not 0<dt<=self.max_gap_s or self.raw.shape!=r.shape:
            self.raw=r.copy();self.filtered=r.copy();self.speed=np.zeros(len(r));self.stamp=stamp
            return r.copy()
        increment=Rotation.from_matrix(self.raw.transpose(0,2,1)@r).as_rotvec()
        speed=np.linalg.norm(increment,axis=1)/dt
        a=self.alpha(self.d_cutoff,dt)
        self.speed+=a*(speed-self.speed)
        cutoff=self.min_cutoff+self.beta*self.speed
        error=Rotation.from_matrix(self.filtered.transpose(0,2,1)@r).as_rotvec()
        self.filtered=self.filtered@Rotation.from_rotvec(self.alpha(cutoff,dt)[:,None]*error).as_matrix()
        self.raw=r.copy();self.stamp=stamp
        return self.filtered.copy()
