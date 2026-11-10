import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.rotation_one_euro import RotationOneEuro

class FilterTests(unittest.TestCase):
    def r(self,angle):return Rotation.from_euler('z',[angle],degrees=True).as_matrix().reshape(-1,3,3)
    def test_stationary_jitter_and_so3(self):
        rng=np.random.default_rng(23);raw=[];out=[];f=RotationOneEuro()
        for i in range(150):
            r=Rotation.from_rotvec(rng.normal(0,.02,(6,3))).as_matrix();saved=r.copy()
            y=f.update(r,i*100_000_000)
            np.testing.assert_array_equal(r,saved)
            np.testing.assert_allclose(y@y.transpose(0,2,1),np.tile(np.eye(3),(6,1,1)),atol=1e-10)
            if i>30:raw.append(np.linalg.norm(Rotation.from_matrix(r).as_rotvec()));out.append(np.linalg.norm(Rotation.from_matrix(y).as_rotvec()))
        self.assertLess(np.mean(out),np.mean(raw)*.7)
    def test_beta_improves_motion_response(self):
        slow=RotationOneEuro(beta=0);fast=RotationOneEuro(beta=2)
        for i in range(20):
            x=self.r(i*5);a=slow.update(x,i*100_000_000);b=fast.update(x,i*100_000_000)
        error=lambda y:np.linalg.norm(Rotation.from_matrix(y.transpose(0,2,1)@x).as_rotvec())
        self.assertLess(error(b),error(a))
    def test_duplicate_gap_backward_and_reset(self):
        f=RotationOneEuro();f.update(self.r(0),100_000_000)
        y=f.update(self.r(20),200_000_000)
        np.testing.assert_array_equal(f.update(self.r(90),200_000_000),y)
        np.testing.assert_allclose(f.update(self.r(90),900_000_000),self.r(90))
        np.testing.assert_allclose(f.update(self.r(30),100_000_000),self.r(30))
        f.reset();np.testing.assert_allclose(f.update(self.r(60),200_000_000),self.r(60))
    def test_short_arc_at_angle_boundary(self):
        f=RotationOneEuro(beta=0);f.update(self.r(179),0);y=f.update(self.r(-179),100_000_000)
        angle=Rotation.from_matrix(y).magnitude()[0]
        self.assertGreater(angle,np.radians(178))
    def test_validation(self):
        for args in [(0,.5,1),(1,-1,1),(1,.5,float('nan'))]:
            with self.assertRaises(ValueError):RotationOneEuro(*args)
        with self.assertRaises(ValueError):RotationOneEuro().update(np.zeros((1,3,3)),0)
