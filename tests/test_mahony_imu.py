import unittest
import numpy as np
from experiments.imu_mahony.mahony import MahonyIMU
from wt901_viz.so3_filter import rotation_step

class MahonyTests(unittest.TestCase):
    def test_zero_gyro_corrects_tilt(self):
        f=MahonyIMU(2,0); f.update(0,[0,0,0],[0,0,1])
        f.rotation=rotation_step(np.array([.3,0,0]))
        for i in range(1,501): f.update(i*.01,[0,0,0],[0,0,1])
        self.assertLess(np.linalg.norm(f.rotation.T@f.up-f.up), .0001)
        np.testing.assert_allclose(f.bias,0)

    def test_bias_converges_in_observable_direction(self):
        f=MahonyIMU(1,.3)
        for i in range(6001): f.update(i*.01,[1,0,0],[0,0,1])
        self.assertAlmostEqual(np.rad2deg(f.bias[0]),1,places=3)
        self.assertLess(np.linalg.norm(f.rotation.T@f.up-f.up),.0001)

    def test_arbitrary_initial_gravity_and_invalid_acc(self):
        f=MahonyIMU(); up=np.array([0,-1,0])
        for i in range(101): f.update(i*.02,[0,0,0],up)
        np.testing.assert_allclose(f.rotation,np.eye(3))
        f.update(2.02,[90,0,0],[0,0,0])
        self.assertGreater(np.linalg.norm(f.rotation-np.eye(3)),.01)
        with self.assertRaises(ValueError): f.update(2.02,[0,0,0],up)
        with self.assertRaises(ValueError): MahonyIMU(-1,0)

    def test_gyro_only_and_gravity_axis_unobservable(self):
        f=MahonyIMU()
        for i in range(101): f.update(i*.01,[0,0,90],[0,0,1])
        np.testing.assert_allclose(f.rotation,rotation_step([0,0,np.pi/2]),atol=1e-10)
        np.testing.assert_allclose(f.bias,0,atol=1e-10)

if __name__=='__main__': unittest.main()
