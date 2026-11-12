"""Numerical derivative and paired IK regression on identical tasks."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from optusbproj_ubuntu.scene_robot_model import SceneArm
from test_scene_robot import fixture


class AnalyticTests(unittest.TestCase):
    def test_jacobian_matches_central_differences_for_each_task(self):
        rng = np.random.default_rng(20261112)
        checked = []
        def inspect(fun, x, *, jac, **kwargs):
            J = jac(x)
            h = 1e-6
            numeric = np.column_stack([(fun(x+np.eye(len(x))[i]*h)-fun(x-np.eye(len(x))[i]*h))/(2*h) for i in range(len(x))])
            np.testing.assert_allclose(J, numeric, atol=2e-7, rtol=2e-5)
            checked.append(True)
            return least_squares(fun,x,jac=jac,**kwargs)
        for mode in ('joint','staged'):
            for positions in (False,True):
                for hand in (False,True):
                    m = SceneArm(fixture(), np.full(6,-3.), np.full(6,3.))
                    q = rng.uniform(-.8,.8,6)
                    truth = q+rng.uniform(-.2,.2,6)
                    s,e,w = m.points(truth)
                    directions = [(e-s)/m.lengths[0], (w-e)/m.lengths[1]]
                    segments = {key:m.segment_frame(truth,key)[:3,:3] for key in ('upper_arm','forearm')}
                    R = m.tool_frame(truth)[:3,:3] if hand else None
                    with patch('optusbproj_ubuntu.scene_robot_model.least_squares',side_effect=inspect):
                        m.fit(directions,q,.3,R,positions=(e,w) if positions else None, segment_rotations=segments,solver_mode=mode)
        self.assertEqual(len(checked),12)

    def test_paired_solutions_match_numerical_backend_and_bounds(self):
        rng=np.random.default_rng(42)
        for mode in ('joint','staged'):
            m=SceneArm(fixture(),np.full(6,-3.),np.full(6,3.))
            for _ in range(8):
                previous=rng.uniform(-.8,.8,6); truth=previous+rng.uniform(-.4,.4,6)
                s,e,w=m.points(truth)
                directions=[(e-s)/m.lengths[0],(w-e)/m.lengths[1]]
                args=dict(positions=(e,w),segment_rotations={key:m.segment_frame(truth,key)[:3,:3] for key in ('upper_arm','forearm')},solver_mode=mode)
                m._analytic_jacobian=False
                old=m.fit(directions,previous,.15,m.tool_frame(truth)[:3,:3],**args)
                m._analytic_jacobian=True
                new=m.fit(directions,previous,.15,m.tool_frame(truth)[:3,:3],**args)
                np.testing.assert_allclose(new[0],old[0],atol=2e-5,rtol=1e-4)
                self.assertLessEqual(np.max(np.abs(new[0]-previous)),.150001)
                self.assertLessEqual(abs(new[1]-old[1]),1e-5)

if __name__=='__main__':unittest.main()
