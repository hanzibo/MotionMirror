"""Synthetic timing/geometry regressions; no camera, model or robot output."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.forearm_twist import TwistPredictor
from optusbproj_ubuntu.skeleton import PARTS, PART_BY_KEY
from optusbproj_ubuntu.scene_robot_state import StaleImuInput
import test_sam_hand_imu as hybrid_fixture


def wrist_pose(q, offset, F=None):
    F = np.eye(3) if F is None else F
    a = np.asarray(offset)/np.linalg.norm(offset)
    u = np.array([1., 0., 0.]); u -= a*(a@u); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    rot = lambda x: Rotation.from_rotvec(x).as_matrix()
    return F @ rot(a*q[0]) @ rot(u*q[1]) @ rot(v*q[2])


class PredictorTests(unittest.TestCase):
    def test_wrist_swings_do_not_turn_into_forearm_twist(self):
        F = Rotation.from_euler('xyz', [25, -40, 70], degrees=True).as_matrix()
        for offset in ((0.,0.,-.2724),(0.,.012,-.2724)):
            p = TwistPredictor(); p.rebase(F,F,offset,np.zeros(3),0.)
            for i in range(1,151):
                q = np.deg2rad([0., 35*np.sin(i*.03), 20*np.sin(i*.04)])
                self.assertTrue(p.advance(wrist_pose(q,offset,F),i*.02))
                p.output(i*.02,time_constant=0,max_speed_deg_s=0)
                self.assertLess(abs(np.rad2deg(p.angle)), .15)
                np.testing.assert_allclose(p.q,q,atol=np.deg2rad(.15))

    def test_combined_motion_and_rebase_preserve_present_output(self):
        offset = (0., .012, -.2724)
        F = Rotation.from_euler('xyz', [15,-25,70],degrees=True).as_matrix()
        p = TwistPredictor(); p.rebase(F,F,offset,np.zeros(3),0.)
        frames = []
        for i in range(1,31):
            q = np.deg2rad([2*i, 20*np.sin(i*.02), 15*np.sin(i*.03)])
            H = wrist_pose(q,offset,F); frames.append((i*.02,H,q))
            self.assertTrue(p.advance(H,i*.02))
            p.output(i*.02,time_constant=0,max_speed_deg_s=0)
        self.assertAlmostEqual(np.rad2deg(p.angle),60.,delta=.2)
        before = p.angle
        at,H,q = frames[20]
        p.rebase(F,H,offset,q,at)
        for at,H,q in frames[21:]: self.assertTrue(p.advance(H,at))
        self.assertEqual(before,p.output(frames[-1][0],time_constant=0,max_speed_deg_s=0))
        self.assertAlmostEqual(np.rad2deg(p.q[0]),60.,delta=.2)

    def test_gaps_singularities_and_repeated_packets_hold_output(self):
        offset=(0,0,-1.)
        p=TwistPredictor(); p.rebase(np.eye(3),np.eye(3),offset,np.zeros(3),0.)
        self.assertFalse(p.advance(np.eye(3),.101))
        self.assertEqual(p.output(.101,time_constant=0,max_speed_deg_s=0),0.)
        q=np.array([0.,np.pi/2,0.])
        H=wrist_pose(q,offset); p.rebase(np.eye(3),H,offset,q,1.)
        self.assertFalse(p.advance(Rotation.from_rotvec([.01,0,0]).as_matrix()@H,1.02))
        self.assertIn('奇异',p.status)
        p.rebase(np.eye(3),np.eye(3),offset,np.zeros(3),2.)
        self.assertTrue(p.advance(wrist_pose([1.,0,0],offset),2.02))
        out=p.output(2.02,time_constant=.02,max_speed_deg_s=180.)
        self.assertLessEqual(abs(np.rad2deg(out)),3.600001)
        self.assertEqual(out,p.output(2.02,time_constant=.02,max_speed_deg_s=180.))


class RuntimePredictionTests(unittest.TestCase):
    setUp = hybrid_fixture.HybridTests.setUp

    def feed(self, at, degrees):
        for side in ('left','right'):
            device=side; mode=self.engine.algorithm_modes[side+'_hand']
            offset=PARTS[PART_BY_KEY[side+'_hand']].offset
            self.engine.mode_current[device][mode]=wrist_pose(np.deg2rad([degrees,0,0]),offset)
            self.engine.received_at[device]=at
            self.engine._remember_orientation(device)

    def start(self, fast=True):
        self.at=self.e.captured_mono_ns/1e9
        self.feed(self.at,0.)
        r=self.runtime; r.capture(now=self.at); r.set_twist_enabled(True)
        r.set_twist_response(fast=fast)
        r.compose(('left','right'),self.at)

    def test_new_imu_updates_without_new_sam_and_late_anchor_does_not_rewind(self):
        self.start()
        for i in range(1,7):
            now=self.at+i*.02
            self.feed(now,60.)
            matrices,_=self.runtime.compose(('left','right'),now)
        for side in ('left','right'):
            diag=self.runtime.twist_diagnostics[side]
            self.assertGreater(diag['estimated_deg'],55.)
            self.assertGreater(diag['angle_deg'],27.)
            for idx,original in enumerate(self.visual.matrices):
                np.testing.assert_allclose(matrices[idx][:3,3],original[:3,3])
        previous=[m.copy() for m in matrices]
        output_at={s:self.runtime._twist_predictors[s].output_at for s in ('left','right')}
        # A delayed visual result describes the .08s frame; IMU has reached .12s.
        self.e.captured_mono_ns += 80_000_000
        rebased,_=self.runtime.compose(('left','right'),now)
        for a,b in zip(previous,rebased): np.testing.assert_allclose(a,b,atol=1e-12)
        for side in ('left','right'):
            self.assertEqual(output_at[side],self.runtime._twist_predictors[side].output_at)
        self.feed(self.at+.14,60.)
        self.runtime.compose(('left','right'),self.at+.14)
        for side in ('left','right'):
            self.assertGreater(self.runtime.twist_diagnostics[side]['estimated_deg'],55.)

    def test_legacy_mode_does_not_advance_without_visual_frame(self):
        self.start(fast=False)
        for i in range(1,7):
            now=self.at+i*.02; self.feed(now,60.)
            self.runtime.compose(('left','right'),now)
        self.assertEqual(self.runtime.twist_diagnostics['left']['estimated_deg'],0.)

    def test_new_imus_do_not_renew_visual_freshness(self):
        self.start()
        self.feed(self.at+.26,60.)
        self.runtime.compose(('left','right'),self.at+.26)
        self.assertIn('过期',self.runtime.twist_diagnostics['left']['status'])
        self.assertEqual(self.runtime.twist_diagnostics['left']['estimated_deg'],0.)
        with self.assertRaises(StaleImuInput):
            self.runtime.sample(['left'],['left'],now=self.at+.26)

    def test_gap_holds_until_new_anchor_and_reference_reset_clears_prediction(self):
        self.start()
        self.feed(self.at+.02,20.)
        self.runtime.compose(('left','right'),self.at+.02)
        before = self.runtime.twist_diagnostics['left']['estimated_deg']
        # Derive the synchronized sample from the same integer-ns camera clock.
        # float(at)+.14 can differ from (ns+140000000)/1e9 by one ULP and
        # accidentally request extrapolation across the intentional packet gap.
        anchor_at=(self.e.captured_mono_ns+140_000_000)/1e9
        self.feed(anchor_at,50.)  # 120ms packet gap must not be integrated.
        self.runtime.compose(('left','right'),anchor_at)
        self.assertEqual(self.runtime.twist_diagnostics['left']['estimated_deg'], before)
        self.assertIn('间隔',self.runtime.twist_diagnostics['left']['status'])
        self.e.captured_mono_ns += 140_000_000
        self.runtime.compose(('left','right'),anchor_at)
        self.assertTrue(self.runtime._twist_predictors['left'].valid)
        self.runtime.capture(now=anchor_at)
        self.assertEqual(self.runtime._twist_predictors,{})
        self.engine.epochs['left']='new-session'
        with self.assertRaisesRegex(ValueError,'变化'):
            self.runtime.compose(('left',),anchor_at)

    def test_runtime_rejects_invalid_response_parameters(self):
        for kwargs in ({'time_constant':-.1},{'time_constant':float('nan')},
                       {'max_speed':-1},{'max_speed':float('inf')}):
            with self.assertRaises(ValueError): self.runtime.set_twist_response(**kwargs)
        self.runtime.set_twist_response(time_constant=0,max_speed=0)
        self.assertEqual(self.runtime.twist_time_constant,0.)
        self.assertEqual(self.runtime.twist_max_speed,0.)


if __name__ == '__main__': unittest.main()
