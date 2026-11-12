"""Directional-prior continuity and global/relative frame contracts."""
from dataclasses import replace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.upper_arm_share import UpperArmShare, UpperArmShareConfig
from optusbproj_ubuntu.skeleton import PART_BY_KEY, PARTS


class ShareTests(unittest.TestCase):
    def setUp(self):
        self.config = UpperArmShareConfig(enabled=True, late_start_deg=60., time_constant_s=0., max_speed_deg_s=0.)
        self.axis = np.array([0., 0., -1.])

    def value(self, angle, side='right', bend=0., config=None):
        f = Rotation.from_euler('x', bend, degrees=True).apply(self.axis)
        return UpperArmShare().update(side, self.axis, f, np.deg2rad(angle), 1., config or self.config)

    def test_mirrored_asymmetry_and_reverse(self):
        early, _ = self.value(-40)
        late, _ = self.value(40)
        self.assertLess(early, 0.)
        self.assertEqual(late, 0.)
        self.assertAlmostEqual(self.value(40, 'left')[0], -early)
        self.assertAlmostEqual(self.value(-40, 'left')[0], -late)
        self.assertAlmostEqual(self.value(-40, config=replace(self.config, reverse_right=True))[0], -late)
        self.assertGreater(self.value(100)[0], 0.)

    def test_late_threshold_uses_unscaled_angle_strength_only_scales_output(self):
        c = self.config
        first, diag = UpperArmShare().update('right', self.axis, self.axis, np.deg2rad(100.), 1., c, strength=.25)
        self.assertGreater(first, 0.)  # old .25*100 < 60 would never trigger
        self.assertAlmostEqual(diag['upper_input_deg'],100.)
        full, _ = self.value(100.)
        self.assertAlmostEqual(first, full*.25)
        self.assertEqual(UpperArmShare().update('right', self.axis, self.axis, 1., 1., c,strength=0.)[0], 0.)

    def test_budget_cap_bent_exit_and_neutral(self):
        for angle in np.linspace(-170, 170, 137):
            value, _ = self.value(angle)
            self.assertLessEqual(abs(value), min(abs(np.deg2rad(angle)), np.deg2rad(30))+1e-12)
            self.assertEqual(self.value(angle, bend=40)[0], 0.)
        self.assertEqual(self.value(0)[0], 0.)
        self.assertEqual(self.value(-80, config=replace(self.config, enabled=False))[0], 0.)

    def test_smooth_threshold_gate_and_output_timing(self):
        for boundary in (0., 60., 70.):
            self.assertLess(abs(self.value(boundary+.0001)[0]-self.value(boundary-.0001)[0]), 1e-5)
        for boundary in (5., 25.):
            self.assertLess(abs(self.value(-80, bend=boundary+.0001)[0]-self.value(-80, bend=boundary-.0001)[0]), 1e-5)
        c = replace(self.config, time_constant_s=.04, max_speed_deg_s=100.)
        state = UpperArmShare()
        a, _ = state.update('right', self.axis, self.axis, -1., 1., c)
        b, _ = state.update('right', self.axis, self.axis, -1., 1., c)
        self.assertEqual(a, b)
        self.assertLessEqual(abs(a), np.deg2rad(2.)+1e-12)
        for i in range(1, 100):
            previous = state.angle
            state.update('right', self.axis, self.axis, 0., 1.+i*.02, c)
            self.assertLessEqual(abs(previous-state.angle), np.deg2rad(2.)+1e-12)
        self.assertLess(abs(state.angle), 1e-10)

    def test_invalid_config_is_atomic(self):
        from optusbproj_ubuntu.sam_hand_imu import SamHandImuRuntime
        from types import SimpleNamespace
        r = SamHandImuRuntime(SimpleNamespace(), None)
        for changes in ({'early_gain':1.1}, {'max_angle_deg':100}, {'time_constant_s':float('nan')},
                        {'straight_full_deg':25.}, {'transition_deg':0.}, {'enabled':1}):
            with self.assertRaises(ValueError): r.set_upper_share(**changes)
            self.assertEqual(r.generation, 0)
        r.set_upper_share(enabled=False)
        self.assertEqual(r.generation, 1)

    def test_ui_changes_stop_simulation_and_restore_on_busy_or_invalid(self):
        from PySide6 import QtWidgets
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        from optusbproj_ubuntu.fusion_gui import FusionWindow
        from pathlib import Path
        import tempfile
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        class Source:
            def seen_devices(self, max_age=3): return {}
            def close(self): pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            w = FusionWindow(Source(), Path(folder)/'settings.json', {}, {}, camera_source='orbbec')
            w.poll_timer.stop(); w.stats_timer.stop(); w.workspace_status_timer.stop()
            try:
                controls = w.sam_upper_share_controls
                self.assertTrue(controls['enabled'].isChecked())
                self.assertEqual(controls['late_start_deg'].value(), 100.)
                controls['enabled'].setChecked(False)
                self.assertEqual(controls['early_gain'].singleStep(), .1)
                w.sam_forearm_twist_strength.setValue(.25)
                self.assertEqual(w.sam_hand_imu_runtime.twist_strength,.25)
                self.assertEqual(w.sam_forearm_twist_strength.singleStep(),.01)
                self.assertEqual(w.sam_forearm_twist_strength.decimals(),2)
                scene = Mock(); x1 = Mock()
                w.scene_robot_dialog = scene; w.x1_preview_dialog = x1
                controls['enabled'].setChecked(True)
                self.assertTrue(w.sam_hand_imu_runtime.upper_share_config.enabled)
                scene.halt.assert_called_once(); x1.stop.assert_called_once()
                controls['reverse_right'].setChecked(True)
                self.assertTrue(w.sam_hand_imu_runtime.upper_share_config.reverse_right)
                with patch.object(QtWidgets.QMessageBox, 'information'):
                    controls['straight_full_deg'].setValue(30.)
                self.assertEqual(controls['straight_full_deg'].value(), 5.)
                w.real_robot_dialog = SimpleNamespace(busy=False, auto_start=SimpleNamespace(phase='countdown'))
                with patch.object(QtWidgets.QMessageBox, 'information'):
                    controls['enabled'].setChecked(False)
                    controls['early_gain'].setValue(.2)
                self.assertTrue(controls['enabled'].isChecked())
                self.assertEqual(controls['early_gain'].value(), .8)
            finally:
                w.real_robot_dialog = None; w.scene_robot_dialog = None; w.x1_preview_dialog = None
                w.close()

    def test_runtime_world_frames_fk_hold_reset_and_logging(self):
        # Reuse the same prepared SAM/IMU fixture as the existing hybrid tests.
        import test_sam_hand_imu
        fixture = test_sam_hand_imu.HybridTests()
        fixture.setUp()
        r = fixture.runtime; e = fixture.e; engine = fixture.engine
        r.capture(); r.set_twist_enabled(True); r.set_twist_strength(1.)
        r.set_twist_response(time_constant=0., max_speed=0.)
        r.set_upper_share(enabled=True, time_constant_s=0., max_speed_deg_s=0.)
        base = e.captured_mono_ns
        for i in range(8):
            e.captured_mono_ns = base+i*50_000_000
            at = e.captured_mono_ns/1e9
            for side in ('left','right'):
                mode = engine.algorithm_modes[side+'_hand']
                engine.received_at[side] = at
                engine.mode_current[side][mode] = Rotation.from_euler('z', 100., degrees=True).as_matrix()
                engine._remember_orientation(side)
            matrices, _ = r.compose(('left','right'), at)
        self.assertTrue(any(abs(d.get('upper_share_deg',0)) > 1 for d in r.twist_diagnostics.values()))
        for side in ('left','right'):
            u, f, h = [PART_BY_KEY[side+'_'+p] for p in ('upper_arm','forearm','hand')]
            for index, original in enumerate(r.visual.matrices):
                np.testing.assert_allclose(matrices[index][:3,3], original[:3,3])
            for parent, child in ((u,f),(f,h)):
                np.testing.assert_allclose(matrices[parent][:3,3]+matrices[parent][:3,:3] @ np.asarray(PARTS[child].offset), matrices[child][:3,3], atol=1e-12)
            np.testing.assert_allclose(matrices[h][:3,:3], engine.current_for(side, engine.algorithm_modes[side+'_hand']), atol=1e-12)
            # X1's pronation target stays independent of display redistribution.
            np.testing.assert_allclose(r.retarget_hand_relative_rotation(side,matrices), r.visual.matrices[f][:3,:3].T@matrices[h][:3,:3],atol=1e-12)
            diag = r.twist_diagnostics[side]
            from optusbproj_ubuntu.forearm_twist import twist_rotation
            expected = twist_rotation(r.visual.matrices[f][:3,:3], PARTS[h].offset, np.deg2rad(diag['angle_deg']))
            np.testing.assert_allclose(matrices[f][:3,:3], expected, atol=1e-12)
        data, _ = r.sample(['left','right'], ['left','right'], now=at)
        self.assertTrue(data['upper_arm_share_config']['enabled'])
        self.assertIn('upper_share_deg',data['forearm_twist']['left'])
        old = {side:s.angle for side,s in r._upper_shares.items()}
        r.visual.error = 'test invalid visual'
        r.compose(('left','right'), at+.01)
        self.assertEqual(old,{side:s.angle for side,s in r._upper_shares.items()})
        r.capture(now=at)
        self.assertEqual(r._upper_shares,{})


if __name__ == '__main__': unittest.main()
