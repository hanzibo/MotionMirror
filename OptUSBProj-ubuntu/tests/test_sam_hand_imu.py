"""Geometric and freshness contracts for the mixed simulation source."""
import time
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from test_sam_pose_runtime import prepared
from optusbproj_ubuntu.sam_hand_imu import SamHandImuRuntime
from optusbproj_ubuntu.sam_pose_runtime import selected_sample
from optusbproj_ubuntu.pose import PoseEngine
from optusbproj_ubuntu.scene_robot_state import StaleImuInput
from optusbproj_ubuntu.skeleton import PART_BY_KEY, PARTS
from optusbproj_ubuntu.forearm_twist import ForearmTwist, twist_rotation


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.visual, self.e = prepared()
        self.engine = PoseEngine()
        for side in ('left', 'right'):
            key = side+'_hand'; device = side
            self.engine.assignments[key] = device
            self.engine.epochs[device] = 'epoch'
            mode = self.engine.algorithm_modes[key]
            self.engine.mode_current[device] = {mode: np.eye(3)}
            self.engine.received_at[device] = time.monotonic()
        self.runtime = SamHandImuRuntime(self.visual, self.engine)
        # Isolate the original palm-only contracts from the application defaults.
        self.runtime.twist_enabled = False
        self.runtime.twist_strength = .5
        from dataclasses import replace
        self.runtime.upper_share_config = replace(self.runtime.upper_share_config, enabled=False)

    def test_only_global_palm_changes_and_source_dispatch(self):
        r = self.runtime; r.capture()
        for side in ('left', 'right'):
            mode = self.engine.algorithm_modes[side+'_hand']
            self.engine.mode_current[side][mode] = Rotation.from_euler('xyz', [25,30,40], degrees=True).as_matrix()
        matrices = r.matrices
        for index, original in enumerate(self.visual.matrices):
            np.testing.assert_allclose(matrices[index][:3,3], original[:3,3])
            if index not in (PART_BY_KEY['left_hand'], PART_BY_KEY['right_hand']):
                np.testing.assert_allclose(matrices[index], original)
        viewer = SimpleNamespace(motion_source='sam_hand_imu', replay_mode=False, sam_hand_imu_runtime=r)
        data, _ = selected_sample(viewer, ['left','right'], ['left','right'])
        self.assertEqual(data['source_kind'], 'sam_hand_imu')
        self.assertEqual(data['at'], self.e.captured_mono_ns/1e9)
        self.assertEqual(set(data['device_ages_ms']), {'left_hand','right_hand'})

    def test_missing_reference_changed_mapping_and_atomic_capture(self):
        with self.assertRaisesRegex(ValueError, '参考'): self.runtime.sample(['left'], ['left'])
        self.runtime.capture(); generation = self.runtime.generation
        self.engine.received_at['right'] -= 1
        with self.assertRaises(StaleImuInput): self.runtime.capture()
        self.assertEqual(generation, self.runtime.generation)
        self.engine.epochs['left'] = 'new'
        with self.assertRaisesRegex(ValueError, '变化'): self.runtime.sample(['left'], ['left'])

    def test_right_only_preview_and_sample_with_left_offline(self):
        now = self.e.captured_mono_ns / 1e9
        self.engine.received_at.pop('left')
        self.engine.received_at['right'] = now
        runtime = self.runtime
        runtime.capture(('right',), now)
        mode = self.engine.algorithm_modes['right_hand']
        self.engine.mode_current['right'][mode] = Rotation.from_euler('z', 25, degrees=True).as_matrix()

        matrices, ages = runtime.preview_pose()
        left = PART_BY_KEY['left_hand']
        right = PART_BY_KEY['right_hand']
        np.testing.assert_allclose(matrices[left], self.visual.matrices[left])
        self.assertFalse(np.allclose(matrices[right], self.visual.matrices[right]))
        self.assertEqual(set(ages), {'right_hand'})
        sample, _ = runtime.sample(('right',), ('right',), now=now)
        self.assertEqual(set(sample['device_ages_ms']), {'right_hand'})
        with self.assertRaisesRegex(ValueError, 'left.*参考'):
            runtime.sample(('left', 'right'), ('left', 'right'), now=now)

        self.engine.received_at['right'] = now - .3
        with self.assertRaises(StaleImuInput):
            runtime.sample(('right',), ('right',), now=now)

    def test_independent_input_expiry_no_camera_timestamp_renewal(self):
        self.runtime.capture()
        now = self.e.captured_mono_ns/1e9
        self.engine.received_at['left'] = now-.3
        with self.assertRaises(StaleImuInput): self.runtime.sample(['left'], ['left'], now=now)
        self.engine.received_at['left'] = now+.3
        with self.assertRaises(StaleImuInput): self.runtime.sample(['left'], ['left'], now=now+.3)
        self.runtime.sample(['left'], [], now=now)

    def test_x1_consumes_hybrid_runtime(self):
        from test_sam_pose_runtime import URDF
        from optusbproj_ubuntu.x1_live import LiveRetargeter
        self.runtime.capture()
        worker = LiveRetargeter(self.engine, URDF, pose_runtime=self.runtime,
                               backend='jacobian', follow_left_hand=True, follow_right_hand=True)
        angles, _ = worker.step()
        self.assertTrue(np.isfinite(angles).all())
        import tempfile
        import json
        import csv
        from pathlib import Path
        from optusbproj_ubuntu.x1_live_recording import X1DiagnosticRecorder
        with tempfile.TemporaryDirectory() as folder:
            recorder = X1DiagnosticRecorder(Path(folder), worker, URDF)
            angles, status = worker.step()
            recorder.write_frame(worker, angles, status, tick_mono_ns=time.monotonic_ns(),
                                 send_seq=1, ack_seq=None, ack_recv_mono_ns=None, ros_subscribers=0)
            recorder.close()
            manifest = json.loads((recorder.path/'manifest.json').read_text())
            self.assertEqual(manifest['source_kind'], 'sam_hand_imu')
            self.assertEqual(manifest['left_hand']['source_kind'], 'imu')
            self.assertIn('left', manifest['hand_imu_reference'])
            self.assertEqual(manifest['forearm_twist_enabled'], self.runtime.twist_enabled)
            with (recorder.path/'frames.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertIn('left_hand', json.loads(row['hand_imu_ages_json']))
            if self.runtime.twist_enabled:
                self.assertIn('left', json.loads(row['forearm_twist_json']))


class TwistTests(unittest.TestCase):
    setUp = HybridTests.setUp
    def test_decomposition_preserves_flexion_and_deviation(self):
        offset = PARTS[PART_BY_KEY['left_hand']].offset
        for twist, flex, deviation in ((65, 0, 0), (0, 35, 0), (0, 0, 25), (60, 30, 20), (-80, -30, -20)):
            axis = np.asarray(offset)/np.linalg.norm(offset)
            palm = (Rotation.from_rotvec(axis*np.deg2rad(twist)).as_matrix() @
                    Rotation.from_euler('x', flex, degrees=True).as_matrix() @
                    Rotation.from_euler('y', -deviation, degrees=True).as_matrix())
            solver = ForearmTwist()
            for i in range(40): angle, diag = solver.solve(np.eye(3), palm, offset, i*.05)
            self.assertAlmostEqual(np.rad2deg(angle), twist, delta=1.)
            self.assertLess(diag['residual_deg'], 1.)

    def test_right_offset_and_arbitrary_forearm_rotation(self):
        for side in ('left', 'right'):
            offset = np.array(PARTS[PART_BY_KEY[side+'_hand']].offset)
            forearm = Rotation.from_euler('xyz', [15, -70, 130], degrees=True).as_matrix()
            for angle in np.deg2rad([-150, -80, 0, 80, 150]):
                result = twist_rotation(forearm, offset, angle)
                np.testing.assert_allclose(result@offset, forearm@offset, atol=1e-14)
                np.testing.assert_allclose(result.T@result, np.eye(3), atol=1e-14)

    def test_history_interpolation_mode_gaps_epoch_and_bounds(self):
        engine = self.engine
        mode = engine.algorithm_modes['left_hand']
        for stamp, degrees in ((10., 170), (10.04, -170)):
            engine.received_at['left'] = stamp
            engine.mode_current['left'][mode] = Rotation.from_euler('z', degrees, degrees=True).as_matrix()
            engine._remember_orientation('left')
        middle = engine.orientation_at('left', mode, 10.02)
        self.assertAlmostEqual(Rotation.from_matrix(middle).magnitude(), np.pi)
        self.assertIsNone(engine.orientation_at('left', mode, 9.99))
        self.assertIsNone(engine.orientation_at('left', mode, 10.05))
        self.assertIsNone(engine.orientation_at('left', 'missing', 10.02))
        engine.received_at['left'] = 10.2; engine._remember_orientation('left')
        self.assertIsNone(engine.orientation_at('left', mode, 10.1))
        engine.invalidate_neutral('left')
        self.assertNotIn('left', engine.orientation_history)

    def test_feed_history_is_bounded_and_independent_for_each_algorithm(self):
        from test_pose import imu_packet
        from optusbproj_ubuntu.pose import VENDOR_RPY, GYRO_TILT
        engine = PoseEngine()
        for i in range(601):
            engine.feed(imu_packet('A', i*10, yaw=60), received_at=10.+i*.01)
        self.assertLessEqual(len(engine.orientation_history['A']), 302)
        vendor = engine.orientation_at('A', VENDOR_RPY, 15.995)
        tilt = engine.orientation_at('A', GYRO_TILT, 15.995)
        self.assertGreater(Rotation.from_matrix(vendor.T@tilt).magnitude(), .5)
        engine.feed(imu_packet('A', 6020), received_at=9.)
        self.assertEqual(len(engine.orientation_history['A']), 1)

    def test_aligned_history_not_latest_and_frame_cache(self):
        r = self.runtime; r.capture(); r.set_twist_enabled(True)
        r.set_twist_response(fast=False, time_constant=.08, max_speed=180.)
        base = self.e.captured_mono_ns
        for i in range(25):
            self.e.captured_mono_ns = base+i*50_000_000
            at = self.e.captured_mono_ns/1e9
            for side in ('left', 'right'):
                mode = self.engine.algorithm_modes[side+'_hand']
                # Historical palms spin 60 degrees, latest are 10: inference must use history.
                for t in (at-.01, at+.01):
                    self.engine.received_at[side] = t
                    self.engine.mode_current[side][mode] = Rotation.from_euler('z', -60, degrees=True).as_matrix()
                    self.engine._remember_orientation(side)
                self.engine.received_at[side] = at+.1
                self.engine.mode_current[side][mode] = Rotation.from_euler('z', -10, degrees=True).as_matrix()
            matrices, _ = r.compose(('left','right'), at+.1)
            old = {s: r._twist_solvers[s].angle for s in ('left','right')}
            repeat, _ = r.compose(('left','right'), at+.1)
            for a,b in zip(matrices,repeat): np.testing.assert_allclose(a,b)
            self.assertEqual(old, {s:r._twist_solvers[s].angle for s in old})
        for side in ('left','right'):
            self.assertGreater(r.twist_diagnostics[side]['estimated_deg'], 55)
            self.assertGreater(r.twist_diagnostics[side]['angle_deg'], 27)
            self.assertLess(r.twist_diagnostics[side]['angle_deg'], 31)
            hand = PART_BY_KEY[side+'_hand']
            forearm = PART_BY_KEY[side+'_forearm']
            np.testing.assert_allclose(matrices[forearm][:3,3] +
                matrices[forearm][:3,:3] @ np.asarray(PARTS[hand].offset),
                matrices[hand][:3,3], atol=1e-12)
            np.testing.assert_allclose(matrices[hand][:3,:3], Rotation.from_euler('z',-10,degrees=True).as_matrix(),atol=1e-12)
            for index, original in enumerate(self.visual.matrices):
                np.testing.assert_allclose(matrices[index][:3,3], original[:3,3])
                if index not in [PART_BY_KEY[s+'_'+part] for s in ('left','right') for part in ('forearm','hand')]:
                    np.testing.assert_allclose(matrices[index],original)
        self.e.captured_mono_ns += 50_000_000
        missing, _ = r.compose(('left','right'), at+.1)
        for side in ('left','right'):
            self.assertIn('无同步',r.twist_diagnostics[side]['status'])
            self.assertEqual(r._twist_solvers[side].angle,old[side])
        r.set_twist_enabled(False)
        off, _ = r.compose(('left','right'),at+.1)
        for side in ('left','right'):
            f = PART_BY_KEY[side+'_forearm']
            np.testing.assert_allclose(off[f],self.visual.matrices[f])

    def test_enabled_x1_and_coppelia_samples_and_recording(self):
        self.runtime.capture(); self.runtime.set_twist_enabled(True)
        now = self.e.captured_mono_ns/1e9
        for side in ('left','right'):
            self.engine.received_at[side] = now
            self.engine._remember_orientation(side)
        HybridTests.test_x1_consumes_hybrid_runtime(self)
        data, _ = self.runtime.sample(['left'], [], now=now)
        self.assertTrue(data['forearm_twist_enabled'])
        self.assertIn('left',data['forearm_twist'])
        # Even without a robot palm task, twist requires a fresh hand IMU.
        self.engine.received_at['left'] = now-.3
        with self.assertRaises(StaleImuInput): self.runtime.sample(['left'],[],now=now)

    def test_twist_ui_defaults_and_switch_stop_existing_simulations(self):
        from PySide6 import QtWidgets
        from unittest.mock import Mock, patch
        from optusbproj_ubuntu.fusion_gui import FusionWindow
        import tempfile
        from pathlib import Path
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        class Source:
            def seen_devices(self, max_age=3): return {}
            def close(self): pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            w = FusionWindow(Source(), Path(folder)/'settings.json', {}, {}, camera_source='orbbec')
            w.poll_timer.stop(); w.stats_timer.stop()
            try:
                self.assertTrue(w.sam_forearm_twist_checkbox.isChecked())
                self.assertEqual(w.sam_forearm_twist_strength.value(), .2)
                w.sam_forearm_twist_checkbox.setChecked(False)
                self.assertEqual(w.sam_forearm_twist_strength.singleStep(), .01)
                self.assertTrue(w.sam_twist_fast_checkbox.isChecked())
                self.assertEqual(w.sam_twist_time_constant.value(), .02)
                self.assertEqual(w.sam_twist_max_speed.value(), 720.)
                scene = Mock(); x1 = Mock()
                w.scene_robot_dialog = scene; w.x1_preview_dialog = x1
                w.motion_source_combo.setCurrentIndex(2)
                scene.reset_mock(); x1.reset_mock()
                w.sam_forearm_twist_checkbox.setChecked(True)
                self.assertTrue(w.sam_hand_imu_runtime.twist_enabled)
                scene.halt.assert_called_once(); x1.stop.assert_called_once()
                w.sam_twist_time_constant.setValue(0.)
                self.assertEqual(w.sam_hand_imu_runtime.twist_time_constant, 0.)
                w.sam_twist_max_speed.setValue(0.)
                self.assertEqual(w.sam_hand_imu_runtime.twist_max_speed, 0.)
                w.sam_twist_fast_checkbox.setChecked(False)
                self.assertFalse(w.sam_hand_imu_runtime.twist_fast)
                scene.reset_mock(); x1.reset_mock()
                w.sam_forearm_twist_strength.setValue(.3)
                self.assertEqual(w.sam_hand_imu_runtime.twist_strength, .3)
                scene.halt.assert_called_once(); x1.stop.assert_called_once()
                w.real_robot_dialog = SimpleNamespace(busy=True)
                with patch.object(QtWidgets.QMessageBox, 'information'):
                    w.sam_forearm_twist_checkbox.setChecked(False)
                self.assertTrue(w.sam_forearm_twist_checkbox.isChecked())
                self.assertTrue(w.sam_hand_imu_runtime.twist_enabled)
                with patch.object(QtWidgets.QMessageBox, 'information'):
                    w.sam_forearm_twist_strength.setValue(.8)
                self.assertEqual(w.sam_forearm_twist_strength.value(), .3)
                with patch.object(QtWidgets.QMessageBox, 'information'):
                    w.sam_twist_fast_checkbox.setChecked(True)
                    w.sam_twist_time_constant.setValue(.2)
                    w.sam_twist_max_speed.setValue(180.)
                self.assertFalse(w.sam_twist_fast_checkbox.isChecked())
                self.assertEqual(w.sam_twist_time_constant.value(), 0.)
                self.assertEqual(w.sam_twist_max_speed.value(), 0.)
            finally:
                w.real_robot_dialog = None; w.scene_robot_dialog = None; w.x1_preview_dialog = None
                w.close()

    def test_x1_keeps_pronation_when_forearm_correction_catches_up(self):
        from unittest.mock import patch
        from test_sam_pose_runtime import URDF
        from optusbproj_ubuntu.x1_live import LiveRetargeter
        r = self.runtime; r.capture(); r.set_twist_enabled(True); r.set_twist_strength(1.)
        worker = LiveRetargeter(self.engine, URDF, pose_runtime=r, backend='jacobian',
                               follow_left_hand=True, follow_right_hand=True)
        base = self.e.captured_mono_ns
        targets = {s: [] for s in ('left','right')}
        angles = []
        for i in range(35):
            self.e.captured_mono_ns = base+i*50_000_000
            at = self.e.captured_mono_ns/1e9
            for side in targets:
                mode = self.engine.algorithm_modes[side+'_hand']
                self.engine.mode_current[side][mode] = Rotation.from_euler('z', -60, degrees=True).as_matrix()
                self.engine.received_at[side] = at
                self.engine._remember_orientation(side)
            with patch('optusbproj_ubuntu.sam_hand_imu.time.monotonic', return_value=at):
                values, status = worker.step(now=at)
                angles.append(values)
                for side in targets:
                    targets[side].append(worker.hand_relative_rotation(side))
                    # Compose the allocation back through SO(3) and compare.
                    mats = r.matrices
                    f = PART_BY_KEY[side+'_forearm']; h = PART_BY_KEY[side+'_hand']
                    restored = (self.visual.matrices[f][:3,:3].T @ mats[f][:3,:3] @
                                mats[f][:3,:3].T @ mats[h][:3,:3])
                    np.testing.assert_allclose(targets[side][-1], restored, atol=1e-12)
        for side in targets:
            for target in targets[side][1:]:
                np.testing.assert_allclose(target, targets[side][0], atol=1e-12)
            self.assertGreater(r.twist_diagnostics[side]['angle_deg'], 55.)
        angles = np.rad2deg(np.asarray(angles))
        for joint in (4, 10):  # L5 / R55, zero-based in the published two-arm vector.
            self.assertGreater(abs(angles[-1,joint]), 25.)
            self.assertLess(np.ptp(angles[-8:,joint]), 1.)
            self.assertGreaterEqual(abs(angles[-1,joint]), np.max(np.abs(angles[:,joint]))-1.)

    def test_strength_changes_stl_only_not_robot_relative_target(self):
        r = self.runtime; r.capture()
        H = Rotation.from_euler('xyz',[20, -10, 60], degrees=True).as_matrix()
        F = Rotation.from_euler('xyz',[-25, 40, 15], degrees=True).as_matrix()
        for side in ('left','right'):
            h = PART_BY_KEY[side+'_hand']; f = PART_BY_KEY[side+'_forearm']
            self.visual.matrices[f][:3,:3] = F
            for strength in (0., .3, .5, 1.):
                r.set_twist_strength(strength)
                matrices = [m.copy() for m in self.visual.matrices]
                matrices[f][:3,:3] = twist_rotation(F, PARTS[h].offset, strength*.8)
                matrices[h][:3,:3] = H
                np.testing.assert_allclose(r.retarget_hand_relative_rotation(side, matrices), F.T@H, atol=1e-12)
        for bad in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError): r.set_twist_strength(bad)


if __name__ == '__main__': unittest.main()
