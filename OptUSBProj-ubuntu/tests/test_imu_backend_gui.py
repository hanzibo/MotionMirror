"""No-camera GUI selection and persistent configuration smoke check."""
import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from PySide6 import QtWidgets
from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.pose import MAHONY, VQF, MADGWICK
from optusbproj_ubuntu.settings import load_algorithm_modes
from wt901_viz.imu_backends import vqf_available


class Source:
    def seen_devices(self, max_age=3):return {}
    def close(self):pass


class ImuBackendGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_select_backend_persists_and_keeps_other_parts_unchanged(self):
        with TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            path = Path(folder)/'settings.json'
            w = FusionWindow(Source(), path, {'left_hand': 'A'}, {}, camera_source='orbbec')
            w.poll_timer.stop()
            try:
                for i in range(60):
                    w.engine.feed(SimpleNamespace(device_id='A', roll=0., pitch=0., yaw=0.,
                        hour=0, minute=0, second=0, millisecond=i*10,
                        gyro_x=0., gyro_y=0., gyro_z=0., acc_x=0., acc_y=0., acc_z=1.))
                combo = w.algorithm_combos['left_hand']
                previous = w.engine.algorithm_modes['right_hand']
                for mode in [MAHONY, MADGWICK] + ([VQF] if vqf_available() else []):
                    self.assertGreaterEqual(combo.findData(mode), 0)
                    combo.setCurrentIndex(combo.findData(mode))
                    self.assertEqual(w.engine.algorithm_modes['left_hand'], mode)
                    self.assertEqual(load_algorithm_modes(path)['left_hand'], mode)
                    self.assertEqual(w.engine.algorithm_modes['right_hand'], previous)
                    self.assertIsNotNone(w.engine.rotation_for('left_hand'))
            finally:
                w.close()

    def test_rate_change_clears_references_and_rebuilds_only_target_device(self):
        with TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            w = FusionWindow(Source(), Path(folder)/'settings.json',
                             {'left_hand':'A','right_hand':'B'}, {}, camera_source='orbbec')
            w.poll_timer.stop()
            def feed(device, ms):
                w.engine.feed(SimpleNamespace(device_id=device, roll=0.,pitch=0.,yaw=0.,
                    hour=0,minute=0,second=ms//1000,millisecond=ms%1000,
                    gyro_x=0.,gyro_y=0.,gyro_z=0.,acc_x=0.,acc_y=0.,acc_z=1.))
            try:
                for i in range(60):
                    feed('A',i*10);feed('B',i*10)
                other = w.engine._alternative_filters['B']
                epoch = w.engine.epochs['A']
                w.engine.continuous_basis['left_hand'] = np.eye(3)
                w._sampling_changed('A', 20)
                self.assertNotEqual(epoch,w.engine.epochs['A'])
                self.assertNotIn('A',w.engine.mode_neutral)
                self.assertNotIn('left_hand',w.engine.continuous_basis)
                self.assertIs(w.engine._alternative_filters['B'],other)
                for i in range(16):feed('A',1000+i*20)
                if vqf_available():
                    self.assertEqual(w.engine._alternative_filters['A'][VQF].sample_period_s,.02)
                w._sampling_changed('A',0)
                self.assertNotIn('A',w.engine._sampling_periods)
                for i in range(16):feed('A',2000+i*10)
                if vqf_available():
                    self.assertEqual(w.engine._alternative_filters['A'][VQF].sample_period_s,.01)
            finally:w.close()


if __name__ == '__main__':unittest.main()
