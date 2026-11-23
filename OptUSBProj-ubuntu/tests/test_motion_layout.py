from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from PySide6 import QtWidgets

from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.sam_visual_preview import Preview
from optusbproj_ubuntu.rotation_one_euro import RotationOneEuro, DEFAULT_ROTATION_FILTER


class MotionLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_folding_preserves_controls_and_runtime_settings(self):
        class Source:
            def seen_devices(self, max_age=3):return {}
            def poll_timed(self):return []
            def close(self):pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(Source(), Path(folder)/'settings.json', {}, {}, camera_source='orbbec')
            try:
                self.assertEqual(len(window.motion_sections), 7)
                self.assertTrue(window.motion_sections['reference'][0].isChecked())
                expected = {
                    'source':window.motion_source_combo,
                    'preview':window.sam_preview_button,
                    'reference':window.zero_delay,
                    'forearm':window.sam_forearm_twist_strength,
                    'upper_arm':window.sam_upper_share_controls['enabled'],
                    'heading':window.heading_limit,
                    'algorithms':next(iter(window.algorithm_combos.values())),
                }
                runtime = window.sam_hand_imu_runtime
                before = (runtime.generation, runtime.twist_enabled, runtime.twist_strength, runtime.upper_share_config)
                for key, control in expected.items():
                    header, content = window.motion_sections[key]
                    was_enabled = control.isEnabled()
                    self.assertTrue(content.isAncestorOf(control), key)
                    header.setChecked(True)
                    self.assertFalse(content.isHidden())
                    header.setChecked(False)
                    self.assertTrue(content.isHidden())
                    self.assertEqual(control.isEnabled(), was_enabled)
                self.assertEqual(before, (runtime.generation, runtime.twist_enabled, runtime.twist_strength, runtime.upper_share_config))
            finally:window.close()

    def test_vision_groups_and_detached_preview_return(self):
        class Source:
            def seen_devices(self, max_age=3):return {}
            def poll_timed(self):return []
            def close(self):pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            window=FusionWindow(Source(),Path(folder)/'settings.json',{},{},camera_source='orbbec')
            try:
                expected = {
                    'camera': [window.camera_preview, window.sam_config_button, window.sam_release_button],
                    'person': [window.person_restore],
                    'mesh': [window.sam_mesh_fps],
                    'model': [window.sam_legacy_button],
                    'details': [window.depth_preview],
                }
                for key, controls in expected.items():
                    header, body = window.vision_sections[key]
                    for control in controls:
                        self.assertTrue(body.isAncestorOf(control), key)
                    self.assertEqual(header.isChecked(), key == 'camera')
                layout=window._camera_preview_layout
                self.assertGreaterEqual(layout.indexOf(window.camera_preview_placeholder),0)
                window._toggle_camera_preview_window()
                window._return_camera_preview()
                self.assertGreaterEqual(layout.indexOf(window.camera_preview),0)
                self.assertTrue(window.camera_preview_placeholder.isHidden())
            finally:
                if window.camera_preview_window is not None:window.camera_preview_window.close()
                window.close()

    def test_one_euro_default_and_restore_agree(self):
        controls = [QtWidgets.QDoubleSpinBox() for _ in range(3)]
        for control in controls:control.setValue(2.)
        enabled = QtWidgets.QCheckBox()
        owner = SimpleNamespace(filter_controls=controls, filter_enabled=enabled, reset_filter=Mock())
        Preview.filter_defaults(owner)
        self.assertEqual(tuple(c.value() for c in controls), DEFAULT_ROTATION_FILTER)
        self.assertTrue(enabled.isChecked())
        filtering = RotationOneEuro()
        self.assertEqual((filtering.min_cutoff, filtering.beta, filtering.d_cutoff), DEFAULT_ROTATION_FILTER)
        owner.reset_filter.assert_called_once()

    def test_nested_upper_arm_transition_expands_without_compression(self):
        class Source:
            def seen_devices(self, max_age=3):return {}
            def poll_timed(self):return []
            def close(self):pass
        with tempfile.TemporaryDirectory() as folder, patch.object(FusionWindow, 'start_camera'):
            window = FusionWindow(Source(), Path(folder)/'settings.json', {}, {}, camera_source='orbbec')
            try:
                window.resize(1600, 900)
                window.workspace_tabs.setCurrentIndex(2)
                window.show()
                header, content = window.motion_sections['upper_arm']
                header.setChecked(True)
                toggle = next(b for b in content.findChildren(QtWidgets.QPushButton)
                              if b.text() == '展开上臂分担过渡参数')
                for _ in range(10):self.app.processEvents()
                for _ in range(2):
                    toggle.setChecked(True)
                    for _ in range(10):self.app.processEvents()
                    controls = [window.sam_upper_share_controls[key] for key in
                                ('straight_full_deg', 'straight_off_deg', 'transition_deg',
                                 'time_constant_s', 'max_speed_deg_s')]
                    for previous, control in zip(controls, controls[1:]):
                        self.assertGreaterEqual(control.y(), previous.y()+previous.height())
                    self.assertTrue(all(c.height() >= c.minimumHeight() for c in controls))
                    group = controls[0].parentWidget()
                    self.assertGreaterEqual(group.height(), controls[-1].y()+controls[-1].height())
                    self.assertEqual(toggle.text(), '收起上臂分担过渡参数')
                    toggle.setChecked(False)
                    for _ in range(10):self.app.processEvents()
                    self.assertTrue(group.isHidden())
            finally:window.close()
