from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from PySide6 import QtWidgets

from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.fusion_workspace import visual_filter_controls
from optusbproj_ubuntu.visual_pose_filter import DEFAULTS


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
                self.assertEqual(len(window.motion_sections), 8)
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
        with tempfile.TemporaryDirectory() as folder:
            owner = SimpleNamespace(settings_path=Path(folder)/'settings.json', replay_mode=False,
                                    sam_pose_runtime=Mock(), statusBar=Mock())
            body = visual_filter_controls(owner)
            rotation, translation = body.findChildren(QtWidgets.QGroupBox)
            self.assertEqual(owner.visual_pose_filter.settings, DEFAULTS)
            self.assertTrue(rotation.isChecked())
            self.assertFalse(translation.isChecked())
            rotation.findChild(QtWidgets.QDoubleSpinBox).setValue(2.)
            buttons = body.findChild(QtWidgets.QDialogButtonBox)
            for label in ('应用滤波配置', '恢复默认'):
                next(button for button in buttons.buttons() if button.text() == label).click()
                expected = 2. if label == '应用滤波配置' else DEFAULTS['rotation'][1]
                self.assertEqual(owner.visual_pose_filter.settings['rotation'][1], expected)
            self.assertEqual(owner.visual_pose_filter.settings, DEFAULTS)
            mode = body.findChild(QtWidgets.QComboBox)
            mode.setCurrentIndex(mode.findData('visual_gate'))
            next(button for button in buttons.buttons() if button.text() == '应用滤波配置').click()
            self.assertEqual(owner.visual_pose_filter.selection[0], 'visual_gate')
            owner.sam_pose_runtime.invalidate.assert_called_once()
            saved_owner = SimpleNamespace(settings_path=owner.settings_path, replay_mode=False)
            saved_controls = visual_filter_controls(saved_owner)
            self.assertEqual(saved_controls.findChild(QtWidgets.QComboBox).currentData(), 'visual_gate')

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
