"""Optional scene settings fold without changing control state or defaults."""
import unittest
from PySide6 import QtWidgets
from optusbproj_ubuntu.scene_robot_gui import SceneRobotDialog


class SceneLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_optional_sections_preserve_defaults_and_expand(self):
        host=QtWidgets.QWidget()
        dialog=SceneRobotDialog(host)
        try:
            dialog.show()
            controls={'environment':dialog.port,'mapping':dialog.speed,
                      'palms':dialog.palm_offset_controls['left'][2],
                      'hands':dialog.hand_config_button,'diagnostics':dialog.logging}
            for key,control in controls.items():
                header,body=dialog.settings_sections[key]
                self.assertTrue(body.isHidden())
                self.assertTrue(body.isAncestorOf(control))
                enabled=control.isEnabled()
                for _ in range(2):
                    header.setChecked(True)
                    for _ in range(10):self.app.processEvents()
                    self.assertFalse(body.isHidden())
                    self.assertGreaterEqual(body.height(),body.minimumSizeHint().height())
                    header.setChecked(False)
                    for _ in range(10):self.app.processEvents()
                self.assertEqual(control.isEnabled(),enabled)
            self.assertEqual(dialog.port.value(),23000)
            self.assertFalse(dialog.environment_gpu.isChecked())
            self.assertEqual(dialog.scale.currentData(),'segments')
            self.assertTrue(all(w.isChecked() for w in (dialog.left,dialog.right,dialog.lhand,dialog.rhand)))
            for enabled,axis,angle,*_ in dialog.palm_offset_controls.values():
                self.assertTrue(enabled.isChecked())
                self.assertEqual((axis.currentText(),angle.value()),('z',90))
            for button in (dialog.open_environment_button,dialog.connect_button,dialog.start,dialog.stop):
                self.assertTrue(button.isVisible())
        finally:
            dialog.close();host.close()
