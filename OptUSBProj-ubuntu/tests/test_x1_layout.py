import unittest
from PySide6 import QtWidgets
from optusbproj_ubuntu.pose import PoseEngine
from optusbproj_ubuntu.x1_live_gui import X1PreviewDialog, readiness_text


class X1LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_missing_pose_summary_hides_duplicate_stale_age(self):
        reasons=['left_forearm 尚无中立位；请自然下垂并归零',
                 'left_forearm 尚无当前姿态',
                 'left_forearm 数据不新鲜（1000013818.2 秒）']
        original=list(reasons)
        summary,details=readiness_text(reasons)
        self.assertEqual(summary,'左前臂：无姿态')
        self.assertIn('尚无中立位',details)
        self.assertIn('尚无当前姿态',details)
        self.assertNotIn('1000013818',details)
        self.assertEqual(reasons,original)

    def test_optional_settings_fold_without_changing_readiness(self):
        host=QtWidgets.QMainWindow()
        host.engine=PoseEngine();host.calibration_dialog=None;host.settings_dialog=None
        dialog=X1PreviewDialog(host);dialog.timer.stop()
        try:
            self.assertEqual(dialog.scale_combo.currentData(),'segments')
            before=dialog._preconditions()
            dialog.show()
            self.assertFalse(dialog.start_button.isEnabled())
            for key,(header,body) in dialog.settings_sections.items():
                self.assertEqual(body.isHidden(),key!='main')
                header.setChecked(True)
                for _ in range(10):self.app.processEvents()
                self.assertGreaterEqual(body.height(),body.minimumSizeHint().height())
                header.setChecked(False)
            self.assertEqual(dialog._preconditions(),before)
            self.assertFalse(dialog.start_button.isEnabled())
            self.assertFalse(dialog.manual_arms.isChecked())
            self.assertFalse(dialog.collision_protection.isChecked())
        finally:
            dialog._shutdown();dialog.close();host.close()
