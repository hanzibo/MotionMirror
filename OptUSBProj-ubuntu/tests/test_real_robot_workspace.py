"""Nested disclosure geometry; no serial connection or robot output."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from unittest.mock import patch
from PySide6 import QtWidgets
from optusbproj_ubuntu.real_robot_arm_gui import RealRobotModesDialog

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class WorkspaceLayoutTests(unittest.TestCase):
    def test_repeated_expansion_keeps_panels_and_rows_separate(self):
        viewer = QtWidgets.QWidget()
        viewer.engine = None
        viewer.replay_mode = False
        with patch.object(RealRobotModesDialog, '_refresh_ports'):
            dialog = RealRobotModesDialog(viewer)
        dialog.timer.stop()
        try:
            dialog.mode_select.setCurrentIndex(3)
            dialog.show()
            headers = [h for h in dialog.findChildren(QtWidgets.QToolButton)
                       if h.isCheckable()]
            for size in (18, 22):
                dialog.setStyleSheet(f'QWidget {{font-size:{size}px;}}')
                dialog.resize(1000, 700)
                for expanded in (True, False, True):
                    for header in headers:
                        header.setChecked(expanded)
                    for _ in range(5):
                        APP.processEvents()
                    # Validate allocated sibling positions, not just widget
                    # minimum heights: Qt can enforce a minimum while keeping
                    # the following item at its old, overlapping position.
                    for box in dialog.findChildren(QtWidgets.QBoxLayout):
                        children = [box.itemAt(i).widget() for i in range(box.count())]
                        visible = [w for w in children if w is not None and w.isVisible()]
                        for i, first in enumerate(visible):
                            for second in visible[i+1:]:
                                self.assertFalse(first.geometry().intersects(second.geometry()),
                                                 f'{size}px: {first} overlaps {second}')
                    for panel in (dialog.auto_start.panel, dialog.end_session.panel):
                        self.assertGreaterEqual(panel.height(), panel.minimumSizeHint().height())
        finally:
            dialog.close()
            viewer.close()
