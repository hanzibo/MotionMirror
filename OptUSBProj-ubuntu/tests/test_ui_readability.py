import unittest
from PySide6 import QtWidgets, QtGui
from optusbproj_ubuntu.ui_readability import scrollable_layout, make_readable


class ReadabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def settle(self):
        for _ in range(12): self.app.processEvents()

    def test_large_font_short_dialog_scrolls_without_compressing_editors(self):
        dialog = QtWidgets.QDialog()
        dialog.setFont(QtGui.QFont('sans', 18))
        layout = scrollable_layout(dialog)
        edits = []
        for _ in range(12):
            edit = QtWidgets.QSpinBox(); layout.addWidget(edit); edits.append(edit)
        make_readable(dialog, scroll_dialog=True)
        dialog.resize(420, 300); dialog.show()
        try:
            self.settle()
            self.assertGreater(dialog.readability_scroll.verticalScrollBar().maximum(), 0)
            for edit in edits: self.assertGreaterEqual(edit.height(), edit.sizeHint().height())
        finally: dialog.close(); dialog.deleteLater(); self.settle()

    def test_dynamic_wrapped_status_has_full_text_height(self):
        root = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(root)
        label = QtWidgets.QLabel('状态'); label.setWordWrap(True); layout.addWidget(label)
        make_readable(root); root.resize(320, 100); root.show()
        try:
            self.settle()
            label.setText('相机运行，深度有效，视觉观测等待下一帧。' * 20)
            self.settle()
            self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
        finally: root.close(); root.deleteLater(); self.settle()
