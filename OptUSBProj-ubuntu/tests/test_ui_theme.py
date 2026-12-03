"""Verification tests for Phase 1 global dark studio theme and 3D viewport polish."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

from PySide6 import QtCore, QtGui, QtWidgets

from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.skeleton import PARTS
from optusbproj_ubuntu.studio_viewport import (
    STUDIO_FLOOR_Z,
    STUDIO_PART_COLORS,
    build_floor_grid,
    part_color,
)
from optusbproj_ubuntu.ui_theme import (
    THEME_NAME,
    THEME_PATH,
    apply_studio_theme,
    load_stylesheet,
    set_widget_role,
)


class StudioThemeAndViewportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_qss_loads_and_applies_without_qt_stylesheet_warnings(self):
        self.assertTrue(THEME_PATH.is_file())
        qss = load_stylesheet()
        self.assertIn('QToolButton[role="sectionHeader"]', qss)

        warnings: list[str] = []
        previous = QtCore.qInstallMessageHandler(
            lambda _mode, _ctx, message: warnings.append(message)
        )
        try:
            applied = apply_studio_theme(self.app, force=True)
            self.assertTrue(applied)
            self.assertEqual(self.app.property("studio_theme"), THEME_NAME)
            self.assertFalse(apply_studio_theme(self.app))
            self.assertEqual(self.app.styleSheet(), qss)
            window_bg = self.app.palette().color(QtGui.QPalette.ColorRole.Window)
            self.assertLess(window_bg.lightness(), 64)

            probe = QtWidgets.QPushButton("测试按钮")
            set_widget_role(probe, "primary")
            self.assertEqual(probe.property("role"), "primary")
            probe.ensurePolished()
            self.app.processEvents()
            probe.deleteLater()
        finally:
            QtCore.qInstallMessageHandler(previous)

        qss_warnings = [
            msg for msg in warnings
            if "Could not parse" in msg or "Unknown property" in msg
        ]
        self.assertEqual(qss_warnings, [], f"Unexpected QSS warnings: {qss_warnings}")

    def test_studio_viewport_palette_and_floor_grid(self):
        self.assertEqual(set(STUDIO_PART_COLORS), {part.key for part in PARTS})
        for part in PARTS:
            color = part_color(part)
            self.assertTrue(color.startswith("#") and len(color) == 7, part.key)

        minor_grid, major_cross = build_floor_grid()
        self.assertGreater(minor_grid.n_points, 0)
        self.assertGreater(major_cross.n_points, 0)
        self.assertAlmostEqual(float(minor_grid.points[:, 2].mean()), STUDIO_FLOOR_Z, places=4)

    def test_fusion_window_under_studio_theme_preserves_actors_roles_and_readability(self):
        apply_studio_theme(self.app, force=True)

        class FakeSource:
            def seen_devices(self, max_age=3):
                return {}

            def seen_endpoints(self, max_age=3):
                return {}

            def poll_timed(self):
                return []

            def close(self):
                pass

        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(
                FakeSource(), Path(directory) / "settings.json", {}, {},
                camera_source="orbbec",
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            try:
                self.assertEqual(len(window.actors), len(PARTS))
                self.assertEqual(window.workspace_status.property("role"), "statusSummary")
                self.assertEqual(window.camera_preview.property("role"), "cameraPreview")
                self.assertEqual(window.real_robot_button.property("role"), "warning")
                for header, _body in window.motion_sections.values():
                    self.assertEqual(header.property("role"), "sectionHeader")

                # Floor actors must not expand camera reset bounds beyond the avatar.
                floor_actors = [
                    actor for actor in window.plotter.actors.values()
                    if hasattr(actor, "GetUseBounds") and not actor.GetUseBounds()
                ]
                self.assertGreaterEqual(len(floor_actors), 2)

                # Verify clean layout at 1280x720 without compressing editors.
                window.resize(1280, 720)
                window.show()
                for index in range(window.workspace_tabs.count()):
                    window.workspace_tabs.setCurrentIndex(index)
                    for _ in range(4):
                        self.app.processEvents()
                for spin in window.findChildren(QtWidgets.QAbstractSpinBox):
                    if spin.isVisible():
                        self.assertGreaterEqual(spin.height(), spin.sizeHint().height())
            finally:
                window.close()


if __name__ == "__main__":
    unittest.main()
