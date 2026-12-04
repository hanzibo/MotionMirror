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
    STUDIO_MESH_KWARGS,
    STUDIO_PART_COLORS,
    build_floor_grid,
    part_color,
)
from optusbproj_ubuntu.ui_theme import (
    LIGHT_THEME_PATH,
    THEME_DARK_NAME,
    THEME_LIGHT_NAME,
    THEME_NAME,
    THEME_PATH,
    apply_studio_theme,
    current_theme_scheme,
    load_stylesheet,
    set_widget_role,
)


class StudioThemeAndViewportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_qss_loads_and_applies_without_qt_stylesheet_warnings(self):
        self.assertTrue(THEME_PATH.is_file())
        self.assertTrue(LIGHT_THEME_PATH.is_file())
        dark_qss = load_stylesheet(scheme="dark")
        light_qss = load_stylesheet(scheme="light")
        self.assertIn('QToolButton[role="sectionHeader"]', dark_qss)
        self.assertIn('QToolButton[role="sectionHeader"]', light_qss)

        warnings: list[str] = []
        previous = QtCore.qInstallMessageHandler(
            lambda _mode, _ctx, message: warnings.append(message)
        )
        try:
            applied = apply_studio_theme(self.app, scheme="dark", force=True)
            self.assertTrue(applied)
            self.assertEqual(self.app.property("studio_theme"), THEME_DARK_NAME)
            self.assertEqual(current_theme_scheme(self.app), "dark")
            self.assertFalse(apply_studio_theme(self.app, scheme="dark"))
            self.assertEqual(self.app.styleSheet(), dark_qss)
            dark_bg = self.app.palette().color(QtGui.QPalette.ColorRole.Window)
            self.assertLess(dark_bg.lightness(), 64)

            applied_light = apply_studio_theme(self.app, scheme="light")
            self.assertTrue(applied_light)
            self.assertEqual(self.app.property("studio_theme"), THEME_LIGHT_NAME)
            self.assertEqual(current_theme_scheme(self.app), "light")
            self.assertFalse(apply_studio_theme(self.app, scheme="light"))
            self.assertEqual(self.app.styleSheet(), light_qss)
            light_bg = self.app.palette().color(QtGui.QPalette.ColorRole.Window)
            self.assertGreater(light_bg.lightness(), 200)

            for role in ("primary", "danger", "dangerLarge", "warning"):
                probe = QtWidgets.QPushButton("测试按钮")
                set_widget_role(probe, role)
                self.assertEqual(probe.property("role"), role)
                probe.ensurePolished()
                self.app.processEvents()
                probe.deleteLater()
        finally:
            QtCore.qInstallMessageHandler(previous)
            apply_studio_theme(self.app, scheme="dark", force=True)

        qss_warnings = [
            msg for msg in warnings
            if "Could not parse" in msg or "Unknown property" in msg
        ]
        self.assertEqual(qss_warnings, [], f"Unexpected QSS warnings: {qss_warnings}")

    def test_auto_theme_follows_system_color_scheme_and_updates_live_window(self):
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
            with patch.object(
                self.app.styleHints(),
                "colorScheme",
                return_value=QtCore.Qt.ColorScheme.Light,
            ):
                apply_studio_theme(self.app, scheme="auto", force=True)
                self.assertEqual(current_theme_scheme(self.app), "light")
                self.assertEqual(self.app.property("studio_theme_mode"), "auto")

            window = FusionWindow(
                FakeSource(), Path(directory) / "settings.json", {}, {},
                camera_source="orbbec",
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            try:
                headings = window.findChildren(QtWidgets.QLabel, "bodySectionHeading")
                self.assertTrue(headings)
                self.assertTrue(all("#0369A1" in h.styleSheet() for h in headings))
                light_bg = tuple(round(c, 2) for c in window.plotter.background_color.float_rgb)
                self.assertGreater(sum(light_bg) / 3.0, 0.7)

                # Simulate live OS switch from Light -> Dark while window is open.
                watcher = self.app._studio_theme_watcher
                watcher._on_qt_scheme_changed(QtCore.Qt.ColorScheme.Dark)
                self.assertEqual(current_theme_scheme(self.app), "dark")
                self.assertEqual(self.app.property("studio_theme"), THEME_DARK_NAME)
                self.assertTrue(all("#7DD3FC" in h.styleSheet() for h in headings))
                dark_bg = tuple(round(c, 2) for c in window.plotter.background_color.float_rgb)
                self.assertLess(sum(dark_bg) / 3.0, 0.25)

                # Simulate live OS switch back Dark -> Light.
                watcher._on_qt_scheme_changed(QtCore.Qt.ColorScheme.Light)
                self.assertEqual(current_theme_scheme(self.app), "light")
                self.assertTrue(all("#0369A1" in h.styleSheet() for h in headings))
            finally:
                window.close()
                apply_studio_theme(self.app, scheme="dark", force=True)

    def test_studio_viewport_palette_and_floor_grid(self):
        self.assertTrue(STUDIO_MESH_KWARGS["smooth_shading"])
        self.assertEqual(set(STUDIO_PART_COLORS), {part.key for part in PARTS})
        for part in PARTS:
            color = part_color(part)
            self.assertTrue(color.startswith("#") and len(color) == 7, part.key)

        minor_grid, major_cross = build_floor_grid()
        self.assertGreater(minor_grid.n_points, 0)
        self.assertGreater(major_cross.n_points, 0)
        self.assertAlmostEqual(float(minor_grid.points[:, 2].mean()), STUDIO_FLOOR_Z, places=4)

    def test_simplified_stl_assets_geometry_budget_and_fk_bounds(self):
        import numpy as np
        import pyvista as pv

        model_dir = Path(__file__).resolve().parents[1] / "assets" / "models"
        positions: list[np.ndarray] = []
        total_cells = 0
        z_min = float("inf")
        z_max = float("-inf")
        for part in PARTS:
            path = model_dir / part.mesh
            self.assertTrue(path.is_file(), f"Missing STL model: {path}")
            mesh = pv.read(path)
            self.assertGreater(mesh.n_points, 100, part.key)
            self.assertGreaterEqual(mesh.n_cells, 400, part.key)
            pts = np.asarray(mesh.points, dtype=np.float64)
            self.assertTrue(np.isfinite(pts).all(), part.key)
            total_cells += int(mesh.n_cells)

            origin = np.asarray(part.offset, dtype=np.float64)
            if part.parent is not None:
                origin = positions[part.parent] + origin
            positions.append(origin)
            world_z = pts[:, 2] * 0.001 + origin[2]
            z_min = min(z_min, float(world_z.min()))
            z_max = max(z_max, float(world_z.max()))

        self.assertGreaterEqual(total_cells, 8_000)
        self.assertLessEqual(total_cells, 20_000)
        self.assertGreaterEqual(z_min, -0.905)
        self.assertLessEqual(z_min, -0.890)
        self.assertGreaterEqual(z_max, 0.855)
        self.assertLessEqual(z_max, 0.875)

    def test_phase2_studio_header_hud_and_pip_mirror(self):
        apply_studio_theme(self.app, force=True)

        class FakeSource:
            def __init__(self):
                self.devices = {}

            def seen_devices(self, max_age=3):
                return dict(self.devices)

            def seen_endpoints(self, max_age=3):
                return {}

            def poll_timed(self):
                return []

            def close(self):
                pass

        source = FakeSource()
        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(
                source, Path(directory) / "settings.json", {}, {},
                camera_source="orbbec",
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            try:
                header = window.studio_header
                stage = window.viewport_stage

                # Telemetry pills reflect live source & recording & hardware safety state
                self.assertEqual(header.imu_pill.property("role"), "pillIdle")
                self.assertTrue(header.estop_button.isHidden())

                source.devices = {"WT01": 1.0, "WT02": 1.0}
                window.camera_worker = object()
                window.session = object()
                paused = []

                class FakePhysical:
                    busy = True

                    def _pause(self, reason):
                        paused.append(reason)

                window.real_robot_dialog = FakePhysical()
                header.refresh()
                self.assertEqual(header.imu_pill.text(), "IMU 2/15")
                self.assertEqual(header.imu_pill.property("role"), "pillOk")
                self.assertEqual(header.camera_pill.property("role"), "pillInfo")
                self.assertEqual(header.record_button.property("role"), "danger")
                self.assertFalse(header.estop_button.isHidden())
                header.estop_button.click()
                self.assertEqual(paused, ["顶部栏快速制动"])

                # Viewport HUD camera presets and bidirectional axes toggle
                for preset in ("side", "top", "iso", "front"):
                    stage.preset_buttons[preset].click()
                    self.assertTrue(stage.preset_buttons[preset].isChecked())

                initial_axes = window.axes_checkbox.isChecked()
                stage.axes_button.click()
                self.assertEqual(window.axes_checkbox.isChecked(), not initial_axes)
                window.axes_checkbox.setChecked(initial_axes)
                self.assertEqual(stage.axes_button.isChecked(), initial_axes)

                # PiP camera mirror toggles without moving camera_preview ownership
                self.assertTrue(stage.pip_dock.isHidden())
                img = QtGui.QImage(320, 240, QtGui.QImage.Format.Format_RGB888)
                img.fill(QtGui.QColor("#38BDF8"))
                window._display_image(img)
                self.assertTrue(stage.pip_preview._original.isNull())
                stage.pip_button.setChecked(True)
                self.assertFalse(stage.pip_dock.isHidden())
                self.assertEqual(stage.pip_preview._original.size(), img.size())
                self.assertTrue(window.vision_sections["camera"][1].isAncestorOf(window.camera_preview))
            finally:
                window.camera_worker = None
                window.session = None
                window.real_robot_dialog = None
                window.close()

    def test_phase3_inspector_cards_drawers_and_ownership(self):
        apply_studio_theme(self.app, force=True)

        class FakeSource:
            def __init__(self):
                self.devices = {"WT03": 1.0}

            def seen_devices(self, max_age=3):
                return dict(self.devices)

            def seen_endpoints(self, max_age=3):
                return {}

            def poll_timed(self):
                return []

            def close(self):
                pass

        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(
                FakeSource(), Path(directory) / "settings.json",
                {"left_hand": "WT03"}, {}, camera_source="orbbec",
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            try:
                # IMU page: summary card + collapsed 15-part binding drawer
                drawer_header, drawer_body = window.imu_binding_drawer
                self.assertFalse(drawer_header.isChecked())
                self.assertTrue(drawer_body.isHidden())
                self.assertTrue(drawer_body.isAncestorOf(window.imu_assignment_scroll))
                self.assertEqual(window.imu_summary_card.badge.text(), "1 在线")
                self.assertEqual(window.imu_summary_card.badge.property("role"), "pillOk")
                drawer_header.setChecked(True)
                self.assertFalse(drawer_body.isHidden())

                # Robot page: simulation, hardware safety card, and end effector cards
                self.assertEqual(window.robot_cards["hardware"].property("role"), "safetyCard")
                self.assertTrue(window.robot_cards["simulation"].isAncestorOf(window.x1_preview_button))
                self.assertTrue(window.robot_cards["simulation"].isAncestorOf(window.scene_robot_button))
                self.assertTrue(window.robot_cards["simulation"].isAncestorOf(window.roarm_sim_button))
                self.assertTrue(window.robot_cards["hardware"].isAncestorOf(window.real_robot_button))
                self.assertTrue(window.robot_cards["end_effector"].isAncestorOf(window.gripper_gesture_button))

                # Calibration and Recording cards preserve original buttons
                self.assertTrue(window.calibration_cards["guide"].isAncestorOf(window.calibration_button))
                self.assertTrue(window.calibration_cards["manage"].isAncestorOf(window.reuse_calibration_button))
                self.assertTrue(window.recording_cards["joint"].isAncestorOf(window.session_button))
                self.assertTrue(window.recording_cards["csv"].isAncestorOf(window.record_button))

                # Motion & Vision section bodies styled as sectionBody
                for _header, body in window.motion_sections.values():
                    self.assertEqual(body.property("role"), "sectionBody")
                for _header, body in window.vision_sections.values():
                    self.assertEqual(body.property("role"), "sectionBody")
            finally:
                window.close()

    def test_phase4_real_robot_safety_roles_and_secondary_dialogs(self):
        from optusbproj_ubuntu.real_robot_arm_gui import RealRobotModesDialog
        from optusbproj_ubuntu.sam_visual_preview import Preview

        apply_studio_theme(self.app, force=True)
        viewer = QtWidgets.QWidget()
        viewer.engine = None
        viewer.replay_mode = False
        viewer.last_pose_estimate = None
        try:
            with patch.object(RealRobotModesDialog, "_refresh_ports"):
                dialog = RealRobotModesDialog(viewer)
            dialog.timer.stop()
            try:
                self.assertEqual(dialog.stop_button.property("role"), "dangerLarge")
                self.assertEqual(dialog.disconnect_button.property("role"), "danger")
                self.assertEqual(dialog.connect_button.property("role"), "primary")
                self.assertEqual(dialog.origin_button.property("role"), "warning")
                self.assertEqual(dialog.start_button.property("role"), "warning")
                self.assertEqual(dialog.status.property("role"), "inlineStatus")
                banners = [
                    lbl for lbl in dialog.findChildren(QtWidgets.QLabel)
                    if lbl.property("role") == "safetyBanner"
                ]
                self.assertGreaterEqual(len(banners), 1)
                for _header, body in dialog.control_sections.values():
                    self.assertEqual(body.property("role"), "sectionBody")
            finally:
                dialog.close()

            preview = Preview(viewer)
            preview.timer.stop()
            try:
                self.assertEqual(preview.status.property("role"), "inlineStatus")
                self.assertEqual(preview.capture_button.property("role"), "primary")
                self.assertEqual(preview.cancel_button.property("role"), "danger")
            finally:
                preview.hide()
                preview.deleteLater()
        finally:
            viewer.close()

    def test_phase5_layout_presets_persistence_and_branding(self):
        from optusbproj_ubuntu.studio_layout_prefs import (
            apply_layout_preset,
            load_layout_prefs,
            prefs_path,
        )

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
            settings = Path(directory) / "settings.json"
            window = FusionWindow(FakeSource(), settings, {}, {}, camera_source="orbbec")
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            try:
                self.assertIn("动映 Studio", window.windowTitle())
                engine, source = window.engine, window.source
                combo = window.studio_header.layout_combo
                self.assertEqual(combo.currentData(), "standard")

                # Switch through presets without altering engine/source
                idx = combo.findData("robot")
                self.assertGreaterEqual(idx, 0)
                combo.setCurrentIndex(idx)
                self.assertIs(window.engine, engine)
                self.assertIs(window.source, source)
                self.assertEqual(
                    window.workspace_tabs.tabText(window.workspace_tabs.currentIndex()),
                    "机器人",
                )
                self.assertFalse(window.viewport_stage.pip_dock.isHidden())
                self.assertTrue(prefs_path(settings).is_file())
                saved = load_layout_prefs(settings)
                self.assertEqual(saved["preset"], "robot")
                self.assertTrue(saved["pip_visible"])

                apply_layout_preset(window, "presentation", persist=True)
                self.assertEqual(combo.currentData(), "presentation")
                self.assertEqual(
                    window.workspace_tabs.tabText(window.workspace_tabs.currentIndex()),
                    "动捕预览",
                )
            finally:
                window.close()

            # Re-open window and verify persisted layout state restores cleanly
            reopened = FusionWindow(FakeSource(), settings, {}, {}, camera_source="orbbec")
            reopened.poll_timer.stop()
            reopened.stats_timer.stop()
            reopened.workspace_status_timer.stop()
            try:
                self.assertEqual(reopened.studio_header.layout_combo.currentData(), "presentation")
                self.assertTrue(reopened.viewport_stage.pip_button.isChecked())
                self.assertFalse(reopened.viewport_stage.pip_dock.isHidden())
            finally:
                reopened.close()

    def test_calibration_pose_guide_renders_all_poses_and_tracks_combined_steps(self):
        from optusbproj_ubuntu.calibration_pose_guide import (
            CalibrationPoseGuideWidget,
            canonical_pose,
        )
        from optusbproj_ubuntu.combined_calibration_gui import CombinedCalibrationDialog
        from test_camera_calibration_gui import Owner

        guide = CalibrationPoseGuideWidget()
        guide.resize(720, 248)
        try:
            for scheme in ("dark", "light"):
                apply_studio_theme(self.app, scheme=scheme, force=True)
                for phase in ("idle", "delay", "prepare", "hold", "validation", "tail", "complete", "cancelled"):
                    for step_key, scope in (
                        ("neutral", "bilateral"),
                        ("forward", "right"),
                        ("oblique", "bilateral"),
                        ("lateral", "left"),
                        ("validation", "bilateral"),
                        ("forward", "torso"),
                        ("lateral", "torso"),
                    ):
                        guide.set_state(
                            phase=phase,
                            step_key=step_key,
                            step_title=f"{step_key}",
                            scope=scope,
                            step_index=2,
                            total_steps=11,
                            remaining_s=2.4,
                            duration_s=4.0,
                            next_title="侧平举",
                            sample_note="已采有效同期帧：42 帧" if phase == "hold" else "",
                        )
                        pixmap = guide.grab()
                        self.assertFalse(pixmap.isNull())
            self.assertEqual(canonical_pose("oblique_repeat"), "oblique")
            self.assertEqual(canonical_pose("forward_repeat"), "forward")
        finally:
            guide.deleteLater()
            apply_studio_theme(self.app, scheme="dark", force=True)

        # Verify CombinedCalibrationDialog drives pose_guide through delay -> prepare -> hold -> complete
        with TemporaryDirectory() as folder:
            clock = [100.0]
            owner = Owner(Path(folder) / "record", clock)
            owner.engine.assignments = {
                "left_upper_arm": "LA",
                "left_forearm": "LF",
                "right_upper_arm": "RA",
                "right_forearm": "RF",
            }
            owner.engine.algorithm_modes = {k: "gyro_tilt" for k in owner.engine.assignments}
            owner._pose_change_error = lambda: None
            owner.camera_worker = type("Cam", (), {"capture_epoch": "e1"})()
            owner.x1_preview_dialog = None
            dialog = CombinedCalibrationDialog(owner)
            dialog.auto_analyze.setChecked(False)
            try:
                self.assertEqual(dialog.pose_guide.state.phase, "idle")
                with (
                    patch("optusbproj_ubuntu.camera_calibration_gui.time.monotonic", side_effect=lambda: clock[0]),
                    patch("optusbproj_ubuntu.camera_calibration_gui.time.monotonic_ns", side_effect=lambda: int(clock[0] * 1e9)),
                ):
                    dialog.begin()
                    dialog.timer.stop()
                    self.assertEqual(dialog.pose_guide.state.phase, "delay")
                    clock[0] += dialog.delay.value() + 0.1
                    owner.refresh()
                    dialog.tick()
                    self.assertEqual(dialog.pose_guide.state.phase, "prepare")
                    seen_phases = {dialog.pose_guide.state.phase}
                    seen_steps = {dialog.pose_guide.state.step_key}
                    while dialog.active:
                        clock[0] = dialog.deadline + 0.1
                        owner.refresh()
                        dialog.tick()
                        seen_phases.add(dialog.pose_guide.state.phase)
                        seen_steps.add(dialog.pose_guide.state.step_key)
                    self.assertIn("hold", seen_phases)
                    self.assertIn("oblique", seen_steps)
                    self.assertEqual(dialog.pose_guide.state.phase, "complete")
            finally:
                dialog.close()
                owner.close()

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
