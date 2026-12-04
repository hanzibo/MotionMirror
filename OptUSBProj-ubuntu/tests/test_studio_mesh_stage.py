"""Unit and GUI integration tests for MHR / SMPL 3D mesh stage rendering."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

from PySide6 import QtWidgets

from optusbproj_ubuntu.fusion_gui import FusionWindow
from optusbproj_ubuntu.studio_mesh_stage import (
    MeshFrame,
    SceneMeshFilter,
    camera_vertices_to_stage,
    validate_mesh_frame,
)
from optusbproj_ubuntu.studio_viewport import STUDIO_FLOOR_Z


def _sample_mesh_frame(*, model_kind: str = "mhr", source: str = "sam3d", cam_t=None, n_extra: int = 0) -> MeshFrame:
    # Simple pyramid-like human proxy in OpenCV camera coords:
    # head: (0, -0.85, 2.0), left_hand: (+0.5, -0.2, 2.0), right_hand: (-0.5, -0.2, 2.0),
    # chest_front: (0, -0.3, 1.85), feet: (0, +0.9, 2.0)
    verts = np.array(
        [
            [0.0, -0.85, 2.0],
            [0.5, -0.20, 2.0],
            [-0.5, -0.20, 2.0],
            [0.0, -0.30, 1.85],
            [0.0, 0.90, 2.0],
        ]
        + [[0.0, 0.0, 2.0]] * n_extra,
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [1, 4, 3],
            [2, 3, 4],
        ],
        dtype=np.uint32,
    )
    return MeshFrame(
        vertices=verts,
        faces=faces,
        model_kind=model_kind,
        source=source,
        captured_mono_ns=1_000_000_000,
        cam_t=np.asarray(cam_t, dtype=np.float32) if cam_t is not None else None,
        vertices_in_camera_world=False,
    )


class StudioMeshStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_camera_vertices_to_stage_preserves_anatomy_and_floor_grounding(self):
        frame = _sample_mesh_frame()
        staged, anchor = camera_vertices_to_stage(frame, grounded=True, y_offset=0.0)
        # Head (index 0) is highest +Z, feet (index 4) sit on STUDIO_FLOOR_Z
        self.assertAlmostEqual(float(staged[:, 2].min()), STUDIO_FLOOR_Z, places=4)
        self.assertGreater(float(staged[0, 2]), float(staged[4, 2]) + 1.5)
        # Left hand (index 1, +x_cam) is +Y, right hand (index 2, -x_cam) is -Y
        self.assertGreater(float(staged[1, 1]), float(staged[2, 1]))
        # Chest facing camera (index 3, smaller z_cam) has larger +X_stage
        self.assertGreater(float(staged[3, 0]), float(staged[0, 0]))

        # Camera-space displacement mode preserves world motion relative to anchor
        moved = _sample_mesh_frame(cam_t=[0.4, 0.0, -0.3])
        staged_0, latched = camera_vertices_to_stage(
            _sample_mesh_frame(cam_t=[0.0, 0.0, 0.0]), grounded=False, y_offset=0.0
        )
        staged_1, _ = camera_vertices_to_stage(moved, grounded=False, y_offset=0.0, anchor=latched)
        # +0.4 x_cam -> +0.4 y_stage; -0.3 z_cam (closer to camera) -> +0.3 x_stage
        self.assertAlmostEqual(float(staged_1[0, 1] - staged_0[0, 1]), 0.4, places=4)
        self.assertAlmostEqual(float(staged_1[0, 0] - staged_0[0, 0]), 0.3, places=4)

    def test_validate_mesh_frame_rejects_bad_geometry(self):
        bad_nan = _sample_mesh_frame()
        bad_nan.vertices[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_mesh_frame(bad_nan)

        bad_idx = MeshFrame(
            vertices=np.zeros((3, 3), dtype=np.float32),
            faces=np.array([[0, 1, 5]], dtype=np.uint32),
            model_kind="smpl",
            source="fab",
            captured_mono_ns=1,
        )
        with self.assertRaises(ValueError):
            validate_mesh_frame(bad_idx)

    def test_fusion_window_mesh_mode_switching_inplace_update_and_standalone_window(self):
        class FakeSource:
            def seen_devices(self, max_age=3):
                return {}

            def seen_endpoints(self, max_age=3):
                return {}

            def poll_timed(self):
                return []

            def close(self):
                pass

        class FakeWorker:
            scene_mesh_sink = None

        with TemporaryDirectory() as directory, patch.object(FusionWindow, "start_camera"):
            window = FusionWindow(
                FakeSource(), Path(directory) / "settings.json", {}, {}, camera_source="orbbec"
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            worker = FakeWorker()
            window.pose_worker = worker
            try:
                # Default: STL mode, mesh sink inactive (zero overhead)
                self.assertEqual(window.viewport_display_mode, "stl")
                self.assertFalse(window.needs_scene_mesh())
                window.sync_scene_mesh_sink()
                self.assertIsNone(worker.scene_mesh_sink)

                # Switch to MHR/SMPL in-place mode via Viewport HUD button
                window.viewport_stage.display_mode_buttons["mesh"].click()
                self.assertEqual(window.viewport_display_mode, "mesh")
                self.assertTrue(window.needs_scene_mesh())
                self.assertIsNotNone(worker.scene_mesh_sink)
                self.assertTrue(all(not a.GetVisibility() for a in window.actors))

                # Deliver two MHR frames -> actor created once and updated in-place
                f1 = _sample_mesh_frame(model_kind="mhr", source="instanthmr")
                window._on_scene_mesh_frame(f1)
                first_actor = window.mesh_stage_actor.actor
                self.assertIsNotNone(first_actor)
                self.assertTrue(first_actor.GetVisibility())

                f2 = _sample_mesh_frame(model_kind="mhr", source="instanthmr")
                f2.vertices[1, 1] -= 0.25
                window._on_scene_mesh_frame(f2)
                self.assertIs(window.mesh_stage_actor.actor, first_actor)

                # Deliver a SMPL topology (different vertex count) -> cleanly swaps topology
                f_smpl = _sample_mesh_frame(model_kind="smpl", source="fab", n_extra=2)
                window._on_scene_mesh_frame(f_smpl)
                self.assertIsNot(window.mesh_stage_actor.actor, first_actor)

                # Side-by-side comparison mode shows both STL and Mesh with opposite Y offsets
                window.viewport_stage.display_mode_buttons["side_by_side"].click()
                self.assertEqual(window.viewport_display_mode, "side_by_side")
                self.assertTrue(all(a.GetVisibility() for a in window.actors))
                self.assertTrue(window.mesh_stage_actor.actor.GetVisibility())
                self.assertAlmostEqual(window.mesh_stage_actor.y_offset, 0.60, places=3)

                # Material mode & standalone 3D mesh window
                window.mesh_material_combo.setCurrentIndex(1)  # wireframe
                self.assertEqual(window.mesh_stage_actor.material_mode, "wireframe")
                window.open_standalone_mesh_window()
                standalone = window.standalone_mesh_window
                self.assertIsNotNone(standalone)
                self.assertTrue(standalone.isVisible())
                self.assertIsNotNone(standalone.stage_actor.actor)

                # Return main viewport to STL while standalone is open -> sink stays active
                window.viewport_stage.display_mode_buttons["stl"].click()
                self.assertTrue(window.needs_scene_mesh())
                self.assertIsNotNone(worker.scene_mesh_sink)

                # Close standalone -> sink disconnects cleanly for zero overhead
                standalone.close()
                self.app.processEvents()
                self.assertFalse(window.needs_scene_mesh())
                self.assertIsNone(worker.scene_mesh_sink)
            finally:
                window.pose_worker = None
                window.close()

    def test_scene_mesh_filter_one_euro_and_visual_gate(self):
        filt = SceneMeshFilter()
        base = _sample_mesh_frame(model_kind="mhr", source="fab", cam_t=[0.0, 0.0, 2.0])
        self.assertIsNone(filt.apply(base, mode="raw"))

        # One Euro attenuates high-frequency vertex jitter while keeping raw frame immutable
        one_euro_cfg = {"rotation": (True, 0.5, 0.0, 1.0), "translation": (True, 0.5, 0.0, 1.0)}
        f0 = MeshFrame(
            vertices=base.vertices.copy(),
            faces=base.faces,
            model_kind="mhr",
            source="fab",
            captured_mono_ns=1_000_000_000,
            cam_t=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        )
        out0 = filt.apply(f0, mode="one_euro", one_euro_settings=one_euro_cfg)
        self.assertIsNotNone(out0)
        self.assertEqual(out0.filter_mode, "one_euro")
        np.testing.assert_allclose(out0.vertices, f0.vertices)

        jittered_verts = base.vertices.copy()
        jittered_verts[1, 0] += 0.10
        f1 = MeshFrame(
            vertices=jittered_verts,
            faces=base.faces,
            model_kind="mhr",
            source="fab",
            captured_mono_ns=1_033_333_333,
            cam_t=np.array([0.10, 0.0, 2.0], dtype=np.float32),
        )
        out1 = filt.apply(f1, mode="one_euro", one_euro_settings=one_euro_cfg)
        self.assertIsNotNone(out1)
        self.assertEqual(out1.filter_mode, "one_euro")
        # Filtered delta must be strictly smaller than raw 0.10m step
        self.assertLess(abs(float(out1.vertices[1, 0] - f0.vertices[1, 0])), 0.05)
        self.assertLess(abs(float(out1.cam_t[0] - f0.cam_t[0])), 0.05)
        # Raw input frame remains untouched
        self.assertAlmostEqual(float(f1.vertices[1, 0] - f0.vertices[1, 0]), 0.10, places=5)

        # Visual gate mode attenuates jitter under static gates (0.0 across all 7 body parts)
        studio_root = Path("/home/hzb/Work/sam3d-body-deploy")
        studio_arg = str(studio_root) if (studio_root / "studio/body/temporal_stabilizer.py").is_file() else None
        g0 = MeshFrame(
            vertices=base.vertices.copy(),
            faces=base.faces,
            model_kind="mhr",
            source="fab",
            captured_mono_ns=2_000_000_000,
            cam_t=np.array([0.0, 0.0, 2.0], dtype=np.float32),
            visual_gates=np.zeros(7, dtype=np.float64),
        )
        g1 = MeshFrame(
            vertices=jittered_verts.copy(),
            faces=base.faces,
            model_kind="mhr",
            source="fab",
            captured_mono_ns=2_033_333_333,
            cam_t=np.array([0.08, 0.0, 2.0], dtype=np.float32),
            visual_gates=np.zeros(7, dtype=np.float64),
        )
        vg0 = filt.apply(g0, mode="visual_gate", studio=studio_arg)
        vg1 = filt.apply(g1, mode="visual_gate", studio=studio_arg)
        self.assertIsNotNone(vg0)
        self.assertIsNotNone(vg1)
        self.assertEqual(vg1.filter_mode, "visual_gate")
        self.assertLess(abs(float(vg1.vertices[1, 0] - g0.vertices[1, 0])), 0.05)

    def test_viewport_hud_mesh_raw_vs_filtered_toggle_and_standalone_sync(self):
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
                FakeSource(), Path(directory) / "settings.json", {}, {}, camera_source="orbbec"
            )
            window.poll_timer.stop()
            window.stats_timer.stop()
            window.workspace_status_timer.stop()
            try:
                hud_btn = window.viewport_stage.mesh_filter_button
                # Hidden in STL mode, shown in mesh / side_by_side modes
                self.assertTrue(hud_btn.isHidden())
                window.viewport_stage.display_mode_buttons["mesh"].click()
                self.assertFalse(hud_btn.isHidden())

                # Default visual_pose_filter is one_euro -> button enabled & checked
                self.assertTrue(hud_btn.isEnabled())
                self.assertTrue(hud_btn.isChecked())
                self.assertEqual(hud_btn.text(), "网格：One Euro")

                # Feed two frames with a step jump
                f0 = _sample_mesh_frame(model_kind="mhr", source="fab")
                f1_verts = f0.vertices.copy()
                f1_verts[1, 0] += 0.20
                f1 = MeshFrame(
                    vertices=f1_verts,
                    faces=f0.faces,
                    model_kind="mhr",
                    source="fab",
                    captured_mono_ns=1_033_333_333,
                )
                window._on_scene_mesh_frame(f0)
                window._on_scene_mesh_frame(f1)
                self.assertEqual(window.last_mesh_frame.filter_mode, "one_euro")
                self.assertIn("One Euro", window.viewport_stage.footer_left.text())
                filtered_x = float(window.last_mesh_frame.vertices[1, 0])
                self.assertLess(abs(filtered_x - float(f0.vertices[1, 0])), 0.19)

                # Open standalone window and verify toggle stays synchronized
                window.open_standalone_mesh_window()
                standalone = window.standalone_mesh_window
                self.assertTrue(standalone.filter_toggle_button.isChecked())
                self.assertEqual(standalone.filter_toggle_button.text(), "网格：One Euro")

                # Toggle off via main HUD -> instant switch to raw without waiting for next frame
                hud_btn.click()
                self.assertFalse(hud_btn.isChecked())
                self.assertEqual(hud_btn.text(), "网格：原始预测")
                self.assertFalse(standalone.filter_toggle_button.isChecked())
                self.assertEqual(window.last_mesh_frame.filter_mode, "raw")
                self.assertAlmostEqual(float(window.last_mesh_frame.vertices[1, 0]), float(f1.vertices[1, 0]), places=5)
                self.assertIn("原始预测", window.viewport_stage.footer_left.text())

                # Toggle back on via standalone window -> main HUD follows immediately
                standalone.filter_toggle_button.click()
                self.assertTrue(hud_btn.isChecked())
                self.assertEqual(window.last_mesh_frame.filter_mode, "one_euro")

                # Switch downstream filter mode to visual_gate -> label updates to 门控滤波
                window.visual_pose_filter.configure({**window.visual_pose_filter.settings, "mode": "visual_gate"})
                window.on_visual_filter_changed()
                self.assertTrue(hud_btn.isEnabled())
                self.assertEqual(hud_btn.text(), "网格：门控滤波")

                # Switch downstream filter mode to raw -> button disabled and falls back to raw
                window.visual_pose_filter.configure({**window.visual_pose_filter.settings, "mode": "raw"})
                window.on_visual_filter_changed()
                self.assertFalse(hud_btn.isEnabled())
                self.assertFalse(hud_btn.isChecked())
                self.assertEqual(hud_btn.text(), "网格：原始预测")
                self.assertEqual(window.last_mesh_frame.filter_mode, "raw")
            finally:
                window.close()

    def test_pelvis_anchoring_prevents_arm_reach_zoom_and_leg_lift_bobbing(self):
        import pyvista as pv
        from optusbproj_ubuntu.studio_mesh_stage import MeshStageActor

        plotter = pv.Plotter(off_screen=True)
        try:
            actor = MeshStageActor(plotter)
            actor.set_visible(True, render=False)
            actor.set_y_offset(0.60, render=False)
            pelvis = np.array([0.0, 0.0, 2.0], dtype=np.float32)
            base = _sample_mesh_frame(model_kind="mhr", source="fab")
            f0 = MeshFrame(
                vertices=base.vertices.copy(),
                faces=base.faces,
                model_kind="mhr",
                source="fab",
                captured_mono_ns=1_000_000_000,
                pelvis_local=pelvis,
            )
            actor.update_frame(f0, render=False)
            head_0 = np.asarray(actor.poly.points[0], dtype=np.float64).copy()
            chest_0 = np.asarray(actor.poly.points[3], dtype=np.float64).copy()
            self.assertAlmostEqual(float(actor.poly.points[:, 2].min()), STUDIO_FLOOR_Z, places=4)

            # Reach left hand +0.6m toward camera (-z_cam) & +0.5m left (+x_cam), and lift feet +0.35m (-y_cam)
            moved_verts = base.vertices.copy()
            moved_verts[1, 2] -= 0.60  # arm reach toward camera (+X stage)
            moved_verts[1, 0] += 0.50  # arm reach left (+Y stage)
            moved_verts[4, 1] -= 0.35  # feet lifted upward (+Z stage)
            f1 = MeshFrame(
                vertices=moved_verts,
                faces=base.faces,
                model_kind="mhr",
                source="fab",
                captured_mono_ns=1_033_333_333,
                pelvis_local=pelvis,
            )
            actor.update_frame(f1, render=False)
            head_1 = np.asarray(actor.poly.points[0], dtype=np.float64).copy()
            chest_1 = np.asarray(actor.poly.points[3], dtype=np.float64).copy()
            # Head and chest must not drift along camera depth (X), lateral (Y), or vertical (Z)
            np.testing.assert_allclose(head_1, head_0, atol=1e-4)
            np.testing.assert_allclose(chest_1, chest_0, atol=1e-4)

            # Standing taller than initial frame extends floor envelope so feet never clip under floor
            taller_verts = base.vertices.copy()
            taller_verts[4, 1] += 0.20  # foot 0.20m lower (+y_cam)
            f2 = MeshFrame(
                vertices=taller_verts,
                faces=base.faces,
                model_kind="mhr",
                source="fab",
                captured_mono_ns=1_066_666_666,
                pelvis_local=pelvis,
            )
            actor.update_frame(f2, render=False)
            self.assertAlmostEqual(float(actor.poly.points[:, 2].min()), STUDIO_FLOOR_Z, places=4)
        finally:
            plotter.close()


if __name__ == "__main__":
    unittest.main()
