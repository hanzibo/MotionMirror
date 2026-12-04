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


if __name__ == "__main__":
    unittest.main()
