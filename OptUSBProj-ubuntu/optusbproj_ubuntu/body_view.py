"""BodyView extracted from the main window; compatibility state stays on the host."""
from __future__ import annotations

import time
import pyvista as pv
from .skeleton import PARTS
from .studio_viewport import STUDIO_MESH_KWARGS, part_color, style_studio_plotter


class BodyView:
    def __init__(self, window, *, model_dir, triad_factory):
        self.window = window
        self.model_dir = model_dir
        self.triad_factory = triad_factory

    def _load_model(self) -> None:
        window = self.window
        missing = [part.mesh for part in PARTS if not (self.model_dir / part.mesh).is_file()]
        if missing:
            raise FileNotFoundError(f"缺少人体 STL 模型：{', '.join(missing)}")
        triad = self.triad_factory(0.105)
        for part in PARTS:
            mesh = pv.read(self.model_dir / part.mesh)
            mesh.points *= 0.001  # Original mesh units are millimetres.
            actor = window.plotter.add_mesh(mesh, color=part_color(part),
                                            **STUDIO_MESH_KWARGS)
            window.actors.append(actor)
            axis_actor = window.plotter.add_mesh(
                triad, scalars="axis_rgb", rgb=True, lighting=False,
                show_scalar_bar=False, pickable=False)
            window.axis_actors.append(axis_actor)
        style_studio_plotter(window.plotter, add_floor=True, show_axes=True)
        window._render_pose()
        window._front_view()


    def _front_view(self) -> None:
        window = self.window
        window.plotter.camera_position = [(2.5, 0.0, 0.15), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)]
        window.plotter.reset_camera()

    def _side_view(self) -> None:
        window = self.window
        window.plotter.camera_position = [(0.0, 2.5, 0.15), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)]
        window.plotter.reset_camera()

    def _top_view(self) -> None:
        window = self.window
        window.plotter.camera_position = [(0.01, 0.0, 2.8), (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)]
        window.plotter.reset_camera()

    def _iso_view(self) -> None:
        window = self.window
        window.plotter.camera_position = [(1.9, -1.6, 0.85), (0.0, 0.0, 0.05), (0.0, 0.0, 1.0)]
        window.plotter.reset_camera()

    def set_camera_preset(self, preset: str) -> None:
        presets = {
            "front": self._front_view,
            "side": self._side_view,
            "top": self._top_view,
            "iso": self._iso_view,
        }
        action = presets.get(preset)
        if action is None:
            raise ValueError(f"Unknown camera preset: {preset}")
        action()
        self.window.plotter.render()


    def _render_pose(self, matrices=None) -> None:
        window = self.window
        if matrices is None:
            matrices = window.engine.transforms()
        for actor, axis_actor, matrix in zip(window.actors, window.axis_actors, matrices):
            actor.user_matrix = matrix
            axis_actor.user_matrix = matrix
        window.plotter.render()
        window._render_dirty = False
        window._last_render = time.monotonic()


    def _toggle_axes(self, visible: bool) -> None:
        window = self.window
        for actor in window.axis_actors:
            actor.SetVisibility(visible)
        window._render_dirty = True

