"""Read-only MHR / SMPL 3D mesh stage renderer and standalone Studio window.

Strictly visual: never writes to PoseEngine, calibration, or robot control.
Uses proper SO(3) camera-to-stage axis alignment and in-place VTK point updates
for low-latency live rendering across SAM, InstantHMR, and FAB backends.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import weakref

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets

from .rgbd_pose import MODEL_SOURCES
from .studio_viewport import STUDIO_FLOOR_Z, style_studio_plotter
from .ui_theme import current_theme_scheme, register_theme_listener, set_widget_role

MODEL_KIND_LABELS = {
    "mhr": "MHR 网格",
    "smpl": "SMPL 网格",
}

MATERIAL_MODES = (
    ("solid", "工作室实体"),
    ("wireframe", "实体＋线框"),
    ("translucent", "半透明"),
)

_MESH_THEME_COLORS = {
    "dark": {
        "mhr": "#6FB7E8",
        "smpl": "#72C8A8",
        "edge": "#1E3A5F",
    },
    "light": {
        "mhr": "#4689BD",
        "smpl": "#3D9476",
        "edge": "#1E293B",
    },
}


@dataclass(frozen=True)
class MeshFrame:
    """Immutable read-only 3D body mesh snapshot in OpenCV camera coordinates."""

    vertices: np.ndarray  # (N, 3) float32, OpenCV camera axes (X right, Y down, Z depth)
    faces: np.ndarray  # (M, 3) uint32 triangle indices
    model_kind: str  # "mhr" | "smpl"
    source: str  # "sam3d" | "instanthmr" | "fab"
    captured_mono_ns: int
    cam_t: np.ndarray | None = None  # optional (3,) float32 translation
    vertices_in_camera_world: bool = False  # True if vertices already include cam_t


def validate_mesh_frame(frame: MeshFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate finite (N, 3) vertices and in-bounds (M, 3) triangle indices."""
    vertices = np.asarray(frame.vertices, dtype=np.float32)
    faces = np.asarray(frame.faces, dtype=np.uint32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("3D 网格顶点形状无效")
    if not np.isfinite(vertices).all():
        raise ValueError("3D 网格包含非有限顶点")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("3D 网格面片形状无效")
    if int(faces.max()) >= len(vertices):
        raise ValueError("3D 网格面片索引越界")
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces)


def camera_vertices_to_stage(
    frame: MeshFrame,
    *,
    grounded: bool = True,
    y_offset: float = 0.0,
    anchor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV camera vertices into WT901 stage axes (+X front, +Y left, +Z up).

    The rotation M = [[0, 0, -1], [1, 0, 0], [0, -1, 0]] has det(M) = +1 so
    triangle winding and outward normals are preserved without mirroring.
    Returns (staged_vertices_float32, anchor_used_float32).
    """
    vertices, _ = validate_mesh_frame(frame)
    v_cam = vertices
    if not grounded and frame.cam_t is not None and not frame.vertices_in_camera_world:
        cam_t = np.asarray(frame.cam_t, dtype=np.float32).reshape(3)
        if np.isfinite(cam_t).all():
            v_cam = vertices + cam_t

    staged = np.empty_like(v_cam, dtype=np.float32)
    staged[:, 0] = -v_cam[:, 2]
    staged[:, 1] = v_cam[:, 0]
    staged[:, 2] = -v_cam[:, 1]

    center_x = 0.5 * (float(staged[:, 0].min()) + float(staged[:, 0].max()))
    center_y = 0.5 * (float(staged[:, 1].min()) + float(staged[:, 1].max()))
    min_z = float(staged[:, 2].min())
    current_anchor = np.array([center_x, center_y, min_z], dtype=np.float32)

    used_anchor = current_anchor if (grounded or anchor is None) else np.asarray(anchor, dtype=np.float32)
    staged -= used_anchor
    staged[:, 1] += float(y_offset)
    staged[:, 2] += float(STUDIO_FLOOR_Z)
    return staged, used_anchor


def _hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


class MeshStageActor:
    """In-place PyVista MHR/SMPL mesh actor with zero-allocation point updates."""

    def __init__(self, plotter) -> None:
        self.plotter = plotter
        self.poly: pv.PolyData | None = None
        self.actor = None
        self._topology_sig: tuple[tuple[int, int], int] | None = None
        self._model_kind: str = "mhr"
        self.material_mode: str = "solid"
        self.grounded: bool = True
        self.y_offset: float = 0.0
        self.visible: bool = False
        self._anchor: np.ndarray | None = None
        self.last_frame: MeshFrame | None = None
        self.last_update_ms: float = 0.0

        self_ref = weakref.ref(self)

        def _on_theme(_scheme: str, ref=self_ref):
            obj = ref()
            if obj is None or getattr(obj.plotter, "_closed", False):
                return False
            obj._apply_appearance(rerender=obj.visible)
            return True

        register_theme_listener(_on_theme)

    def reset_anchor(self) -> None:
        self._anchor = None
        if self.last_frame is not None:
            self.update_frame(self.last_frame, render=self.visible)

    def set_visible(self, visible: bool, *, render: bool = False) -> None:
        self.visible = bool(visible)
        if self.actor is not None:
            self.actor.SetVisibility(self.visible)
        if render:
            self._safe_render()

    def set_y_offset(self, y_offset: float, *, render: bool = False) -> None:
        if abs(self.y_offset - y_offset) < 1e-6:
            return
        self.y_offset = float(y_offset)
        if self.last_frame is not None:
            self.update_frame(self.last_frame, render=render)

    def set_grounded(self, grounded: bool, *, render: bool = True) -> None:
        self.grounded = bool(grounded)
        if grounded:
            self._anchor = None
        if self.last_frame is not None:
            self.update_frame(self.last_frame, render=render and self.visible)

    def set_material_mode(self, mode: str, *, render: bool = True) -> None:
        if mode not in ("solid", "wireframe", "translucent"):
            return
        self.material_mode = mode
        self._apply_appearance(rerender=render and self.visible)

    def _safe_render(self) -> None:
        try:
            self.plotter.render()
        except Exception:
            pass

    def _apply_appearance(self, *, rerender: bool = False) -> None:
        if self.actor is None or not hasattr(self.actor, "GetProperty"):
            return
        palette = _MESH_THEME_COLORS.get(current_theme_scheme(), _MESH_THEME_COLORS["dark"])
        color_hex = palette.get(self._model_kind, palette["mhr"])
        edge_hex = palette["edge"]
        prop = self.actor.GetProperty()
        prop.SetColor(*_hex_to_rgb_unit(color_hex))
        prop.SetEdgeColor(*_hex_to_rgb_unit(edge_hex))
        prop.SetEdgeVisibility(self.material_mode == "wireframe")
        prop.SetOpacity(0.65 if self.material_mode == "translucent" else 1.0)
        if rerender:
            self._safe_render()

    def update_frame(self, frame: MeshFrame, *, render: bool = True) -> None:
        started = time.perf_counter()
        _verts, faces = validate_mesh_frame(frame)
        staged, used_anchor = camera_vertices_to_stage(
            frame,
            grounded=self.grounded,
            y_offset=self.y_offset,
            anchor=None if self.grounded else self._anchor,
        )
        if not self.grounded and self._anchor is None:
            self._anchor = used_anchor

        # Topology signature: (faces.shape, cheap checksum on first/last indices)
        sig = (
            faces.shape,
            int(faces[0, 0]) + int(faces[-1, -1]) * 31 + len(staged) * 997,
        )
        self._model_kind = frame.model_kind if frame.model_kind in MODEL_KIND_LABELS else "mhr"

        if self.poly is None or self.actor is None or self._topology_sig != sig:
            if self.actor is not None:
                try:
                    self.plotter.remove_actor(self.actor, render=False)
                except Exception:
                    pass
            vtk_faces = np.hstack(
                [np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)]
            ).ravel()
            self.poly = pv.PolyData(staged.copy(), vtk_faces)
            palette = _MESH_THEME_COLORS.get(current_theme_scheme(), _MESH_THEME_COLORS["dark"])
            self.actor = self.plotter.add_mesh(
                self.poly,
                color=palette.get(self._model_kind, palette["mhr"]),
                smooth_shading=False,
                show_edges=self.material_mode == "wireframe",
                edge_color=palette["edge"],
                opacity=0.65 if self.material_mode == "translucent" else 1.0,
                specular=0.18,
                specular_power=20.0,
                ambient=0.24,
                diffuse=0.74,
                reset_camera=False,
                render=False,
            )
            self._topology_sig = sig
            self.actor.SetVisibility(self.visible)
        else:
            self.poly.points[:] = staged
            self.poly.Modified()
            self._apply_appearance(rerender=False)
            self.actor.SetVisibility(self.visible)

        self.last_frame = frame
        self.last_update_ms = (time.perf_counter() - started) * 1000.0
        if render and self.visible:
            self._safe_render()


class StandaloneMeshWindow(QtWidgets.QDialog):
    """Independent 3D MHR/SMPL Studio viewer window (supports dual-monitor demos)."""

    visibility_changed = QtCore.Signal(bool)

    def __init__(self, owner: QtWidgets.QMainWindow) -> None:
        super().__init__(owner, QtCore.Qt.WindowType.Window)
        self.owner = owner
        self.setWindowTitle("动映 Studio · MHR / SMPL 3D 人体网格场景")
        self.resize(860, 760)
        self.setModal(False)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # Top HUD bar
        hud = QtWidgets.QFrame(self)
        set_widget_role(hud, "viewportHud")
        hud_layout = QtWidgets.QHBoxLayout(hud)
        hud_layout.setContentsMargins(8, 5, 8, 5)
        hud_layout.setSpacing(5)

        for preset, label in (("front", "正视"), ("side", "侧视"), ("top", "顶视"), ("iso", "斜视")):
            btn = QtWidgets.QPushButton(label)
            set_widget_role(btn, "hudChip")
            btn.clicked.connect(lambda _checked=False, name=preset: self.set_camera_preset(name))
            hud_layout.addWidget(btn)

        reset_btn = QtWidgets.QPushButton("重置")
        set_widget_role(reset_btn, "hudChip")
        reset_btn.clicked.connect(self.reset_camera)
        hud_layout.addWidget(reset_btn)

        hud_layout.addStretch(1)

        self.material_combo = QtWidgets.QComboBox()
        for value, label in MATERIAL_MODES:
            self.material_combo.addItem(label, value)
        set_widget_role(self.material_combo, "headerCombo")
        self.material_combo.currentIndexChanged.connect(
            lambda _i: self.stage_actor.set_material_mode(self.material_combo.currentData())
        )
        hud_layout.addWidget(self.material_combo)

        self.world_move_check = QtWidgets.QCheckBox("相机位移")
        self.world_move_check.setToolTip("关闭时原地居中贴地；开启时保留模型在相机空间中的三维平移。")
        self.world_move_check.toggled.connect(lambda checked: self.stage_actor.set_grounded(not checked))
        hud_layout.addWidget(self.world_move_check)

        recenter_btn = QtWidgets.QPushButton("归中")
        set_widget_role(recenter_btn, "hudChip")
        recenter_btn.setToolTip("重新将当前位置设为舞台原点")
        recenter_btn.clicked.connect(lambda: self.stage_actor.reset_anchor())
        hud_layout.addWidget(recenter_btn)

        outer.addWidget(hud)

        from pyvistaqt import QtInteractor

        self.plotter = QtInteractor(self)
        outer.addWidget(self.plotter.interactor, 1)
        style_studio_plotter(self.plotter, add_floor=True, show_axes=True)
        self.stage_actor = MeshStageActor(self.plotter)
        self.stage_actor.set_visible(True)
        self.set_camera_preset("front")

        # Bottom telemetry footer
        footer = QtWidgets.QFrame(self)
        set_widget_role(footer, "viewportFooter")
        footer_layout = QtWidgets.QHBoxLayout(footer)
        footer_layout.setContentsMargins(10, 5, 10, 5)
        self.status_label = QtWidgets.QLabel("等待 MHR / SMPL 网格帧… 请在主界面启动 SAM、InstantHMR 或 FAB。")
        set_widget_role(self.status_label, "viewportMetric")
        footer_layout.addWidget(self.status_label, 1)
        outer.addWidget(footer)

    def set_camera_preset(self, preset: str) -> None:
        positions = {
            "front": [(2.5, 0.0, 0.15), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)],
            "side": [(0.0, 2.5, 0.15), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)],
            "top": [(0.01, 0.0, 2.8), (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)],
            "iso": [(1.9, -1.6, 0.85), (0.0, 0.0, 0.05), (0.0, 0.0, 1.0)],
        }
        self.plotter.camera_position = positions.get(preset, positions["front"])
        self.plotter.reset_camera()
        self.plotter.render()

    def reset_camera(self) -> None:
        self.plotter.reset_camera()
        self.plotter.render()

    def consume_frame(self, frame: MeshFrame) -> None:
        try:
            self.stage_actor.update_frame(frame, render=self.isVisible())
        except ValueError as exc:
            self.status_label.setText(f"网格帧无效：{exc}")
            return
        src = MODEL_SOURCES.get(frame.source, frame.source.upper())
        kind = MODEL_KIND_LABELS.get(frame.model_kind, frame.model_kind.upper())
        mode = "相机位移" if not self.stage_actor.grounded else "原地贴地"
        self.status_label.setText(
            f"{src} · {kind} · {len(frame.vertices):,} 顶点 / {len(frame.faces):,} 面 · "
            f"{mode} · 更新 {self.stage_actor.last_update_ms:.1f} ms"
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.visibility_changed.emit(False)

    def closeEvent(self, event) -> None:
        self.hide()
        event.ignore()  # Keep VTK context reusable; closed with parent FusionWindow.
