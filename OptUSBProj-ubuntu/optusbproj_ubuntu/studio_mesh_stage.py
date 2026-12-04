"""Read-only MHR / SMPL 3D mesh stage renderer and standalone Studio window.

Strictly visual: never writes to PoseEngine, calibration, or robot control.
Uses proper SO(3) camera-to-stage axis alignment and in-place VTK point updates
for low-latency live rendering across SAM, InstantHMR, and FAB backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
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

MESH_FILTER_STATE_LABELS = {
    "raw": "原始预测",
    "one_euro": "One Euro 滤波",
    "visual_gate": "门控滤波",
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
    filter_mode: str = "raw"  # "raw" | "one_euro" | "visual_gate"
    visual_gates: np.ndarray | None = None  # optional (7,) per-part motion gates
    bbox: np.ndarray | None = None  # optional (4,) xyxy box in undistorted image
    keypoints_2d: np.ndarray | None = None  # optional (70, 2) 2D keypoints
    pelvis_local: np.ndarray | None = None  # optional (3,) float32 pelvis anchor in local camera coords
    gated_pelvis_local: np.ndarray | None = None  # optional (3,) float32 visual-gate filtered pelvis


_STUDIO_MESH_STABILIZER_CACHE: dict[str, type] = {}


def _load_mesh_stabilizer_cls(studio: str | Path | None):
    if not studio:
        return None
    root = str(Path(studio).expanduser().resolve())
    cached = _STUDIO_MESH_STABILIZER_CACHE.get(root)
    if cached is not None:
        return cached
    module_path = Path(root) / "studio/body/temporal_stabilizer.py"
    if not module_path.is_file():
        return None
    spec = spec_from_file_location("_wt901_studio_mesh_stabilizer", module_path)
    if spec is None or spec.loader is None:
        return None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "VisualGatedMeshStabilizer", None)
    if cls is not None:
        _STUDIO_MESH_STABILIZER_CACHE[root] = cls
    return cls


def _one_euro_alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff_hz, 1e-4))
    return 1.0 / (1.0 + tau / dt)


class MeshOneEuroFilter:
    """Causal vectorized One Euro filter for (N, 3) mesh vertices or (3,) translation."""

    def __init__(self, max_gap_s: float = 0.5) -> None:
        self.max_gap_s = float(max_gap_s)
        self.reset()

    def reset(self) -> None:
        self._stamp: float | None = None
        self._prev_raw: np.ndarray | None = None
        self._prev_filtered: np.ndarray | None = None
        self._prev_deriv: np.ndarray | None = None

    def step(
        self,
        values: np.ndarray,
        timestamp_s: float,
        *,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
    ) -> np.ndarray:
        raw = np.asarray(values, dtype=np.float32)
        ts = float(timestamp_s)
        if (
            self._stamp is None
            or self._prev_raw is None
            or self._prev_filtered is None
            or self._prev_deriv is None
            or self._prev_raw.shape != raw.shape
            or not (0.0 < ts - self._stamp <= self.max_gap_s)
        ):
            self._stamp = ts
            self._prev_raw = raw.copy()
            self._prev_filtered = raw.copy()
            self._prev_deriv = np.zeros_like(raw, dtype=np.float32)
            return raw.copy()

        dt = max(ts - self._stamp, 1e-4)
        deriv = (raw - self._prev_raw) / dt
        a_d = float(_one_euro_alpha(float(d_cutoff), dt))
        dx_hat = self._prev_deriv + a_d * (deriv - self._prev_deriv)

        if raw.ndim == 2:
            speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        else:
            speed = float(np.linalg.norm(dx_hat))
        cutoff = float(min_cutoff) + float(beta) * speed
        a = _one_euro_alpha(cutoff, dt)
        filtered = (self._prev_filtered + a * (raw - self._prev_filtered)).astype(np.float32, copy=False)

        self._stamp = ts
        self._prev_raw = raw.copy()
        self._prev_filtered = filtered.copy()
        self._prev_deriv = dx_hat.astype(np.float32, copy=False)
        return filtered


class SceneMeshFilter:
    """Read-only display filter mirroring WT901's active One Euro or Visual Gate v2 mode."""

    def __init__(self) -> None:
        self._vertex_one_euro = MeshOneEuroFilter()
        self._cam_one_euro = MeshOneEuroFilter()
        self._pelvis_one_euro = MeshOneEuroFilter()
        self._gate_stabilizer = None
        self._gate_studio: str | None = None
        self._stream_sig: tuple | None = None

    def reset(self) -> None:
        self._vertex_one_euro.reset()
        self._cam_one_euro.reset()
        self._pelvis_one_euro.reset()
        if self._gate_stabilizer is not None:
            self._gate_stabilizer.reset()
        self._stream_sig = None

    def apply(
        self,
        frame: MeshFrame,
        *,
        mode: str,
        one_euro_settings: dict | None = None,
        studio: str | Path | None = None,
    ) -> MeshFrame | None:
        if mode not in ("one_euro", "visual_gate"):
            if self._stream_sig is not None:
                self.reset()
            return None

        verts, faces = validate_mesh_frame(frame)
        sig = (mode, frame.source, frame.model_kind, len(verts), bool(frame.vertices_in_camera_world))
        if sig != self._stream_sig:
            self.reset()
            self._stream_sig = sig

        ts = float(frame.captured_mono_ns) / 1e9
        cam_t = None
        if frame.cam_t is not None:
            c = np.asarray(frame.cam_t, dtype=np.float32).reshape(3)
            if np.isfinite(c).all():
                cam_t = c
        pelvis_local = None
        if frame.pelvis_local is not None:
            p = np.asarray(frame.pelvis_local, dtype=np.float32).reshape(3)
            if np.isfinite(p).all():
                pelvis_local = p

        if mode == "one_euro":
            cfg = one_euro_settings or {}
            rot_cfg = cfg.get("rotation", (True, 1.5, 5.0, 1.0))
            trans_cfg = cfg.get("translation", (False, 1.5, 5.0, 1.0))
            rot_on = bool(rot_cfg[0])
            trans_on = bool(trans_cfg[0])
            if not rot_on and not trans_on:
                return None
            if rot_on:
                v_out = self._vertex_one_euro.step(
                    verts, ts,
                    min_cutoff=float(rot_cfg[1]),
                    beta=float(rot_cfg[2]),
                    d_cutoff=float(rot_cfg[3]),
                )
                p_out = (
                    self._pelvis_one_euro.step(
                        pelvis_local, ts,
                        min_cutoff=float(rot_cfg[1]),
                        beta=float(rot_cfg[2]),
                        d_cutoff=float(rot_cfg[3]),
                    )
                    if pelvis_local is not None else None
                )
            else:
                self._vertex_one_euro.reset()
                self._pelvis_one_euro.reset()
                v_out = verts.copy()
                p_out = None if pelvis_local is None else pelvis_local.copy()
            if trans_on and cam_t is not None:
                c_out = self._cam_one_euro.step(
                    cam_t, ts,
                    min_cutoff=float(trans_cfg[1]),
                    beta=float(trans_cfg[2]),
                    d_cutoff=float(trans_cfg[3]),
                )
            else:
                self._cam_one_euro.reset()
                c_out = None if cam_t is None else cam_t.copy()
            return MeshFrame(
                vertices=np.ascontiguousarray(v_out, dtype=np.float32),
                faces=faces,
                model_kind=frame.model_kind,
                source=frame.source,
                captured_mono_ns=frame.captured_mono_ns,
                cam_t=None if c_out is None else np.ascontiguousarray(c_out, dtype=np.float32),
                vertices_in_camera_world=frame.vertices_in_camera_world,
                filter_mode="one_euro",
                visual_gates=frame.visual_gates,
                bbox=frame.bbox,
                keypoints_2d=frame.keypoints_2d,
                pelvis_local=None if p_out is None else np.ascontiguousarray(p_out, dtype=np.float32),
                gated_pelvis_local=frame.gated_pelvis_local,
            )

        # mode == "visual_gate"
        studio_key = str(Path(studio).expanduser().resolve()) if studio else None
        if self._gate_stabilizer is None or self._gate_studio != studio_key:
            cls = _load_mesh_stabilizer_cls(studio_key)
            self._gate_stabilizer = cls() if cls is not None else None
            self._gate_studio = studio_key
        if self._gate_stabilizer is not None:
            v_f, c_f = self._gate_stabilizer.step(
                None,
                verts,
                cam_t,
                frame.bbox,
                ts,
                frame.keypoints_2d,
                external_gates=frame.visual_gates,
            )
            if np.isfinite(v_f).all() and (c_f is None or np.isfinite(c_f).all()):
                gated_p = None
                if frame.gated_pelvis_local is not None:
                    gp = np.asarray(frame.gated_pelvis_local, dtype=np.float32).reshape(3)
                    if np.isfinite(gp).all():
                        gated_p = gp.copy()
                if gated_p is None:
                    torso_w = getattr(self._gate_stabilizer, "_torso_anchor_w", None)
                    if torso_w is not None and len(torso_w) == len(v_f):
                        gated_p = np.asarray(torso_w @ v_f, dtype=np.float32).reshape(3)
                    elif pelvis_local is not None:
                        gated_p = self._pelvis_one_euro.step(
                            pelvis_local, ts, min_cutoff=0.6, beta=3.0, d_cutoff=1.0
                        )
                return MeshFrame(
                    vertices=np.ascontiguousarray(v_f, dtype=np.float32),
                    faces=faces,
                    model_kind=frame.model_kind,
                    source=frame.source,
                    captured_mono_ns=frame.captured_mono_ns,
                    cam_t=None if c_f is None else np.ascontiguousarray(c_f, dtype=np.float32).reshape(3),
                    vertices_in_camera_world=frame.vertices_in_camera_world,
                    filter_mode="visual_gate",
                    visual_gates=frame.visual_gates,
                    bbox=frame.bbox,
                    keypoints_2d=frame.keypoints_2d,
                    pelvis_local=gated_p,
                    gated_pelvis_local=frame.gated_pelvis_local,
                )

        # Graceful fallback when upstream temporal_stabilizer is unavailable
        v_out = self._vertex_one_euro.step(verts, ts, min_cutoff=1.0, beta=4.0, d_cutoff=1.0)
        c_out = (
            self._cam_one_euro.step(cam_t, ts, min_cutoff=1.0, beta=4.0, d_cutoff=1.0)
            if cam_t is not None else None
        )
        p_out = (
            self._pelvis_one_euro.step(pelvis_local, ts, min_cutoff=1.0, beta=4.0, d_cutoff=1.0)
            if pelvis_local is not None else None
        )
        return MeshFrame(
            vertices=np.ascontiguousarray(v_out, dtype=np.float32),
            faces=faces,
            model_kind=frame.model_kind,
            source=frame.source,
            captured_mono_ns=frame.captured_mono_ns,
            cam_t=None if c_out is None else np.ascontiguousarray(c_out, dtype=np.float32),
            vertices_in_camera_world=frame.vertices_in_camera_world,
            filter_mode="visual_gate",
            visual_gates=frame.visual_gates,
            bbox=frame.bbox,
            keypoints_2d=frame.keypoints_2d,
            pelvis_local=None if p_out is None else np.ascontiguousarray(p_out, dtype=np.float32),
            gated_pelvis_local=frame.gated_pelvis_local,
        )


def format_mesh_filter_toggle(available: bool, active: bool, mode: str) -> tuple[str, str]:
    """Return (button_text, tooltip) for the viewport raw-vs-filtered mesh toggle."""
    if not available:
        return (
            "网格：原始预测",
            "当前下游视觉姿态滤波为“原始姿态”；在右侧“视觉观测 → 视觉姿态滤波”开启 One Euro 或视觉门控 v2 后，可在此一键切换网格原始预测态与滤波态。",
        )
    if active:
        label = "网格：门控滤波" if mode == "visual_gate" else "网格：One Euro"
        return (
            label,
            "当前 3D 网格显示下游滤波后状态；点击切换为视觉模型预测原始状态（实时对照防抖效果）。",
        )
    active_name = "视觉门控 v2" if mode == "visual_gate" else "One Euro"
    return (
        "网格：原始预测",
        f"当前 3D 网格显示视觉模型原始预测状态；点击切换为 {active_name} 滤波状态。",
    )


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


def _stage_pelvis_point(
    frame: MeshFrame,
    staged: np.ndarray,
    cam_offset: np.ndarray | None,
) -> np.ndarray:
    """Return pelvis anchor in stage coords (+X front, +Y left, +Z up).

    Prefers explicit pelvis_local from the 127-joint skeleton; falls back to the
    coordinate-wise median (dominated by torso vertices, robust to limb reach)
    instead of AABB midpoint so extending arms never pushes the torso back/forth.
    """
    if frame.pelvis_local is not None:
        p = np.asarray(frame.pelvis_local, dtype=np.float32).reshape(3)
        if np.isfinite(p).all():
            p_cam = p + cam_offset if cam_offset is not None else p
            return np.array([-p_cam[2], p_cam[0], -p_cam[1]], dtype=np.float32)
    return np.median(staged, axis=0).astype(np.float32)


def camera_vertices_to_stage(
    frame: MeshFrame,
    *,
    grounded: bool = True,
    y_offset: float = 0.0,
    anchor: np.ndarray | None = None,
    floor_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV camera vertices into WT901 stage axes (+X front, +Y left, +Z up).

    The rotation M = [[0, 0, -1], [1, 0, 0], [0, -1, 0]] has det(M) = +1 so
    triangle winding and outward normals are preserved without mirroring.
    In grounded mode, X/Y anchor to the pelvis (or robust torso median) and Z
    uses a latched pelvis-to-floor height envelope so limb reach / leg lift
    never causes apparent camera zooming or torso drift.
    Returns (staged_vertices_float32, anchor_used_float32).
    """
    vertices, _ = validate_mesh_frame(frame)
    v_cam = vertices
    cam_offset = None
    if not grounded and frame.cam_t is not None and not frame.vertices_in_camera_world:
        cam_t = np.asarray(frame.cam_t, dtype=np.float32).reshape(3)
        if np.isfinite(cam_t).all():
            v_cam = vertices + cam_t
            cam_offset = cam_t

    staged = np.empty_like(v_cam, dtype=np.float32)
    staged[:, 0] = -v_cam[:, 2]
    staged[:, 1] = v_cam[:, 0]
    staged[:, 2] = -v_cam[:, 1]

    pelvis_stage = _stage_pelvis_point(frame, staged, cam_offset)
    min_z = float(staged[:, 2].min())
    pelvis_to_foot = float(pelvis_stage[2]) - min_z
    if grounded and floor_height is not None:
        used_floor_height = max(float(floor_height), pelvis_to_foot)
        anchor_z = float(pelvis_stage[2]) - used_floor_height
    else:
        anchor_z = min_z
    current_anchor = np.array([float(pelvis_stage[0]), float(pelvis_stage[1]), anchor_z], dtype=np.float32)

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
        self._source: str | None = None
        self._model_kind: str = "mhr"
        self.material_mode: str = "solid"
        self.grounded: bool = True
        self.y_offset: float = 0.0
        self.visible: bool = False
        self._anchor: np.ndarray | None = None
        self._floor_height: float | None = None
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
        self._floor_height = None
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
            self._floor_height = None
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
        verts, faces = validate_mesh_frame(frame)
        # Topology signature: (faces.shape, cheap checksum on first/last indices)
        sig = (
            faces.shape,
            int(faces[0, 0]) + int(faces[-1, -1]) * 31 + len(verts) * 997,
        )
        if self._topology_sig != sig or self._source != frame.source:
            self._floor_height = None
            self._anchor = None
            self._source = frame.source

        staged, used_anchor = camera_vertices_to_stage(
            frame,
            grounded=self.grounded,
            y_offset=self.y_offset,
            anchor=None if self.grounded else self._anchor,
            floor_height=self._floor_height if self.grounded else None,
        )
        if self.grounded:
            pelvis_z_stage = None
            if frame.pelvis_local is not None:
                p = np.asarray(frame.pelvis_local, dtype=np.float32).reshape(3)
                if np.isfinite(p).all():
                    pelvis_z_stage = -float(p[1]) - float(used_anchor[2]) + float(STUDIO_FLOOR_Z)
            if pelvis_z_stage is None:
                pelvis_z_stage = float(np.median(staged[:, 2]))
            latched_height = pelvis_z_stage - float(STUDIO_FLOOR_Z)
            if self._floor_height is None or latched_height > self._floor_height:
                self._floor_height = latched_height
        elif self._anchor is None:
            self._anchor = used_anchor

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

        self.filter_toggle_button = QtWidgets.QPushButton("网格：原始预测")
        self.filter_toggle_button.setCheckable(True)
        set_widget_role(self.filter_toggle_button, "hudChip")
        self.filter_toggle_button.toggled.connect(self._on_filter_toggled)
        hud_layout.addWidget(self.filter_toggle_button)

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

    def _on_filter_toggled(self, checked: bool) -> None:
        if hasattr(self.owner, "set_mesh_filter_display"):
            self.owner.set_mesh_filter_display(checked)

    def sync_filter_toggle(self, available: bool, active: bool, mode: str) -> None:
        text, tip = format_mesh_filter_toggle(available, active, mode)
        with QtCore.QSignalBlocker(self.filter_toggle_button):
            self.filter_toggle_button.setEnabled(bool(available))
            self.filter_toggle_button.setChecked(bool(available and active))
            self.filter_toggle_button.setText(text)
            self.filter_toggle_button.setToolTip(tip)

    def consume_frame(self, frame: MeshFrame) -> None:
        try:
            self.stage_actor.update_frame(frame, render=self.isVisible())
        except ValueError as exc:
            self.status_label.setText(f"网格帧无效：{exc}")
            return
        src = MODEL_SOURCES.get(frame.source, frame.source.upper())
        kind = MODEL_KIND_LABELS.get(frame.model_kind, frame.model_kind.upper())
        state = MESH_FILTER_STATE_LABELS.get(frame.filter_mode, "原始预测")
        mode = "相机位移" if not self.stage_actor.grounded else "原地贴地"
        self.status_label.setText(
            f"{src} · {kind} · {state} · {len(frame.vertices):,} 顶点 / {len(frame.faces):,} 面 · "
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
