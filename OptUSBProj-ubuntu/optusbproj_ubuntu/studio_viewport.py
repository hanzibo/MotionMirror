"""Shared 3D studio viewport palette, material presets, and floor reference grid."""

from __future__ import annotations

import weakref

import numpy as np
import pyvista as pv

from .ui_theme import current_theme_scheme, register_theme_listener

STUDIO_BG_BOTTOM = "#12151B"
STUDIO_BG_TOP = "#1C2331"
STUDIO_FLOOR_Z = -0.90

VIEWPORT_THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg_bottom": "#12151B",
        "bg_top": "#1C2331",
        "minor_grid": "#1F2735",
        "major_cross": "#31425B",
    },
    "light": {
        "bg_bottom": "#DCE4EE",
        "bg_top": "#F4F7FB",
        "minor_grid": "#C2CDD9",
        "major_cross": "#94A3B8",
    },
}

# Low-fatigue studio anatomical palette keyed by skeleton Part.key.
# Preserves clear torso/limb/extremity separation on both dark and light stages.
STUDIO_PART_COLORS: dict[str, str] = {
    "pelvis": "#475569",
    "torso": "#52637A",
    "head": "#7C8FA6",
    "left_upper_arm": "#3B82A6",
    "left_forearm": "#56B4D3",
    "left_hand": "#7BBAD8",
    "right_upper_arm": "#3B82A6",
    "right_forearm": "#56B4D3",
    "right_hand": "#7BBAD8",
    "left_thigh": "#3F7D6E",
    "left_calf": "#32685B",
    "left_foot": "#B89B5E",
    "right_thigh": "#3F7D6E",
    "right_calf": "#32685B",
    "right_foot": "#B89B5E",
}

STUDIO_MESH_KWARGS: dict[str, object] = {
    "smooth_shading": False,
    "show_edges": False,
    "specular": 0.14,
    "specular_power": 18.0,
    "ambient": 0.22,
    "diffuse": 0.76,
}


def part_color(part) -> str:
    """Return the studio-tuned color for a skeleton Part, with safe fallback."""
    key = getattr(part, "key", None)
    return STUDIO_PART_COLORS.get(key, getattr(part, "color", "#7C8FA6"))


def _hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def build_floor_grid(
    *,
    extent: float = 1.2,
    step: float = 0.30,
    z: float = STUDIO_FLOOR_Z,
) -> tuple[pv.PolyData, pv.PolyData]:
    """Build lightweight non-pickable studio floor grid + center crosshair meshes."""
    coords = np.round(np.arange(-extent, extent + step * 0.5, step), 6)

    def _segments(
        pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]]
    ) -> pv.PolyData:
        points = []
        lines = []
        for idx, (a, b) in enumerate(pairs):
            points.append(a)
            points.append(b)
            lines.append([2, 2 * idx, 2 * idx + 1])
        mesh = pv.PolyData(np.asarray(points, dtype=float))
        mesh.lines = np.hstack(lines)
        return mesh

    minor_pairs = []
    for c in coords:
        if abs(c) < 1e-6:
            continue
        minor_pairs.append(((-extent, float(c), z), (extent, float(c), z)))
        minor_pairs.append(((float(c), -extent, z), (float(c), extent, z)))

    major_pairs = [
        ((-extent, 0.0, z + 0.0005), (extent, 0.0, z + 0.0005)),
        ((0.0, -extent, z + 0.0005), (0.0, extent, z + 0.0005)),
    ]
    return _segments(minor_pairs), _segments(major_pairs)


def _apply_plotter_theme(
    plotter,
    scheme: str,
    minor_actor=None,
    major_actor=None,
    *,
    rerender: bool = False,
) -> None:
    tokens = VIEWPORT_THEMES.get(scheme, VIEWPORT_THEMES["dark"])
    plotter.set_background(tokens["bg_bottom"], top=tokens["bg_top"])
    if minor_actor is not None and hasattr(minor_actor, "GetProperty"):
        minor_actor.GetProperty().SetColor(*_hex_to_rgb_unit(tokens["minor_grid"]))
    if major_actor is not None and hasattr(major_actor, "GetProperty"):
        major_actor.GetProperty().SetColor(*_hex_to_rgb_unit(tokens["major_cross"]))
    if rerender:
        try:
            plotter.render()
        except Exception:
            pass


def style_studio_plotter(
    plotter,
    *,
    add_floor: bool = True,
    floor_z: float = STUDIO_FLOOR_Z,
    floor_extent: float = 1.2,
    show_axes: bool = True,
) -> None:
    """Apply theme-aware gradient backdrop, opaque floor grid, and live theme sync."""
    scheme = current_theme_scheme()
    tokens = VIEWPORT_THEMES.get(scheme, VIEWPORT_THEMES["dark"])
    plotter.set_background(tokens["bg_bottom"], top=tokens["bg_top"])

    minor_actor = None
    major_actor = None
    if add_floor:
        minor_grid, major_cross = build_floor_grid(extent=floor_extent, z=floor_z)
        # Keep floor lines fully opaque (pre-blended colors) so VTK skips
        # translucent alpha-sorting passes during interactive mouse drags.
        minor_actor = plotter.add_mesh(
            minor_grid,
            color=tokens["minor_grid"],
            line_width=1.0,
            opacity=1.0,
            lighting=False,
            pickable=False,
            reset_camera=False,
        )
        major_actor = plotter.add_mesh(
            major_cross,
            color=tokens["major_cross"],
            line_width=1.4,
            opacity=1.0,
            lighting=False,
            pickable=False,
            reset_camera=False,
        )
        for actor in (minor_actor, major_actor):
            if hasattr(actor, "SetUseBounds"):
                actor.SetUseBounds(False)

    if show_axes:
        plotter.show_axes()

    plotter_ref = weakref.ref(plotter)
    minor_ref = weakref.ref(minor_actor) if minor_actor is not None else None
    major_ref = weakref.ref(major_actor) if major_actor is not None else None

    def _on_theme_change(new_scheme: str):
        p = plotter_ref()
        if p is None or getattr(p, "_closed", False):
            return False
        m = minor_ref() if minor_ref is not None else None
        M = major_ref() if major_ref is not None else None
        _apply_plotter_theme(p, new_scheme, m, M, rerender=True)
        return True

    register_theme_listener(_on_theme_change)
