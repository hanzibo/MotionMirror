"""Shared 3D studio viewport palette, material presets, and floor reference grid."""

from __future__ import annotations

import numpy as np
import pyvista as pv

STUDIO_BG_BOTTOM = "#12151B"
STUDIO_BG_TOP = "#1C2331"
STUDIO_FLOOR_Z = -0.90

# Low-fatigue studio anatomical palette keyed by skeleton Part.key.
# Preserves clear torso/limb/extremity separation without harsh primary glare.
STUDIO_PART_COLORS: dict[str, str] = {
    "pelvis": "#475569",
    "torso": "#52637A",
    "head": "#7C8FA6",
    "left_upper_arm": "#3B82A6",
    "left_forearm": "#56B4D3",
    "left_hand": "#A7D8EE",
    "right_upper_arm": "#3B82A6",
    "right_forearm": "#56B4D3",
    "right_hand": "#A7D8EE",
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


def build_floor_grid(
    *,
    extent: float = 1.2,
    step: float = 0.30,
    z: float = STUDIO_FLOOR_Z,
) -> tuple[pv.PolyData, pv.PolyData]:
    """Build lightweight non-pickable studio floor grid + center crosshair meshes."""
    coords = np.round(np.arange(-extent, extent + step * 0.5, step), 6)

    def _segments(pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]]) -> pv.PolyData:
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


def style_studio_plotter(
    plotter,
    *,
    add_floor: bool = True,
    floor_z: float = STUDIO_FLOOR_Z,
    floor_extent: float = 1.2,
    show_axes: bool = True,
) -> None:
    """Apply studio gradient backdrop, grounded floor grid, and crisp axes."""
    plotter.set_background(STUDIO_BG_BOTTOM, top=STUDIO_BG_TOP)
    if add_floor:
        minor_grid, major_cross = build_floor_grid(extent=floor_extent, z=floor_z)
        # Keep floor lines fully opaque (pre-blended dark slate) so VTK skips
        # translucent alpha-sorting passes during interactive mouse drags.
        minor_actor = plotter.add_mesh(
            minor_grid,
            color="#1F2735",
            line_width=1.0,
            opacity=1.0,
            lighting=False,
            pickable=False,
            reset_camera=False,
        )
        major_actor = plotter.add_mesh(
            major_cross,
            color="#31425B",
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
