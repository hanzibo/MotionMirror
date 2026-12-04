#!/usr/bin/env python3
"""Simplify the 15 rigid STL body meshes with volume-preserving QEM decimation.

Preserves local joint-pivot origins (0, 0, 0), orientation, and millimetre scale
while enforcing strict per-part surface-deviation and bounding-box drift gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pyvista as pv
import vtk

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from optusbproj_ubuntu.skeleton import PARTS  # noqa: E402

DEFAULT_MODEL_DIR = PROJECT_DIR / "assets" / "models"

# Per-part triangle budget (~15k total across all 15 parts; -91.8% vs 183.6k).
PART_TRIANGLE_BUDGETS: dict[str, int] = {
    "pelvis": 800,
    "torso": 1600,
    "head": 1400,
    "left_upper_arm": 800,
    "left_forearm": 700,
    "left_hand": 1600,
    "right_upper_arm": 800,
    "right_forearm": 700,
    "right_hand": 1600,
    "left_thigh": 800,
    "left_calf": 800,
    "left_foot": 900,
    "right_thigh": 800,
    "right_calf": 800,
    "right_foot": 900,
}

MAX_ALLOWED_P95_MM = 1.2
MAX_ALLOWED_BBOX_DRIFT_MM = 1.5


def surface_deviation_mm(source_points: np.ndarray, target_mesh: pv.PolyData, sample_size: int = 2000) -> tuple[float, float]:
    """Compute (p95_mm, max_mm) point-to-surface distance from original vertices to simplified mesh."""
    rng = np.random.default_rng(42)
    count = min(sample_size, len(source_points))
    indices = rng.choice(len(source_points), size=count, replace=False) if count < len(source_points) else np.arange(len(source_points))

    locator = vtk.vtkCellLocator()
    locator.SetDataSet(target_mesh)
    locator.BuildLocator()
    closest = [0.0, 0.0, 0.0]
    cell_id = vtk.reference(0)
    sub_id = vtk.reference(0)
    dist2 = vtk.reference(0.0)

    dists = np.empty(count, dtype=np.float64)
    for idx, pt in enumerate(source_points[indices]):
        locator.FindClosestPoint(pt, closest, cell_id, sub_id, dist2)
        dists[idx] = np.sqrt(max(0.0, float(dist2)))
    return float(np.percentile(dists, 95)), float(np.max(dists))


def simplify_mesh(mesh: pv.PolyData, target_triangles: int) -> pv.PolyData:
    """Run volume-preserving QEM decimation without altering local origin or units."""
    cleaned = mesh.triangulate().clean()
    if cleaned.n_cells <= target_triangles:
        return cleaned
    reduction = max(0.0, min(0.97, 1.0 - target_triangles / float(cleaned.n_cells)))
    decimated = cleaned.decimate(reduction, volume_preservation=True).triangulate().clean()
    if decimated.n_cells == 0 or decimated.n_points == 0:
        raise ValueError("简化结果为空网格")
    if not np.isfinite(decimated.points).all():
        raise ValueError("简化网格包含非有限顶点")
    return decimated


def process_models(model_dir: Path, *, dry_run: bool = False) -> dict:
    """Simplify all 15 STL models in model_dir with geometric quality verification."""
    orig_bytes_total = 0
    new_bytes_total = 0
    orig_cells_total = 0
    new_cells_total = 0
    orig_pts_total = 0
    new_pts_total = 0
    rows = []

    t_orig_load0 = time.perf_counter()
    originals = {part.key: pv.read(model_dir / part.mesh) for part in PARTS}
    orig_load_ms = (time.perf_counter() - t_orig_load0) * 1000.0

    staged: list[tuple[Path, pv.PolyData]] = []
    for part in PARTS:
        path = model_dir / part.mesh
        orig = originals[part.key]
        orig_clean = orig.triangulate().clean()
        budget = PART_TRIANGLE_BUDGETS[part.key]
        simplified = simplify_mesh(orig, budget)

        p95_mm, max_mm = surface_deviation_mm(np.asarray(orig_clean.points), simplified)
        bbox_drift_mm = float(np.max(np.abs(np.asarray(simplified.bounds) - np.asarray(orig_clean.bounds))))
        if p95_mm > MAX_ALLOWED_P95_MM:
            raise ValueError(f"{part.key}: P95 表面偏差 {p95_mm:.2f} mm 超过上限 {MAX_ALLOWED_P95_MM} mm")
        if bbox_drift_mm > MAX_ALLOWED_BBOX_DRIFT_MM:
            raise ValueError(f"{part.key}: 包围盒漂移 {bbox_drift_mm:.2f} mm 超过上限 {MAX_ALLOWED_BBOX_DRIFT_MM} mm")

        orig_size = path.stat().st_size
        with tempfile.NamedTemporaryFile(suffix=".stl", delete=True) as tmp:
            simplified.save(tmp.name, binary=True)
            new_size = Path(tmp.name).stat().st_size

        orig_bytes_total += orig_size
        new_bytes_total += new_size
        orig_cells_total += orig.n_cells
        new_cells_total += simplified.n_cells
        orig_pts_total += orig.n_points
        new_pts_total += simplified.n_points
        staged.append((path, simplified))
        rows.append(
            dict(
                key=part.key,
                mesh=part.mesh,
                orig_cells=orig.n_cells,
                new_cells=simplified.n_cells,
                orig_pts=orig.n_points,
                new_pts=simplified.n_points,
                orig_kb=orig_size / 1024.0,
                new_kb=new_size / 1024.0,
                p95_mm=p95_mm,
                max_mm=max_mm,
                bbox_drift_mm=bbox_drift_mm,
            )
        )

    new_load_ms = None
    if not dry_run:
        for path, simplified in staged:
            tmp_path = path.with_suffix(".tmp.stl")
            simplified.save(str(tmp_path), binary=True)
            tmp_path.replace(path)
        t_new_load0 = time.perf_counter()
        for part in PARTS:
            pv.read(model_dir / part.mesh)
        new_load_ms = (time.perf_counter() - t_new_load0) * 1000.0

    return dict(
        rows=rows,
        orig_bytes=orig_bytes_total,
        new_bytes=new_bytes_total,
        orig_cells=orig_cells_total,
        new_cells=new_cells_total,
        orig_pts=orig_pts_total,
        new_pts=new_pts_total,
        orig_load_ms=orig_load_ms,
        new_load_ms=new_load_ms,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Simplify WT901 STL human body models with QEM.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Measure metrics without overwriting STL files")
    args = parser.parse_args()

    summary = process_models(args.model_dir, dry_run=args.dry_run)
    print(f"{'part':16s} {'cells':>14s} {'KB':>13s} {'p95_mm':>7s} {'max_mm':>7s} {'bbox_mm':>8s}")
    for r in summary["rows"]:
        print(
            f"{r['key']:16s} {r['orig_cells']:6d}->{r['new_cells']:5d}  "
            f"{r['orig_kb']:6.1f}->{r['new_kb']:5.1f} "
            f"{r['p95_mm']:7.2f} {r['max_mm']:7.2f} {r['bbox_drift_mm']:8.2f}"
        )
    cell_drop = 100.0 * (1.0 - summary["new_cells"] / summary["orig_cells"])
    size_drop = 100.0 * (1.0 - summary["new_bytes"] / summary["orig_bytes"])
    print(
        f"\nTOTAL: cells {summary['orig_cells']:,} -> {summary['new_cells']:,} (-{cell_drop:.1f}%) | "
        f"pts {summary['orig_pts']:,} -> {summary['new_pts']:,} | "
        f"size {summary['orig_bytes']/1024/1024:.2f} MB -> {summary['new_bytes']/1024/1024:.2f} MB (-{size_drop:.1f}%)"
    )
    if summary["new_load_ms"] is not None:
        print(f"Load 15 STL files: {summary['orig_load_ms']:.1f} ms -> {summary['new_load_ms']:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
