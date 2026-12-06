#!/usr/bin/env python3
"""Generate publication-ready English figures (PNG + SVG) and Markdown/LaTeX tables."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COND_META = {
    "imu_only": ("IMU-only", "#ef4444", "o", "--"),
    "rgbd_only": ("RGB-D-only", "#f59e0b", "s", ":"),
    "ungated_fusion": ("Ungated Fusion", "#8b5cf6", "^", "-."),
    "gated_fusion": ("Gated Fusion (±30°)", "#10b981", "D", "-"),
    "gated_fusion_unlimited": ("Gated Fusion (Unlimited)", "#0ea5e9", "P", "-"),
    "ablation_no_visual_quality": ("No Visual-Quality Gate", "#ec4899", "v", "--"),
    "ablation_no_observability": ("No Observability Gate", "#06b6d4", "<", "--"),
    "ablation_no_consistency": ("No Consistency Gate", "#6366f1", ">", "--"),
}


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_checkpoint_drift(summary: dict, out_dir: Path) -> None:
    """Fig 1: Periodic checkpoint (0..5 min) pooled segment-direction & heading error."""
    conds = summary.get("conditions", {})
    main_keys = [
        k
        for k in ("imu_only", "rgbd_only", "ungated_fusion", "gated_fusion", "gated_fusion_unlimited")
        if k in conds
    ]
    if not main_keys or not conds[main_keys[0]].get("pooled_checkpoints"):
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
    for key in main_keys:
        label, color, marker, ls = COND_META[key]
        cps = conds[key]["pooled_checkpoints"]
        xs = [c["mid_time_s"] / 60.0 for c in cps]
        y_dir = [c["pooled_dir_error_median_deg"] for c in cps]
        y_head = [c["pooled_heading_abs_median_deg"] for c in cps]

        pts_d = [(x, y) for x, y in zip(xs, y_dir) if y is not None]
        if pts_d:
            axes[0].plot(
                [p[0] for p in pts_d],
                [p[1] for p in pts_d],
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=6.5,
            )
        pts_h = [(x, y) for x, y in zip(xs, y_head) if y is not None]
        if pts_h:
            axes[1].plot(
                [p[0] for p in pts_h],
                [p[1] for p in pts_h],
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=6.5,
            )

    axes[0].set_title("Segment-Direction Error at Periodic Checkpoints")
    axes[0].set_xlabel("Elapsed Time (min)")
    axes[0].set_ylabel("Median Angular Error (deg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)

    axes[1].set_title("Absolute Heading Drift About Gravity at Checkpoints")
    axes[1].set_xlabel("Elapsed Time (min)")
    axes[1].set_ylabel("Median |Heading Error| (deg)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_checkpoint_drift")


def plot_condition_bars(summary: dict, out_dir: Path) -> None:
    """Fig 2: Pooled error comparison across the 4 main conditions (and ablations if present)."""
    conds = summary.get("conditions", {})
    keys = [
        k
        for k in ("imu_only", "rgbd_only", "ungated_fusion", "gated_fusion", "gated_fusion_unlimited")
        if k in conds
    ]
    if not keys:
        return

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(keys))
    width = 0.35
    cp_vals = [
        (conds[k]["pooled_post_cp0_checkpoint_dir_error"]["median_deg"] or 0.0) for k in keys
    ]
    cont_vals = [
        (conds[k]["pooled_continuous_dir_error"]["median_deg"] or 0.0) for k in keys
    ]
    colors = [COND_META[k][1] for k in keys]
    labels = [COND_META[k][0] for k in keys]

    b1 = ax.bar(x - width / 2, cp_vals, width, label="Checkpoints (CP1–CP5)", color=colors, alpha=0.9)
    b2 = ax.bar(
        x + width / 2,
        cont_vals,
        width,
        label="All Valid Reference Frames",
        color=colors,
        alpha=0.45,
        edgecolor="#1f2937",
        hatch="//",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}°", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylabel("Median Segment-Direction Error (deg)")
    ax.set_title("Condition Comparison Against Independent AprilTag Reference")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_condition_comparison")

    # Optional ablation chart
    ab_keys = [
        k
        for k in (
            "gated_fusion",
            "gated_fusion_unlimited",
            "ablation_no_visual_quality",
            "ablation_no_observability",
            "ablation_no_consistency",
            "ungated_fusion",
        )
        if k in conds
    ]
    if len(ab_keys) >= 4:
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        ax_x = np.arange(len(ab_keys))
        vals = [
            (
                conds[k]["pooled_post_cp0_checkpoint_dir_error"]["median_deg"]
                if conds[k]["pooled_post_cp0_checkpoint_dir_error"]["median_deg"] is not None
                else (conds[k]["pooled_continuous_dir_error"]["median_deg"] or 0.0)
            )
            for k in ab_keys
        ]
        bars = ax.bar(ax_x, vals, color=[COND_META[k][1] for k in ab_keys], alpha=0.88)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}°", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(ax_x)
        ax.set_xticklabels([COND_META[k][0] for k in ab_keys], rotation=15, ha="right")
        ax.set_ylabel("Median Segment-Direction Error (deg)")
        ax.set_title("Reliability-Gate Ablation Study")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        _save_fig(fig, out_dir, "fig4_ablation_summary")


def plot_gate_rejections(summary: dict, timeline_path: Path | None, out_dir: Path) -> None:
    """Fig 3: Gated fusion heading-offset trajectory + rejection reason breakdown."""
    gated = summary.get("conditions", {}).get("gated_fusion")
    if not gated:
        return

    gate_counts = Counter()
    for part_data in gated.get("parts", {}).values():
        gate_counts.update(part_data.get("gates", {}))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    # Panel A: Offset trajectory from eval_timeline.jsonl if present
    if timeline_path and timeline_path.is_file():
        by_part: dict[str, tuple[list[float], list[float]]] = {}
        with timeline_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("condition") != "gated_fusion":
                    continue
                xs, ys = by_part.setdefault(r["part"], ([], []))
                xs.append(float(r["time_s"]) / 60.0)
                ys.append(float(r["offset_deg"]))
        for part, (xs, ys) in sorted(by_part.items()):
            axes[0].plot(xs, ys, label=part.replace("_", " "), linewidth=1.6)
        intervals = summary.get("intervals") or {}
        for occ in intervals.get("occlusion", []):
            axes[0].axvspan(occ["start_s"] / 60.0, occ["end_s"] / 60.0, color="#ef4444", alpha=0.12)
        for nv in intervals.get("near_vertical", []):
            axes[0].axvspan(nv["start_s"] / 60.0, nv["end_s"] / 60.0, color="#3b82f6", alpha=0.10)
        axes[0].set_title("Gated Fusion Cumulative Heading Offset")
        axes[0].set_xlabel("Elapsed Time (min)")
        axes[0].set_ylabel("Heading Correction Offset (deg)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8.5)
    else:
        axes[0].text(0.5, 0.5, "Timeline file unavailable", ha="center", va="center")

    # Panel B: Gate reason breakdown
    top_reasons = gate_counts.most_common(10)
    if top_reasons:
        names = [r[0].replace("_", " ") for r in reversed(top_reasons)]
        counts = [r[1] for r in reversed(top_reasons)]
        axes[1].barh(names, counts, color="#3b82f6", alpha=0.85)
        axes[1].set_title("Gated Fusion Observation Outcomes (All 4 Segments)")
        axes[1].set_xlabel("Observation Count")
        axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_gate_rejections_and_timeline")


def write_summary_tables(summary: dict, out_dir: Path) -> None:
    """Write ready-to-paste Markdown & LaTeX summary tables for the English report."""
    conds = summary.get("conditions", {})
    rows = []
    for key, cdata in conds.items():
        label = COND_META.get(key, (key,))[0]
        cp_d = cdata["pooled_post_cp0_checkpoint_dir_error"]
        cp_h = cdata["pooled_post_cp0_checkpoint_heading_error"]
        cont_d = cdata["pooled_continuous_dir_error"]
        covs = [p["tag_coverage"] for p in cdata["parts"].values()]
        rgbd_covs = [p["rgbd_valid_coverage"] for p in cdata["parts"].values()]
        fmt = lambda v: "--" if v is None else f"{v:.2f}"
        rows.append(
            (
                label,
                fmt(cp_d.get("median_deg")),
                fmt(cp_d.get("p90_deg")),
                fmt(cp_h.get("median_deg")),
                fmt(cont_d.get("median_deg")),
                f"{100 * np.mean(rgbd_covs):.1f}%" if rgbd_covs else "--",
                f"{100 * np.mean(covs):.1f}%" if covs else "--",
            )
        )

    md_lines = [
        "# Evaluation Summary Tables",
        "",
        "| Condition | CP Dir Median (deg) | CP Dir P90 (deg) | CP |Heading| Median (deg) | All Valid Dir Median (deg) | RGB-D Valid (%) | AprilTag Valid (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    (out_dir / "summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison of upper-limb pose estimation conditions against independent AprilTag reference.}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Condition & CP Dir Med ($^\circ$) & CP Dir P90 ($^\circ$) & CP $|\Delta\psi|$ ($^\circ$) & All Dir Med ($^\circ$) & RGB-D (\%) & Tag (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        safe = [c.replace("%", r"\%") for c in r]
        tex_lines.append(" & ".join(safe) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out_dir / "summary_tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def generate_report_assets(summary_json: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    timeline = Path(summary_json).with_name("eval_timeline.jsonl")
    plot_checkpoint_drift(summary, out_dir)
    plot_condition_bars(summary, out_dir)
    plot_gate_rejections(summary, timeline if timeline.is_file() else None, out_dir)
    write_summary_tables(summary, out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="生成论文图表 (PNG/SVG) 与 Markdown/LaTeX 汇总表")
    parser.add_argument("summary_json", type=Path, help="offline_eval.py 生成的 eval_summary.json")
    parser.add_argument("--output", type=Path, default=None, help="输出图表目录")
    args = parser.parse_args()
    out = args.output or (args.summary_json.parent / "figures")
    generate_report_assets(args.summary_json, out)
    print(f"已生成图表与表格：{out.resolve()}")


if __name__ == "__main__":
    main()
