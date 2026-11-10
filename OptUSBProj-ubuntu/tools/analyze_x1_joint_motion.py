#!/usr/bin/env python3
"""Compare all 12 joint trajectories. Direction changes are not necessarily errors."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def turning_points(values, threshold=2.):
    """Hysteresis extrema: accept a reversal after threshold degrees of return.

    Constant/monotone paths have no reversals. Final unconfirmed extrema are
    excluded. This measures trajectory shape, not correctness of human motion.
    """
    if len(values) < 2:
        return []
    low = high = float(values[0]); low_i = high_i = 0
    direction = 0; turns = []
    for i, value in enumerate(values):
        if direction == 0:
            if value < low: low, low_i = value, i
            if value > high: high, high_i = value, i
            if value-low >= threshold:
                direction = 1; high, high_i = value, i
            elif high-value >= threshold:
                direction = -1; low, low_i = value, i
        elif direction == 1:
            if value > high: high, high_i = value, i
            elif high-value >= threshold:
                turns.append(high_i); direction = -1; low, low_i = value, i
        else:
            if value < low: low, low_i = value, i
            elif value-low >= threshold:
                turns.append(low_i); direction = 1; high, high_i = value, i
    return turns


def analyze(directory, threshold=2.):
    rows = list(csv.DictReader((directory/'trajectories.csv').open()))
    results = []
    for mode in dict.fromkeys(row['mode'] for row in rows):
        for side in ('left', 'right'):
            selected = [r for r in rows if r['mode'] == mode and r['side'] == side]
            t = np.array([float(r['elapsed_s']) for r in selected])
            dt = np.diff(t)
            if np.any(dt <= 0):
                raise ValueError('Non-increasing replay time')
            for axis in range(1, 7):
                q = np.array([float(r[f'q{axis}_deg']) for r in selected])
                v = np.diff(q)/dt
                a = np.diff(v)/((dt[1:]+dt[:-1])/2)
                turns = turning_points(q, threshold)
                results.append(dict(mode=mode, side=side,
                    joint=axis if side == 'left' else axis+50,
                    travel_deg=float(np.abs(np.diff(q)).sum()),
                    reversals=len(turns), turn_times_s=t[turns].tolist(),
                    speed_p95_deg_s=float(np.percentile(np.abs(v),95)) if len(v) else 0.,
                    acceleration_p95_deg_s2=float(np.percentile(np.abs(a),95)) if len(a) else 0.))
    (directory/'joint_motion.json').write_text(json.dumps(dict(
        threshold_deg=threshold, caveat='Reversals include intended human movement; not an error count',
        joints=results), indent=2)+'\n')
    lines = ['# 全 12 轴离线运动检查', '',
             f'方向反转采用 {threshold:g}° 滞回阈值。反转包含真实动作，不能直接认定为异常。', '',
             '| 关节 | 方案 | 总角行程° | 换向次数 | 速度P95 °/s | 加速度P95 °/s² |',
             '|---|---|---:|---:|---:|---:|']
    for joint in list(range(1,7))+list(range(51,57)):
        for r in results:
            if r['joint'] == joint:
                lines.append(f"| {joint} | {r['mode']} | {r['travel_deg']:.1f} | {r['reversals']} | {r['speed_p95_deg_s']:.1f} | {r['acceleration_p95_deg_s2']:.1f} |")
    (directory/'joint_motion.md').write_text('\n'.join(lines)+'\n')
    return results, rows


def plot(directory, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(6, 2, figsize=(15,17), sharex=True, layout='constrained')
    for col, side in enumerate(('left','right')):
        for mode in dict.fromkeys(r['mode'] for r in rows):
            selected = [r for r in rows if r['side']==side and r['mode']==mode]
            t = [float(r['elapsed_s']) for r in selected]
            for axis in range(1,7):
                ax = axes[axis-1,col]
                ax.plot(t,[float(r[f'q{axis}_deg']) for r in selected],label=mode,linewidth=.8,alpha=.8)
                ax.set_title(f'{side} joint {axis if side=="left" else axis+50}')
                ax.set_ylabel('deg');ax.grid(alpha=.2)
        for ax in axes[:,col]:
            if abs(ax.get_ylim()[1]-ax.get_ylim()[0]) < .001:
                ax.set_ylim(-.01, .01)
        axes[0,col].legend(fontsize=8)
        axes[-1,col].set_xlabel('Elapsed (s)')
    fig.suptitle('All joints: offline alternatives on identical recorded elbow/wrist targets')
    fig.savefig(directory/'all-joints.png',dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--threshold',type=float,default=2.)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error('threshold must be finite and positive')
    results,rows=analyze(args.directory,args.threshold)
    if args.plot: plot(args.directory,rows)
    print(args.directory/'joint_motion.md')
