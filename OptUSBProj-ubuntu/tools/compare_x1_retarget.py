#!/usr/bin/env python3
"""Offline X1 position-task ablations. Never imports ROS or opens devices.

Uses recorded mapped targets, not raw SAM inference. Experimental alternatives
are intentionally isolated from live controllers.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares, minimize

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
from optusbproj_ubuntu.x1_kinematics import PoEArmKinematics
from optusbproj_ubuntu.x1_retarget import fit_arm

MODES = ('baseline', 'no_straight', 'weak_zero', 'no_straight_weak_zero', 'elbow_priority')


def experiment(model, elbow, wrist, previous, bend, step, mode):
    """Return candidate, success. Priority corridor is a local, bounded optimum."""
    limits = np.deg2rad([[-110, 110], [-85, 85], [-90, 90],
                        [-125, 125], [-90, 90], [-45, 45]]).T
    lo = np.maximum(limits[0], model.lower_limits)
    hi = np.minimum(limits[1], model.upper_limits)
    previous = np.clip(previous, lo, hi)
    lo, hi = np.maximum(lo, previous-step), np.minimum(hi, previous+step)
    a = .65 * np.clip((45-bend)/35, 0, 1)
    if mode in ('no_straight', 'no_straight_weak_zero', 'elbow_priority'):
        a = 0.
    zero = .008 if mode in ('weak_zero', 'no_straight_weak_zero', 'elbow_priority') else .08

    def residual(q):
        _, e, w = model.points(q)
        return np.r_[5*(w-wrist), 2.5*(e-elbow), .18*(q-previous),
                     zero*q, .5*q[4:], a*q[3]]

    if mode != 'elbow_priority':
        result = least_squares(residual, previous, bounds=(lo-1e-9, hi+1e-9),
                               max_nfev=50, ftol=1e-5, xtol=1e-5, gtol=1e-5)
        return np.clip(result.x, lo, hi), bool(result.success)

    # Elbow origin depends only on axes 1..3. First find its best local reach.
    def elbow_residual(first):
        q = previous.copy(); q[:3] = first
        return model.points(q)[1] - elbow
    stage = least_squares(elbow_residual, previous[:3],
                          bounds=(lo[:3]-1e-9, hi[:3]+1e-9), max_nfev=50,
                          ftol=1e-8, xtol=1e-8, gtol=1e-8)
    initial = previous.copy(); initial[:3] = np.clip(stage.x, lo[:3], hi[:3])
    radius = np.linalg.norm(model.points(initial)[1]-elbow) + .002
    def corridor(q):
        return (radius**2 - np.sum((model.points(q)[1]-elbow)**2))*1e6
    result = minimize(lambda q: float(residual(q) @ residual(q)), initial,
                      method='SLSQP', bounds=list(zip(lo, hi)),
                      constraints=[{'type': 'ineq', 'fun': corridor}],
                      options={'maxiter': 50, 'ftol': 1e-9})
    candidate = np.clip(result.x, lo, hi)
    if result.success and np.isfinite(candidate).all() and corridor(candidate) >= -1e-3:
        return candidate, bool(stage.success)
    # A failed secondary optimizer must not leak a corridor-violating candidate.
    return previous.copy(), False


def run(session, output, modes=MODES, start=0., end=float('inf'), stride=1):
    if stride != 1:
        raise ValueError('Replay every tick; skipping rows changes the temporal problem')
    manifest = json.loads((session/'manifest.json').read_text())
    if not manifest['solver'].get('straight_prior_enabled', True):
        raise ValueError('This ablation expects the original straight-prior profile')
    if manifest['solver']['task_mode'] != 'mimic':
        raise ValueError('Only mimic position-task recordings are supported')
    if any(manifest.get(s+'_hand', {}).get('enabled') for s in ('left', 'right')):
        raise ValueError('Palm-enabled sessions need orientation target replay; unsupported')
    if any(m not in MODES for m in modes):
        raise ValueError('Unknown experiment mode')
    urdf = Path(manifest['urdf'])
    digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    if digest != manifest['urdf_sha256']:
        raise ValueError('URDF differs from recording')
    rows = list(csv.DictReader((session/'frames.csv').open()))
    selected = [i for i, row in enumerate(rows) if start <= float(row['elapsed_s']) <= end]
    if not selected:
        raise ValueError('No rows in selected range')
    output.mkdir(parents=True, exist_ok=True)
    summary = {'session': str(session.resolve()), 'urdf_sha256': digest,
               'scope': 'offline recorded targets; no ROS, no hardware', 'results': {}}
    records = []
    for mode in modes:
        for side, ids in [('left', range(1, 7)), ('right', range(51, 57))]:
            model = PoEArmKinematics(urdf, side)
            first = selected[0]
            # At a cropped window, use the last logged state as the common start.
            previous = (np.array([float(rows[first-1]['joint_'+str(j)]) for j in ids])
                        if first else np.zeros(6))
            qs, errors, elapsed, failed, differences = [], [], [], 0, []
            for i in selected:
                row = rows[i]; stamp = float(row['elapsed_s'])
                dt = (stamp-float(rows[i-1]['elapsed_s']) if i else
                      manifest['solver']['tick_interval_s'])
                step = np.deg2rad(min(manifest['solver']['max_step_per_tick_deg'],
                                    manifest['solver']['max_joint_speed_deg_s']*dt))
                e, w = [np.array([float(row[f'{side}_target_{point}_{axis}'])
                                    for axis in 'xyz']) for point in ('elbow', 'wrist')]
                bend = float(row[side+'_human_bend_deg'])
                before = time.perf_counter()
                if mode == 'baseline':
                    q, _, _, success = fit_arm(model, e, w, previous,
                                              human_bend_deg=bend, max_step_rad=step)
                else:
                    q, success = experiment(model, e, w, previous, bend, step, mode)
                elapsed.append((time.perf_counter()-before)*1000)
                # Match live position-task acceptance, including progressive catch-up.
                _, re, rw = model.points(q)
                def acceptance_cost(qq):
                    _, ee, ww = model.points(qq)
                    a = .65*np.clip((45-bend)/35, 0, 1)
                    if mode in ('no_straight', 'no_straight_weak_zero', 'elbow_priority'):
                        a = 0.
                    zero = .008 if mode in ('weak_zero', 'no_straight_weak_zero', 'elbow_priority') else .08
                    rr = np.r_[5*(ww-w), 2.5*(ee-e), .18*(qq-previous),
                               zero*qq, .5*qq[4:], a*qq[3]]
                    return rr @ rr
                accepted = success and (np.linalg.norm(rw-w) <= .08 or
                    acceptance_cost(q)<acceptance_cost(previous)-1e-9)
                if not accepted:
                    q = previous.copy(); failed += 1
                    _, re, rw = model.points(q)
                logged = np.array([float(row['joint_'+str(j)]) for j in ids])
                differences.append(np.max(np.abs(q-logged)))
                previous = q.copy(); qs.append(q)
                errors.append([np.linalg.norm(re-e)*1000, np.linalg.norm(rw-w)*1000])
                records.append(dict(mode=mode, side=side, elapsed_s=stamp,
                                    elbow_error_mm=errors[-1][0], wrist_error_mm=errors[-1][1],
                                    accepted=accepted, solve_ms=elapsed[-1],
                                    **{f'q{j+1}_deg': float(v) for j,v in enumerate(np.rad2deg(q))}))
            errors = np.array(errors); qs = np.array(qs)
            result = dict(samples=len(qs), held_ticks=failed,
                          elbow_mm=np.percentile(errors[:,0], [50,95,100]).tolist(),
                          wrist_mm=np.percentile(errors[:,1], [50,95,100]).tolist(),
                          solve_ms=np.percentile(elapsed, [50,95,100]).tolist(),
                          logged_max_angle_difference_deg=float(np.rad2deg(max(differences))),
                          q4_travel_deg=float(np.rad2deg(np.abs(np.diff(qs[:,3])).sum())))
            summary['results'][mode+'_'+side] = result
            print(mode, side, json.dumps(result), flush=True)
    with (output/'trajectories.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--end', type=float, default=float('inf'))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    args = parser.parse_args()
    run(args.session, args.output, args.modes, args.start, args.end)
