#!/usr/bin/env python3
"""Paired offline SAM -> STL -> nominal dual-arm IK comparison; never sends.

Times include target tensor upload, solve, synchronization and CPU result copy.
Initialization/JIT and explicit warmups are reported separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.curobo_experiment import SIDES, models_and_axes, export_robot
from optusbproj_ubuntu.scene_robot_model import position_targets, segment_targets, palm_target
from optusbproj_ubuntu.scene_robot_state import sides_from_transforms
from optusbproj_ubuntu.sam_visual_preview import reference, transforms
from optusbproj_ubuntu.rotation_one_euro import RotationOneEuro, DEFAULT_ROTATION_FILTER
from optusbproj_ubuntu.skeleton import PARTS, PART_BY_KEY, transform


def stats(values):
    v = np.asarray(values)
    return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(np.max(v)))


def rest_transforms():
    world = []
    for part in PARTS:
        local = transform(np.eye(3), part.offset)
        world.append(local if part.parent is None else world[part.parent] @ local)
    return world


def targets_from_world(models, C, rest, world):
    """Shared by frozen replay and the concurrent GPU benchmark."""
    human_sides = sides_from_transforms(world, SIDES, SIDES)
    target = {}
    for side in SIDES:
        m, h = models[side], human_sides[side]
        h0 = tuple(rest[PART_BY_KEY[f'{side}_{p}']][:3, 3]
                   for p in ('upper_arm', 'forearm', 'hand'))
        e, w = position_targets(m, C, h0, h['points'], 'segments')
        rotations = segment_targets(m, C, h['rotations'])
        hand = palm_target(C, h['hand'], np.eye(3), m.tool_frame(m.neutral)[:3, :3],
                           dict(enabled=True, axis='z', degrees=90))
        for label, R, xyz in [('upper', rotations['upper_arm'], e),
                               ('forearm', rotations['forearm'], w), ('wrist', hand, w)]:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, xyz
            target[side+'_'+label] = T
    return target


def frozen_targets(cache, reference_index=0):
    manifest = json.loads((cache/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Prediction cache is incomplete')
    rows = [json.loads(line) for line in (cache/'frames.jsonl').read_text().splitlines()]
    estimates = []
    for row in rows:
        with np.load(cache/row['pose'], allow_pickle=False) as p:
            estimates.append(SimpleNamespace(captured_mono_ns=row['captured_mono_ns'], diagnostics={
                'raw_mhr70': p['pred_keypoints_3d'],
                'raw_mhr127_rotations': p['pred_global_rots']}))
    if not 0 <= reference_index < len(rows):
        raise ValueError('Invalid reference index')
    ref = reference(estimates[reference_index])
    filtering = RotationOneEuro(*DEFAULT_ROTATION_FILTER)
    models, C = models_and_axes()
    rest = rest_transforms()
    tasks = []
    for row, estimate in zip(rows[reference_index:], estimates[reference_index:]):
        world = transforms(estimate, ref, filtering)
        tasks.append(targets_from_world(models, C, rest, world))
    return models, rows[reference_index:], tasks, manifest


def fk_check(kinematics, models, torch, count=64):
    from curobo.types import JointState
    rng = np.random.default_rng(123)
    q = rng.uniform(-1.5, 1.5, (count, 12))
    q[0] = np.concatenate([models[s].neutral for s in SIDES])
    state = kinematics.compute_kinematics(JointState.from_position(
        torch.tensor(q, device='cuda', dtype=torch.float32), joint_names=kinematics.joint_names))
    positions, angles = [], []
    for si, side in enumerate(SIDES):
        for label in ('upper', 'forearm', 'wrist'):
            poses = state.tool_poses.get_link_pose(side+'_'+label)
            xyz = poses.position.detach().cpu().numpy().reshape(count, 3)
            R = Rotation.from_quat(poses.quaternion.detach().cpu().numpy().reshape(count, 4),
                                   scalar_first=True).as_matrix()
            for i in range(count):
                local = q[i, si*6:si*6+6]
                expected = (models[side].tool_frame(local) if label == 'wrist' else
                            models[side].segment_frame(local, 'upper_arm' if label == 'upper' else 'forearm'))
                positions.append(np.linalg.norm(xyz[i]-expected[:3, 3]))
                angles.append(Rotation.from_matrix(R[i].T @ expected[:3, :3]).magnitude())
    result = dict(poses=count*6, max_position_m=max(positions), max_rotation_rad=max(angles))
    if result['max_position_m'] > 1e-5 or result['max_rotation_rad'] > 1e-4:
        raise ValueError(f'Kinematics mismatch: {result}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--backends', nargs='+', choices=['cpu_staged', 'cpu_joint', 'curobo'],
                        default=['cpu_staged', 'cpu_joint', 'curobo'])
    parser.add_argument('--reference-index', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--iterations', type=int, default=80)
    args = parser.parse_args()
    if args.limit < 0 or args.seeds < 1 or args.iterations < 80 or args.iterations % 80:
        parser.error('limit >= 0, seeds >= 1; iterations must be a positive multiple of 80')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output must be empty')
    models, rows, tasks, manifest = frozen_targets(args.cache, args.reference_index)
    if args.limit:
        rows, tasks = rows[:args.limit], tasks[:args.limit]
    arrays = np.array([[target[s+'_'+l] for s in SIDES for l in ('upper', 'forearm', 'wrist')]
                       for target in tasks])
    np.savez_compressed(args.output/'targets.npz', targets=arrays,
                        relative_time_s=[r['relative_time_s'] for r in rows])
    report = dict(schema=1, frames=len(tasks), python=platform.python_version(),
        source=str(args.cache.resolve()), source_config=manifest['config'],
        targets_sha256=hashlib.sha256(arrays.tobytes()).hexdigest(),
        reference_frame=rows[0]['frame'], rotation_filter=list(DEFAULT_ROTATION_FILTER),
        scope='Nominal +/- pi joint limits, collisions OFF, independent warm starts; no live output',
        comparison='Shared geometric targets, different optimizer residuals and regularization; not identical objectives',
        results={})
    report['source_manifest_sha256'] = hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest()
    report['implementation_sha256'] = {
        name: hashlib.sha256((PROJECT/'optusbproj_ubuntu'/name).read_bytes()).hexdigest()
        for name in ('curobo_experiment.py', 'scene_robot_model.py', 'sam_visual_preview.py',
                     'real_robot_left_profile.json', 'real_robot_right_profile.json')}
    for backend in args.backends:
        started = time.perf_counter()
        previous = np.concatenate([models[s].neutral for s in SIDES])
        gpu = None
        if backend == 'curobo':
            import curobo
            from optusbproj_ubuntu.curobo_experiment import CuroboOfflineIK
            upstream = Path(curobo.__file__).resolve().parent.parent
            try:
                report['curobo_commit'] = subprocess.check_output(
                    ['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                report['curobo_commit'] = 'unavailable'
            gpu = CuroboOfflineIK(export_robot(args.output/'model', models), args.iterations, args.seeds)
            report['fk_check'] = fk_check(gpu.solver.kinematics, models, gpu.torch)
            report['gpu'] = gpu.torch.cuda.get_device_name()
            report['torch'] = gpu.torch.__version__
            report['curobo_settings'] = dict(iterations=args.iterations, seeds=args.seeds, cuda_graph=True)

        def solve(target, previous):
            if gpu is not None:
                return gpu.solve(target, previous)
            solutions = []
            for si, side in enumerate(SIDES):
                t = {label: target[side+'_'+label] for label in ('upper', 'forearm', 'wrist')}
                q, _, _ = models[side].fit(None, previous[si*6:si*6+6], np.full(6, 2*np.pi),
                    t['wrist'][:3, :3], positions=(t['upper'][:3, 3], t['wrist'][:3, 3]),
                    segment_rotations=dict(upper_arm=t['upper'][:3, :3], forearm=t['forearm'][:3, :3]),
                    segment_weight=.15, solver_mode=backend.split('_')[1])
                solutions.extend(q)
            return np.array(solutions), None

        # Compile/capture first; reset seed for fair chronological replay afterwards.
        for _ in range(5):
            solve(tasks[0], previous)
        initialization_ms = (time.perf_counter()-started)*1000
        records = []
        for i, target in enumerate(tasks):
            if gpu is not None:
                gpu.torch.cuda.synchronize()
            begin = time.perf_counter()
            q, success = solve(target, previous)
            if gpu is not None:
                gpu.torch.cuda.synchronize()
            elapsed = (time.perf_counter()-begin)*1000
            record = dict(frame=rows[i]['frame'], relative_time_s=rows[i]['relative_time_s'],
                          solve_ms=elapsed, q_rad=q.tolist(), solver_success=success,
                          max_joint_step_deg=float(np.rad2deg(np.max(np.abs(q-previous)))))
            for si, side in enumerate(SIDES):
                m, qs = models[side], q[si*6:si*6+6]
                _, e, w = m.points(qs)
                record[side+'_elbow_mm'] = float(1000*np.linalg.norm(e-target[side+'_upper'][:3, 3]))
                record[side+'_wrist_mm'] = float(1000*np.linalg.norm(w-target[side+'_wrist'][:3, 3]))
                for label, actual in [('upper', m.segment_frame(qs, 'upper_arm')),
                                       ('forearm', m.segment_frame(qs, 'forearm')), ('wrist', m.tool_frame(qs))]:
                    record[side+'_'+label+'_deg'] = float(np.rad2deg(Rotation.from_matrix(
                        target[side+'_'+label][:3, :3].T @ actual[:3, :3]).magnitude()))
            previous = q.copy()
            records.append(record)
        with (args.output/(backend+'.jsonl')).open('w') as f:
            for record in records:
                f.write(json.dumps(record)+'\n')
        numeric = [key for key in records[0] if key.endswith(('_ms', '_mm', '_deg'))]
        result = dict(initialization_and_warmup_ms=initialization_ms,
                      metrics={key: stats([r[key] for r in records]) for key in numeric})
        result['initial_acquisition_step_deg'] = records[0]['max_joint_step_deg']
        if len(records) > 1:
            result['continuous_joint_step_deg'] = stats([r['max_joint_step_deg'] for r in records[1:]])
        result['joint_bound_violations'] = sum(
            np.any(np.abs(r['q_rad']) > np.pi+1e-4) for r in records)
        result['joint_bound_violations'] = int(result['joint_bound_violations'])
        if gpu is not None:
            result['success_fraction'] = sum(r['solver_success'] for r in records)/len(records)
        report['results'][backend] = result
        (args.output/'report.json').write_text(json.dumps(report, indent=2))
        print(backend, json.dumps(result), flush=True)
        del gpu
    print(args.output/'report.json')


if __name__ == '__main__':
    main()
