#!/usr/bin/env python3
"""Replay measured cuRobo candidates in stopped CoppeliaSim, never hardware.

Uses a dedicated port, validates nominal geometry, applies existing preview speed
limits and holds stale input. No simulation start, scene save or serial access.
"""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.curobo_experiment import SIDES, models_and_axes
from optusbproj_ubuntu.coppeliasim_bridge import SceneBridge
from optusbproj_ubuntu.scene_robot_model import matrix


def bounded_step(current, target, dt):
    speed = np.deg2rad(np.tile([120.]*4+[240.]*2, 2))
    return current+np.clip(target-current, -speed*max(0., min(dt, .05)), speed*max(0., min(dt, .05)))


def replay(args):
    if not np.isfinite(args.send_hz) or not 1 <= args.send_hz <= 50:
        raise ValueError('send-hz must be in [1, 50]')
    send_interval = 1. / args.send_hz
    rows = [json.loads(s) for s in args.results.read_text().splitlines()]
    rows = [r for r in rows if r.get('type') == 'ik' and r['mode'] == args.phase and r['job'] >= 0]
    if not rows or not all(r['success'] for r in rows):
        raise ValueError('Expected nonempty successful IK records')
    q = np.asarray([r['q'] for r in rows])
    if q.shape != (len(rows), 12) or not np.isfinite(q).all():
        raise ValueError('Expected finite 12-axis candidates')
    if args.output.exists():
        raise ValueError('Refusing to overwrite report')
    process, bridge, display_before = None, None, None
    report = dict(status='running', phase=args.phase, frames=len(rows),
                  scope='Stopped-scene kinematic replay; not live camera or hardware validation',
                  limits_deg_s=[120]*4+[240]*2, sandbox=args.sandbox if args.launch else 'external',
                  renderer_policy=args.renderer if args.launch else 'external',
                  requested_send_hz=args.send_hz, rows=[])
    try:
        if args.launch:
            import socket
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', args.port)) == 0:
                    raise ValueError('Dedicated port already in use')
            # Match GUI launch_environment(gpu=False): leave desktop GL selection
            # alone. Disabling NVIDIA offload is not CPU software rendering.
            env = dict(os.environ)
            if args.renderer == 'software':
                env['LIBGL_ALWAYS_SOFTWARE'] = '1'
            for key in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM', 'LD_PRELOAD'):
                env.pop(key, None)
            command = ['bash', str(args.install/'coppeliaSim.sh'), str(args.scene.resolve()),
                       '-GzmqRemoteApi.rpcPort='+str(args.port),
                       '-GwsRemoteApi.port='+str(args.port+50)]
            if args.sandbox != 'default':
                command.append('-GpreferredSandboxLang='+args.sandbox)
            with args.output.with_suffix('.sim.log').open('w') as log:
                process = subprocess.Popen(command, cwd=args.install, env=env, stdout=log, stderr=log, start_new_session=True)
            deadline = time.monotonic()+60
            while time.monotonic() < deadline:
                try:
                    bridge = SceneBridge(args.port)
                    break
                except Exception:
                    if process.poll() is not None:
                        raise RuntimeError('CoppeliaSim exited; see .sim.log')
                    time.sleep(.5)
            if bridge is None:
                raise TimeoutError('CoppeliaSim did not become ready')
        else:
            bridge = SceneBridge(args.port)
        models, _ = models_and_axes()
        for si, side in enumerate(SIDES):
            data, model = bridge.data['arms'][side], models[side]
            actual = np.asarray(data['q'])
            for i, raw in enumerate(data['joints']):
                if not np.allclose(model.frame(actual, model.homes[i], i), matrix(raw), atol=1e-5, rtol=0):
                    raise ValueError('Scene geometry differs from nominal model: '+side)
            lo, hi = np.asarray(data['limits']).T
            if np.any(q[:, si*6:si*6+6] < lo) or np.any(q[:, si*6:si*6+6] > hi):
                raise ValueError('Candidate outside scene intervals')
        bridge.fast_idle(True)
        if args.no_render:
            display_before = bridge.sim.getBoolParam(bridge.sim.boolparam_display_enabled)
            bridge.sim.setBoolParam(bridge.sim.boolparam_display_enabled, False)
            report['rendering_disabled'] = not bridge.sim.getBoolParam(bridge.sim.boolparam_display_enabled)
        initial = bridge.exchange()
        initial_hands = {s: v.copy() for s, v in bridge.hand_angles.items()}
        current = np.concatenate([initial[s] for s in SIDES])

        def exchange(target, dt, record=True):
            nonlocal current
            command = bounded_step(current, target, dt)
            start = time.monotonic_ns()
            actual = bridge.exchange({s: command[i*6:i*6+6] for i, s in enumerate(SIDES)})
            end = time.monotonic_ns()
            measured = np.concatenate([actual[s] for s in SIDES])
            error = float(np.max(np.abs(command-measured)))
            if error > 1e-5:
                raise ValueError('Scene did not apply candidate')
            if record:
                report['rows'].append(dict(at_ns=end, rpc_ms=(end-start)/1e6,
                    max_readback_error_rad=error, q=measured.tolist(),
                    max_step_deg=float(np.rad2deg(np.max(np.abs(measured-current))))))
            current = measured

        def acquire(target):
            deadline, last = time.monotonic()+15, time.monotonic()
            while np.max(np.abs(current-target)) > 1e-5:
                now = time.monotonic()
                if now > deadline:
                    raise TimeoutError('Acquisition/restoration did not complete')
                exchange(target, now-last, record=False)
                last = now
                time.sleep(.02)
        # Initial acquisition is separate from the measured replay timeline.
        acquire(q[0])
        origin, last, index = time.monotonic(), time.monotonic(), 0
        times = np.asarray([(r['end_ns']-rows[0]['end_ns'])/1e9 for r in rows])
        report['stale_holds'] = 0
        while time.monotonic()-origin <= times[-1]:
            now = time.monotonic()
            index = min(int(np.searchsorted(times, now-origin, side='right')-1), len(rows)-1)
            index = max(0, index)
            age = (rows[index]['end_ns']-rows[index]['captured_ns'])/1e9+(now-origin-times[index])
            if age <= .25:
                exchange(q[index], now-last)
                report['rows'][-1].update(job=rows[index]['job'],
                    source_age_ms=age*1000+report['rows'][-1]['rpc_ms'],
                    tracking_error_deg=float(np.rad2deg(np.max(np.abs(q[index]-current)))))
            else:
                report['stale_holds'] += 1
            last = now
            time.sleep(max(0, send_interval-(time.monotonic()-now)))
        # Read actual scene transforms, not just echoed joint angles.
        geometry = bridge.run("""
local base=sim.getObject('/BaseLinkHull'); local out={}
for _,side in ipairs({'L','R'}) do
 local arm={}
 for i=1,6 do arm[i]=sim.getObjectMatrix(sim.getObject('/BaseLinkHull/joint'..side..i),base) end
 arm[7]=sim.getObjectMatrix(sim.getObject('/BaseLinkHull/Link'..side..'HMainHull'),base)
 out[#out+1]=arm
end
return out
""")
        position, rotation = [], []
        for i, side in enumerate(SIDES):
            local = current[i*6:i*6+6]
            for j in range(6):
                predicted = models[side].frame(local, models[side].homes[j], j)
                actual = matrix(geometry[i][j])
                position.append(float(np.linalg.norm(predicted[:3, 3]-actual[:3, 3])))
                rotation.append(float(Rotation.from_matrix(predicted[:3, :3].T@actual[:3, :3]).magnitude()))
            rotation.append(float(Rotation.from_matrix(models[side].tool_frame(local)[:3, :3].T@
                                                       matrix(geometry[i][6])[:3, :3]).magnitude()))
        report['fk_max_position_m'], report['fk_max_rotation_rad'] = max(position), max(rotation)
        if max(position) > 1e-5 or max(rotation) > 1e-4:
            raise ValueError('Actual scene FK differs from solver model')
        acquire(np.concatenate([initial[s] for s in SIDES]))
        restored = bridge.exchange()
        if any(not np.allclose(restored[s], initial[s], atol=1e-5, rtol=0) for s in SIDES):
            raise ValueError('Initial pose restoration failed')
        if any(not np.allclose(bridge.hand_angles[s], v, atol=1e-5, rtol=0) for s, v in initial_hands.items()):
            raise ValueError('Finger poses changed unexpectedly')
        report['restored_initial'] = True
        report['fingers_unchanged'] = True
        report['status'] = 'complete'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        if bridge:
            if display_before is not None:
                try: bridge.sim.setBoolParam(bridge.sim.boolparam_display_enabled, display_before)
                except Exception: pass
            bridge.close()
        if process and bridge:
            # Only our private instance; discard transient preview poses, never save.
            try:
                from coppeliasim_zmqremoteapi_client import RemoteAPIClient
                import zmq
                client = RemoteAPIClient('127.0.0.1', args.port)
                client.socket.setsockopt(zmq.RCVTIMEO, 2000)
                client.socket.setsockopt(zmq.LINGER, 0)
                try: client.call('sim.quitSimulator', [])
                except zmq.Again: pass
                finally:
                    client.socket.close(0); client.context.term()
            except Exception: pass
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired: report['simulator_exit_pending'] = True
        if process and bridge is None and process.poll() is None:
            # Cleanup is limited to the private process group created above.
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: report['simulator_exit_pending'] = True
        if report['rows']:
            report['summary'] = {}
            for key in ('rpc_ms', 'source_age_ms', 'tracking_error_deg', 'max_step_deg'):
                values = [r[key] for r in report['rows'] if key in r]
                if values:
                    report['summary'][key] = dict(zip(('median', 'p95', 'max'),
                        np.percentile(values, [50, 95, 100]).tolist()))
            report['delivered_older_than_250ms'] = int(sum(r.get('source_age_ms', 0) > 250 for r in report['rows']))
            report['freshness_pass'] = report['delivered_older_than_250ms'] == 0
            report['sample_count'] = len(report['rows'])
            if len(report['rows']) > 1:
                report['actual_exchange_hz'] = (len(report['rows'])-1)*1e9/(report['rows'][-1]['at_ns']-report['rows'][0]['at_ns'])
            report['max_readback_error_rad'] = max(r['max_readback_error_rad'] for r in report['rows'])
        args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--phase', default='event_latest')
    p.add_argument('--port', type=int, default=23100)
    p.add_argument('--sandbox', choices=('default', 'lua', 'python'), default='default')
    p.add_argument('--launch', action='store_true', help='Open a private stopped-scene instance')
    p.add_argument('--renderer', choices=('desktop', 'software'), default='desktop',
                   help='desktop matches GUI with NVIDIA unchecked; software forces CPU GL for diagnosis')
    p.add_argument('--send-hz', type=float, default=20., help='GUI arm-output cadence (20 Hz); up to 50 for stress tests')
    p.add_argument('--no-render', action='store_true', help='Disable scene drawing for numeric/RPC verification')
    p.add_argument('--install', type=Path, default=Path('/home/hzb/Software/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu24_04'))
    p.add_argument('--scene', type=Path, default=PROJECT.parent/'robot-urdf-model-new/NowRobotWithHand1_teleop_neutral.ttt')
    replay(p.parse_args())


if __name__ == '__main__':
    main()
