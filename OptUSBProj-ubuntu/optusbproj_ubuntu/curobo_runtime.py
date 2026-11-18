"""Optional local GPU IK process. No Qt, simulator RPC, or serial transport.

Only trusted parent/child pipes carry pickle data. Never exposes a network port.
"""
import os
import pickle
import select
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .curobo_experiment import SIDES, models_and_axes


def write_packet(stream, value):
    data = pickle.dumps(value, protocol=5)
    stream.write(struct.pack('!I', len(data)) + data); stream.flush()


def read_exact(stream, size):
    result = bytearray()
    while len(result) < size:
        part = stream.read(size-len(result))
        if not part: raise EOFError('cuRobo process pipe closed')
        result.extend(part)
    return bytes(result)


def read_packet(stream):
    size = struct.unpack('!I', read_exact(stream, 4))[0]
    if size > 16*1024*1024: raise ValueError('Oversized local IK packet')
    return pickle.loads(read_exact(stream, size))


class CuroboProcess:
    def __init__(self, models, cancelled=None):
        self.cancelled = cancelled or (lambda: False)
        python = Path(os.environ.get('WT901_CUROBO_PYTHON',
                      str(Path.home()/'Work/work_files/curobo/.venv/bin/python')))
        if not python.is_file():
            raise RuntimeError('cuRobo Python 不存在；请设置 WT901_CUROBO_PYTHON')
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        env['WT901_CUROBO_PARENT_PID'] = str(os.getpid())
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH','')
        self.log = tempfile.NamedTemporaryFile(prefix='wt901-curobo-', suffix='.log', delete=False)
        self.process = subprocess.Popen([str(python), '-u', '-m', __name__, '--worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, bufsize=0)
        self.closed = False
        try:
            write_packet(self.process.stdin, models)
            self.receive(120.)
        except BaseException:
            self.close(); raise

    def receive(self, timeout):
        until = time.monotonic()+timeout
        while not select.select([self.process.stdout], [], [], .1)[0]:
            if self.cancelled(): raise RuntimeError('cuRobo 请求已取消')
            if time.monotonic() >= until:
                raise TimeoutError('cuRobo 响应超时；日志：'+self.log.name)
        if self.cancelled(): raise RuntimeError('cuRobo 请求已取消')
        try: kind, result = read_packet(self.process.stdout)
        except EOFError: raise RuntimeError('cuRobo 已退出；日志：'+self.log.name) from None
        if kind == 'error': raise RuntimeError('cuRobo: '+result+'；日志：'+self.log.name)
        return result

    def solve(self, targets, previous, criteria):
        write_packet(self.process.stdin, (targets, previous, criteria))
        return self.receive(5.)

    def close(self):
        if self.closed: return
        self.closed = True
        self.process.terminate()
        try: self.process.wait(timeout=2.)
        except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        self.process.stdin.close(); self.process.stdout.close(); self.log.close()


class CuroboAdapter:
    def __init__(self, models, cancelled=None):
        self.models = models_and_axes()[0]
        self.models.update(models)
        self.client = CuroboProcess(self.models, cancelled=cancelled)
        self.cached_key = self.cached_q = None

    def close(self): self.client.close()

    def solve(self, owner, sample, previous, step):
        from .scene_robot_solver import SolveResult
        if not sample['sides'] or not set(sample['sides']) <= set(owner.models):
            raise ValueError('cuRobo 输入侧别无效')
        for side in sample['sides']:
            q = np.asarray(previous[side])
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError('cuRobo 当前关节角无效')
        if sample.get('task', 'positions') != 'positions':
            raise ValueError('cuRobo 当前只支持肘腕位置任务，请选择肘腕位置')
        started = time.monotonic()
        frames, criteria, prepared = {}, {}, {}
        seed = []
        for side in SIDES:
            model = self.models[side]
            q = np.asarray(previous.get(side, model.neutral))
            seed.extend(q)
            human = sample['sides'].get(side)
            task = owner.task(side, human, sample) if human is not None else None
            if task is not None: prepared[side] = task
            for label, segment in [('upper','upper_arm'), ('forearm','forearm'), ('wrist',None)]:
                frame = model.tool_frame(q) if segment is None else model.segment_frame(q, segment)
                frame = frame.copy(); xyz = rot = 0.
                if task is not None:
                    directions, palm, positions, rotations = task
                    if label == 'upper':
                        frame[:3,3] = positions[0]; xyz = 2.5
                    elif label == 'wrist':
                        frame[:3,3] = positions[1]; xyz = 5.
                    if segment is not None and rotations is not None:
                        frame[:3,:3] = rotations[segment]; rot = sample.get('segment_weight', .15)
                    elif segment is None and palm is not None:
                        frame[:3,:3] = palm; rot = .3
                name = side+'_'+label
                # Zero-weight components do not participate in duplicate detection.
                frames[name] = frame
                criteria[name] = (xyz, rot)
        key = tuple((k, criteria[k], frames[k][:3,3].tobytes() if criteria[k][0] else b'',
                     frames[k][:3,:3].tobytes() if criteria[k][1] else b'') for k in sorted(frames))
        if key != self.cached_key:
            q, success = self.client.solve(frames, np.asarray(seed), criteria)
            if not success: raise RuntimeError('cuRobo 未通过求解成功条件；本轮不发送')
            q = np.asarray(q)
            if q.shape != (12,) or not np.isfinite(q).all(): raise ValueError('cuRobo 输出无效')
            self.cached_key, self.cached_q = key, q.copy()
        targets, errors, segments, palms, relatives = {}, {}, {}, {}, {}
        for side, (_, palm, positions, rotations) in prepared.items():
            m = self.models[side]; index = SIDES.index(side)*6
            raw = self.cached_q[index:index+6]
            if np.any(raw < m.lower-1e-6) or np.any(raw > m.upper+1e-6):
                raise ValueError('cuRobo 候选超出当前关节限位')
            q = np.clip(previous[side]+np.clip(raw-previous[side], -step, step), m.lower, m.upper)
            targets[side] = q
            _, elbow, wrist = m.points(q)
            error = max(np.linalg.norm(elbow-positions[0]), np.linalg.norm(wrist-positions[1]))
            orient = None if palm is None else float(np.rad2deg(Rotation.from_matrix(palm.T@m.tool_frame(q)[:3,:3]).magnitude()))
            errors[side] = (float(error), orient)
            segments[side] = m.segment_errors(q, rotations)
            palms[side] = palm
            relatives[side] = rotations['forearm'].T@palm if rotations is not None and palm is not None else None
        elapsed = (time.monotonic()-started)*1000
        return SolveResult(targets, errors, segments, palms, relatives,
                           {s:elapsed for s in prepared}, step)


def worker():
    # The real-robot owner is a terminable multiprocessing process. Ensure its
    # GPU child cannot survive cancellation/failure of that owner (Linux).
    import ctypes
    import signal
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != int(os.environ['WT901_CUROBO_PARENT_PID']):
        raise SystemExit('IK owner already exited')
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # Torch/Warp/compiler messages must not corrupt IPC.
    try:
        from .curobo_experiment import export_robot, CuroboOfflineIK
        models = read_packet(sys.stdin.buffer)
        with tempfile.TemporaryDirectory(prefix='wt901-curobo-model-') as directory:
            solver = CuroboOfflineIK(export_robot(directory, models))
            # Materialize CUDA graphs before publishing readiness.
            q = np.concatenate([models[s].neutral for s in SIDES])
            frames = {s+'_'+label:(models[s].tool_frame(models[s].neutral) if label=='wrist'
                      else models[s].segment_frame(models[s].neutral, segment))
                      for s in SIDES for label,segment in [('upper','upper_arm'),('forearm','forearm'),('wrist',None)]}
            solver.solve(frames, q)
            write_packet(output, ('ready', None))
            last = None
            while True:
                targets, previous, criteria = read_packet(sys.stdin.buffer)
                signature = tuple(sorted(criteria.items()))
                if signature != last:
                    from curobo.types import ToolPoseCriteria
                    solver.solver.update_tool_pose_criteria({k:ToolPoseCriteria.track_pose(xyz=(v[0],)*3, rpy=(v[1],)*3) for k,v in criteria.items()})
                    last = signature
                write_packet(output, ('result', solver.solve(targets, previous)))
    except EOFError: pass
    except BaseException as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        write_packet(output, ('error', type(exc).__name__+': '+str(exc)))


if __name__ == '__main__':
    if sys.argv[1:] != ['--worker']: raise SystemExit('Internal worker only')
    worker()
