"""Small, JSON-safe implementation fingerprints; never capture full environments."""
import hashlib
import json
import os
from pathlib import Path
import subprocess


OPTIMIZATION_FLAGS = ('BODYSTUDIO_FEEDBACK_CACHE', 'BODYSTUDIO_KEYPOINT_PATH',
                      'BODYSTUDIO_FINAL_REPLAY', 'BODYSTUDIO_BODY_IO')
STUDIO_SOURCES = ('fast_worker.py', 'resident_worker.py', 'fast_feedback.py',
                  'fast_keypoints.py', 'fast_execution.py', 'stream_protocol.py',
                  'studio_paths.py', 'launch_config.py', 'backends.py',
                  'pose_data.py', 'mhr_filter.py', 'camera_intrinsics.py',
                  'embedl_backbone.py')


def backbone_identity(state):
    """Describe the selected engine without reading a gigabyte on the hot path.

    File metadata identifies the loaded resource; it is not a content hash.
    Precision, shapes and execution counters remain in the upstream snapshot.
    """
    engine=state.get('backbone', {}).get('engine')
    if not engine:return None
    path=Path(engine).expanduser().resolve()
    try:
        stat=path.stat()
        return dict(path=str(path),size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    except OSError as exc:
        return dict(path=str(path),stat_error=type(exc).__name__)


def implementation_fingerprint(studio, env=None):
    """Hash local tracked AND untracked implementation files, without model I/O.

    This is a startup disk snapshot, not proof that a compiled path executed.
    Call again after ready to detect source edits during model loading.
    """
    root = Path(studio).resolve()
    files = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
             for name in STUDIO_SOURCES if (root/name).is_file()}
    for name in ('sam3d_bridge_entry.py', 'sam3d_transport.py', 'sam3d_worker.py',
                 'sam3d_runtime_info.py'):
        files['wt901/'+name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    try:
        head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    selected = os.environ if env is None else env
    flags = {key: selected.get(key, '1') for key in OPTIMIZATION_FLAGS}
    identity = dict(files=files, optimization_flags=flags)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(id=digest, studio=str(root), studio_head=head, **identity)


def optimization_snapshot(event):
    """Old/standard workers remain compatible and explicitly report unknown."""
    state = event.get('runtime_status')
    if state is None:
        state = {key: event[key] for key in ('feedback_cache', 'keypoint_path', 'execution',
                                            'compile_actual') if key in event}
    return json.loads(json.dumps(state))


def record_runtime(registry, runtime):
    """Retain separate runs when a model is released/reloaded mid-recording."""
    if runtime and runtime.get('run_id'):
        registry[runtime['run_id']] = runtime
