"""Run the unmodified Studio worker with a local lossless stream decoder.

Bootstrap through Studio's own interpreter/environment resolver; preserve its GPU
lease, configuration validation, model loader, filtering and output protocol.
"""
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    studio = Path(sys.argv[2]).resolve()
    backend = sys.argv[3]
    if backend not in ('fast', 'standard'):
        raise ValueError('Unknown SAM backend')
    sys.path.insert(0, str(studio))
    if sys.argv[1] == '--bootstrap':
        from studio_paths import path, environment
        python = str(path(backend + '_python'))
        os.chdir(studio)
        os.execve(python, [python, '-u', str(Path(__file__).resolve()), '--run', str(studio), backend],
                  environment(backend))
    if sys.argv[1] != '--run':
        raise ValueError('Unknown bridge mode')
    import stream_protocol
    from sam3d_transport import read_slot
    original = stream_protocol.read_image
    worker_timing = {}
    def read_image(command):
        worker_timing.clear()
        worker_timing['worker_read_started_mono_ns'] = time.monotonic_ns()
        if command['type'] == 'stream' and 'image_slot' in command:
            image = read_slot(os.environ['WT901_SAM_IMAGE_SLOT'], command['image_slot'])
        else:
            image = original(command)
        worker_timing['worker_read_completed_mono_ns'] = time.monotonic_ns()
        return image
    stream_protocol.read_image = read_image
    original_emit_mesh = getattr(stream_protocol, 'emit_mesh', None)
    def emit_mesh(command, person, faces, seconds, camera_info, began, emit, *args, **kwargs):
        worker_timing['worker_export_started_mono_ns'] = time.monotonic_ns()
        def measured_emit(kind, **values):
            timing = dict(worker_timing, worker_emitted_mono_ns=time.monotonic_ns())
            emit(kind, wt901_timing=timing, **values)
        return original_emit_mesh(command, person, faces, seconds, camera_info, began, measured_emit, *args, **kwargs)
    if original_emit_mesh is not None:
        stream_protocol.emit_mesh = emit_mesh
    script = 'fast_worker.py' if backend == 'fast' else 'resident_worker.py'
    sys.argv = [str(studio / script)]
    runpy.run_path(str(studio / script), run_name='__main__')


if __name__ == '__main__':
    main()
