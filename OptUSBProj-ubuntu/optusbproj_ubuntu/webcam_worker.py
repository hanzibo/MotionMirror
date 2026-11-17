"""Calibrated Studio webcam using the same lossless bridge as Gemini."""
from pathlib import Path
import json
import subprocess
import sys

from .orbbec_worker import OrbbecWorker

DEFAULT_STUDIO = Path.home() / 'Work/sam3d-body-deploy'


class WebcamWorker(OrbbecWorker):
    observation_backend = 'calibrated_webcam'

    def __init__(self, *, studio=DEFAULT_STUDIO, fps=30., warmup=2., parent=None):
        super().__init__(mode='rgb', fps=fps, warmup=warmup, parent=parent)
        self.studio = Path(studio).expanduser().resolve()

    def capture_command(self, folder):
        return [str(self.python), '-u', str(Path(__file__).with_name('webcam_process.py')),
                '--studio', str(self.studio), '--buffer', str(folder / 'slot.bin'),
                '--fps', str(self.fps), '--warmup', str(self.warmup)]

    def run(self):
        try:
            # Read Studio paths in isolation; never import its OpenCV/Qt into GUI.
            probe = subprocess.run([sys.executable, '-c',
                'import sys,json;sys.path.insert(0,sys.argv[1]);'
                'from studio_paths import path;print(json.dumps(str(path("camera_python"))))',
                str(self.studio)], capture_output=True, text=True, timeout=10, check=True)
            self.python = Path(json.loads(probe.stdout))
            if not self.python.is_file():
                raise ValueError('Studio camera_python 解释器不存在')
        except Exception as exc:
            self.error.emit(f'前置摄像头配置读取失败：{exc}')
            return
        if not self._stop_requested:
            super().run()
