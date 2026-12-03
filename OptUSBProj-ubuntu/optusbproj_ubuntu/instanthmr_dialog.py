"""Launch settings for the InstantHMR preview worker."""
import hashlib
import json
from pathlib import Path

from PySide6 import QtWidgets

class InstantHMRDialog(QtWidgets.QDialog):
    def __init__(self, parent, studio):
        super().__init__(parent)
        self.setWindowTitle('InstantHMR 启动配置')
        self.settings = None
        layout = QtWidgets.QVBoxLayout(self)
        directory = QtWidgets.QHBoxLayout()
        self.studio = QtWidgets.QLineEdit(str(studio))
        browse = QtWidgets.QPushButton('选择目录…')
        browse.clicked.connect(self._browse)
        directory.addWidget(self.studio, 1)
        directory.addWidget(browse)
        layout.addWidget(QtWidgets.QLabel('Studio 源码目录'))
        layout.addLayout(directory)
        layout.addWidget(QtWidgets.QLabel('Medium 288 / fit 2 / TensorRT'))

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton('应用并预热', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, '选择 Studio 目录', self.studio.text())
        if directory:
            self.studio.setText(directory)

    def accept(self):
        studio = Path(self.studio.text().strip()).expanduser().resolve()
        if not (studio / 'studio_paths.py').is_file():
            QtWidgets.QMessageBox.warning(self, 'InstantHMR', '所选目录缺少 Studio 启动文件 studio_paths.py。')
            return
        config = dict(fit=2, device='tensorrt', include_mhr127=True)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.settings = dict(studio=str(studio), backend='instanthmr', model='Medium',
                             imgsz=288, signature=f'instanthmr-medium-288-mhr127-v1-{signature}',
                             config=config)
        super().accept()
