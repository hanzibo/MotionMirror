"""Launch settings for the InstantHMR preview worker."""
import hashlib
import json
from pathlib import Path

from PySide6 import QtWidgets

PARAMETERS = (
    ('min_cutoff_hz', '最小截止频率', 0.001, ' Hz',
     '调低可减少静止抖动，但动作响应更慢。'),
    ('beta', '速度响应 β', 0, '',
     '调高可让快速动作跟得更紧，但运动时可能保留更多抖动。'),
    ('d_cutoff_hz', '导数截止频率', 0.001, ' Hz',
     '调低可平滑速度估计，但滤波器对突然变速的反应更慢。'),
)


class InstantHMRDialog(QtWidgets.QDialog):
    def __init__(self, parent, studio, previous=None):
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

        config = (previous or {}).get('config', {}).get('one_euro', {})
        self.filters = {}
        for key, title, defaults, beta_unit in (
            ('pose', 'MHR 姿态 One Euro', (12., .5, 1.), ' Hz/(rad/s)'),
            ('translation', '相机平移 One Euro', (1.5, 5., 1.), ' Hz/(m/s)'),
        ):
            group = QtWidgets.QGroupBox(title)
            group.setCheckable(True)
            saved = config.get(key, False)
            group.setChecked(isinstance(saved, dict))
            form = QtWidgets.QFormLayout(group)
            controls = {}
            for (name, label, minimum, unit, tip), default in zip(PARAMETERS, defaults):
                spin = QtWidgets.QDoubleSpinBox()
                spin.setDecimals(3)
                spin.setRange(minimum, 1000)
                spin.setSingleStep(.1)
                spin.setKeyboardTracking(False)
                spin.setSuffix(beta_unit if name == 'beta' else unit)
                spin.setValue(saved.get(name, default) if isinstance(saved, dict) else default)
                spin.setToolTip(tip)
                form.addRow(label, spin)
                controls[name] = spin
            self.filters[key] = group, controls
            layout.addWidget(group)

        hint = QtWidgets.QLabel('相机平移只影响相机画面中的整体位置。STL 骨盆固定在原地。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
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
        filters = {
            key: {name: spin.value() for name, spin in controls.items()} if group.isChecked() else False
            for key, (group, controls) in self.filters.items()
        }
        config = dict(fit=2, device='tensorrt', include_mhr127=True, one_euro=filters)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.settings = dict(studio=str(studio), backend='instanthmr', model='Medium',
                             imgsz=288, signature=f'instanthmr-medium-288-mhr127-v1-{signature}',
                             config=config)
        super().accept()
