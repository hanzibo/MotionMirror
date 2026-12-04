"""Select an upstream FAB profile that can publish MHR127 rotations."""
from pathlib import Path

from PySide6 import QtWidgets


class FabDialog(QtWidgets.QDialog):
    def __init__(self, parent, studio, previous=None):
        super().__init__(parent)
        self.setWindowTitle('FAB 启动配置')
        self.settings = None
        previous = previous or {}
        config = previous.get('config', {})
        self.studio = QtWidgets.QLineEdit(str(studio))
        self.model = QtWidgets.QComboBox()
        self.model.addItem('FAB-S（实时）', 'fab-s')
        self.model.addItem('FAB-L（对照）', 'fab-l')
        self.model.setCurrentIndex(max(0, self.model.findData(config.get('model', 'fab-s'))))
        self.execution = QtWidgets.QComboBox()
        self.execution.addItem('自动加速 · TensorRT / 编译（推荐）', 'auto')
        self.execution.addItem('编译 + CUDA Graph', 'compiled')
        self.execution.addItem('Eager（快速启动 · 较低帧率）', 'eager')
        self.execution.setCurrentIndex(max(0, self.execution.findData(config.get('execution', 'auto'))))
        self.execution.setToolTip(
            '自动加速优先使用已导出的 TensorRT 引擎（极速启动与 60 FPS）；'
            '若当前引擎未包含 MHR127 关节输出，可改选“编译 + CUDA Graph”或重新构建引擎。'
        )
        self.warmup = QtWidgets.QSpinBox()
        self.warmup.setRange(0, 20)
        self.warmup.setValue(config.get('warmup', 3))
        self.mesh_mode = QtWidgets.QComboBox()
        self.mesh_mode.addItem('MHR 原生网格（推荐 · 零拟合开销）', 'mhr')
        self.mesh_mode.addItem('SMPL 拟合网格（开启 --fit，支持 MHR / SMPL）', 'smpl')
        prev_mode = 'smpl' if config.get('fit') or config.get('mesh_kind') == 'smpl' else 'mhr'
        self.mesh_mode.setCurrentIndex(max(0, self.mesh_mode.findData(prev_mode)))
        self.mesh_mode.setToolTip('仅在打开 3D 网格视图时按需传输顶点；关闭网格视图时均零额外耗时。')
        form = QtWidgets.QFormLayout(self)
        form.addRow('Studio 源码目录', self.studio)
        form.addRow('模型', self.model)
        form.addRow('人体网络', self.execution)
        form.addRow('3D 网格类型', self.mesh_mode)
        form.addRow('预热次数', self.warmup)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton('应用并预热', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.resize(500, self.sizeHint().height())

    def _apply(self):
        studio = Path(self.studio.text().strip()).expanduser().resolve()
        if not (studio / 'studio_paths.py').is_file():
            QtWidgets.QMessageBox.warning(self, 'FAB 配置', 'Studio 目录中找不到 studio_paths.py')
            return
        model, execution, warmup = self.model.currentData(), self.execution.currentData(), self.warmup.value()
        mesh_kind = self.mesh_mode.currentData() or 'mhr'
        fit = (mesh_kind == 'smpl')
        sig_suffix = '-smpl' if fit else ''
        self.settings = dict(studio=str(studio), backend='fab', model=model,
            imgsz=512, signature=f'{model}-{execution}-mhr127-v1{sig_suffix}',
            config=dict(model=model, execution=execution, warmup=warmup, fit=fit, mesh_kind=mesh_kind))
        self.accept()
