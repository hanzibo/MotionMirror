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
        self.execution.addItem('编译 + CUDA Graph', 'compiled')
        self.execution.addItem('Eager', 'eager')
        self.execution.setCurrentIndex(max(0, self.execution.findData(config.get('execution', 'compiled'))))
        self.warmup = QtWidgets.QSpinBox()
        self.warmup.setRange(0, 20)
        self.warmup.setValue(config.get('warmup', 3))
        form = QtWidgets.QFormLayout(self)
        form.addRow('Studio 源码目录', self.studio)
        form.addRow('模型', self.model)
        form.addRow('人体网络', self.execution)
        form.addRow('预热次数', self.warmup)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton('应用并预热', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.resize(480, self.sizeHint().height())

    def _apply(self):
        studio = Path(self.studio.text().strip()).expanduser().resolve()
        if not (studio / 'studio_paths.py').is_file():
            QtWidgets.QMessageBox.warning(self, 'FAB 配置', 'Studio 目录中找不到 studio_paths.py')
            return
        model, execution, warmup = self.model.currentData(), self.execution.currentData(), self.warmup.value()
        self.settings = dict(studio=str(studio), backend='fab', model=model,
            imgsz=512, signature=f'{model}-{execution}-mhr127-v1',
            config=dict(model=model, execution=execution, warmup=warmup))
        self.accept()
