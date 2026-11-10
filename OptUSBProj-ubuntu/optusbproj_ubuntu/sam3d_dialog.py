"""PySide launch editor using Studio's authoritative validator in a subprocess."""
import json
from pathlib import Path
import subprocess
import sys
from PySide6 import QtWidgets

DEFAULT = dict(backend='fast', mode='body', image_size=384, trt_backbone=True,
    backbone_precision='fp16',
    trt_detector=True, decoder_compile=True, mhr_compile=True, interm_compile=True,
    warmup_runs=10, warmup_layout='both', body_interm_predictions=3,
    one_euro_enabled=False, one_euro_target='mhr', one_euro_min_cutoff=1.5,
    one_euro_beta=5., one_euro_d_cutoff=1.)

class SAM3DDialog(QtWidgets.QDialog):
    def __init__(self,parent=None,settings=None):
        super().__init__(parent);self.setWindowTitle('SAM 启动配置 · 应用后加载并预热')
        self.resize(660, 760)
        self.settings=None
        from .ui_readability import scrollable_layout
        layout=scrollable_layout(self);form=QtWidgets.QFormLayout();layout.addLayout(form)
        self.root=QtWidgets.QLineEdit((settings or {}).get('studio',str(Path.home()/'Work/sam3d-body-deploy')))
        form.addRow('Studio 源码目录',self.root);self.fields={}
        self.presets=presets=QtWidgets.QComboBox();presets.addItems(['Fast384 实时（FP16）','Fast512 对照（FP16）','Standard512 参考','实验：Fast INT8 384 身体（Embedl）','Fast INT8 512 身体（Embedl）'])
        form.addRow('预设',presets)
        values=dict(DEFAULT,**(settings or {}).get('config',{}))
        self.base_config=values
        presets.setPlaceholderText('当前导入／自定义配置')
        presets.setCurrentIndex(-1 if settings else 0)
        labels={'backend':'实现','mode':'模式','image_size':'输入分辨率','trt_backbone':'骨干 TensorRT',
            'backbone_precision':'骨干精度',
            'trt_detector':'检测 TensorRT','decoder_compile':'解码器编译','mhr_compile':'MHR 编译',
            'interm_compile':'中间预测编译','warmup_runs':'预热次数','warmup_layout':'预热布局',
            'body_interm_predictions':'身体反馈次数','one_euro_enabled':'One Euro MHR 骨架',
            'one_euro_min_cutoff':'最小截止 Hz','one_euro_beta':'速度响应 β','one_euro_d_cutoff':'导数截止 Hz'}
        choices=dict(backend=['fast','standard'],mode=['body','full'],image_size=[384,512],backbone_precision=['fp16','int8'],warmup_layout=['both','sample','camera'])
        for key,label in labels.items():
            val=values[key]
            if key in choices:
                widget=QtWidgets.QComboBox()
                for option in choices[key]:widget.addItem(str(option),option)
                widget.setCurrentIndex(widget.findData(val))
            elif isinstance(val,bool):widget=QtWidgets.QCheckBox();widget.setChecked(val)
            elif isinstance(val,int):
                widget=QtWidgets.QSpinBox();widget.setRange(0 if key=='body_interm_predictions' else 1,3 if key=='body_interm_predictions' else 30);widget.setValue(val)
            else:
                widget=QtWidgets.QDoubleSpinBox();widget.setRange(.01 if key!='one_euro_beta' else 0,100);widget.setValue(val)
            self.fields[key]=widget;form.addRow(label,widget)
        def preset(index):
            self.fields['backend'].setCurrentIndex(1 if index==2 else 0)
            self.fields['mode'].setCurrentIndex(0)
            self.fields['image_size'].setCurrentIndex(0 if index in (0,3) else 1)
            self.fields['backbone_precision'].setCurrentIndex(1 if index in (3,4) else 0)
            self.fields['body_interm_predictions'].setValue(3)
            for key in ('trt_backbone','trt_detector','decoder_compile','mhr_compile','interm_compile'):self.fields[key].setChecked(index!=2)
            rules()
        presets.currentIndexChanged.connect(preset)
        def rules():
            standard=self.fields['backend'].currentData()=='standard'
            int8_allowed=not standard and self.fields['mode'].currentData()=='body'
            if not int8_allowed:self.fields['backbone_precision'].setCurrentIndex(0)
            self.fields['backbone_precision'].setEnabled(int8_allowed)
            int8=self.fields['backbone_precision'].currentData()=='int8'
            if int8:self.fields['trt_backbone'].setChecked(True)
            if standard or self.fields['mode'].currentData()=='full':self.fields['image_size'].setCurrentIndex(1)
            self.fields['image_size'].setEnabled(not standard and self.fields['mode'].currentData()=='body')
            for key in ('trt_backbone','trt_detector','decoder_compile','mhr_compile','interm_compile'):
                if standard:self.fields[key].setChecked(False)
                self.fields[key].setEnabled(not standard)
            self.fields['trt_backbone'].setEnabled(not standard and not int8)
            feedback=not standard and self.fields['mode'].currentData()=='body'
            if not feedback:self.fields['body_interm_predictions'].setValue(3)
            self.fields['body_interm_predictions'].setEnabled(feedback)
        self.fields['backend'].currentIndexChanged.connect(rules)
        self.fields['mode'].currentIndexChanged.connect(rules)
        self.fields['backbone_precision'].currentIndexChanged.connect(rules)
        rules()
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        for label,slot in [('导入方案',self.load),('导出方案',self.save),('应用并预热',self.apply)]:
            button=QtWidgets.QPushButton(label);button.clicked.connect(slot);row.addWidget(button)
        self.note=QtWidgets.QLabel('先选择配置。INT8 仅支持 Fast 身体＋TensorRT 骨干；384 沿用量化尺度，未重新校准，可能存在精度损失。FP16 为默认对照。')
        self.note.setWordWrap(True);layout.addWidget(self.note)
        from .ui_readability import make_readable
        make_readable(self, scroll_dialog=True)

    def config(self):
        data=dict(self.base_config)
        for key,w in self.fields.items():
            data[key]=(w.currentData() if isinstance(w,QtWidgets.QComboBox) else w.isChecked() if isinstance(w,QtWidgets.QCheckBox) else w.value())
        return data

    def load(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入方案','','JSON (*.json)')
        if not path:return
        try:
            data=json.loads(Path(path).read_text());data=data.get('config',data)
            # Use a fresh dialog so importing never mutates the active model.
            dialog=SAM3DDialog(self,dict(studio=self.root.text(),config=data))
            if dialog.exec():self.settings=dialog.settings;self.accept()
        except (ValueError,OSError,TypeError) as exc:self.note.setText(str(exc))

    def save(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存方案','','JSON (*.json)')
        if path:
            try:Path(path).write_text(json.dumps(self.config(),ensure_ascii=False,indent=2))
            except OSError as exc:self.note.setText(str(exc))

    def apply(self):
        try:
            root=str(Path(self.root.text()).expanduser().resolve())
            result=subprocess.run([sys.executable,str(Path(__file__).with_name('sam3d_config_probe.py')),root,json.dumps(self.config())],capture_output=True,text=True,timeout=15)
            if result.returncode:raise ValueError(result.stderr[-2000:])
            settings=json.loads(result.stdout);settings.update(studio=root,backend='sam3d',model='sam3d',imgsz=settings['config']['image_size'])
            self.settings=settings;self.accept()
        except (ValueError,OSError,subprocess.TimeoutExpired) as exc:self.note.setText(str(exc))
