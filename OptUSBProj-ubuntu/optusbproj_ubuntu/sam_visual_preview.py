"""Read-only full-rotation SAM -> fixed-size STL preview; never feeds PoseEngine."""
import json
import time
from pathlib import Path
import numpy as np
from .skeleton import PARTS, transform

JOINTS={'pelvis':1,'torso':37,'head':113,
        'left_thigh':2,'left_calf':3,'left_foot':4,
        'right_thigh':18,'right_calf':19,'right_foot':20,
        'left_upper_arm':75,'left_forearm':76,'left_hand':78,
        'right_upper_arm':39,'right_forearm':40,'right_hand':42}
GROUPS={
    '骨盆／躯干':('pelvis','torso'), '头部':('head',),
    '左臂／手':('left_upper_arm','left_forearm','left_hand'),
    '右臂／手':('right_upper_arm','right_forearm','right_hand'),
    '左腿／脚（需全身入镜）':('left_thigh','left_calf','left_foot'),
    '右腿／脚（需全身入镜）':('right_thigh','right_calf','right_foot'),
}
F=np.diag([1.,-1.,-1.])  # MHR native global -> model CV, positions already flipped upstream.


def rotations(estimate):
    r=np.asarray(estimate.diagnostics['raw_mhr127_rotations'],float)
    if r.shape!=(127,3,3) or not np.isfinite(r).all():raise ValueError('缺少有效 MHR127 完整旋转')
    if not np.allclose(r@r.transpose(0,2,1),np.eye(3),atol=1e-3) or np.any(np.linalg.det(r)<.99):
        raise ValueError('MHR 旋转不属于 SO(3)')
    return F@r


def reference(estimate):
    r=rotations(estimate)
    p=np.asarray(estimate.diagnostics['raw_mhr70'],float)
    left=p[5]-p[6]
    if np.linalg.norm(left)<1e-5:raise ValueError('参考肩轴退化')
    left/=np.linalg.norm(left)
    up=(p[5]+p[6]-p[9]-p[10]);up-=left*(up@left)
    if np.linalg.norm(up)<1e-5:raise ValueError('参考躯干方向退化')
    up/=np.linalg.norm(up)
    c=np.stack([np.cross(left,up),left,up])
    if not np.isfinite(c).all():raise ValueError('参考肩轴退化')
    return r,c


def transforms(estimate, ref, rotation_filter=None, enabled_parts=None):
    r=rotations(estimate);r0,c=ref
    enabled=set(JOINTS) if enabled_parts is None else set(enabled_parts)
    if enabled-set(JOINTS):raise ValueError('未知 STL 部位')
    absolute={key:c@r[j]@r0[j].T@c.T for key,j in JOINTS.items() if key in enabled}
    if rotation_filter is not None and absolute:
        values=rotation_filter.update(np.stack(list(absolute.values())),estimate.captured_mono_ns)
        absolute=dict(zip(absolute,values))
    world=[];rots=[]
    for part in PARTS:
        parent=np.eye(3) if part.parent is None else rots[part.parent]
        a=absolute.get(part.key,parent)
        local=transform(parent.T@a,part.offset)
        world.append(local if part.parent is None else world[part.parent]@local)
        rots.append(a)
    return world


def add_visual_controls(window, layout):
    from PySide6 import QtWidgets
    from .sam_pose_runtime import SamPoseRuntime
    window.sam_pose_runtime = SamPoseRuntime()
    from .sam_hand_imu import SamHandImuRuntime
    window.sam_hand_imu_runtime = SamHandImuRuntime(window.sam_pose_runtime, window.engine)
    window.motion_source = "imu"
    def check_context(*, allow_instanthmr=False):
        if window.replay_mode: return '回放不能驱动机器人'
        if window.vision_metadata.get('backend') == 'instanthmr' and not allow_instanthmr:
            return '当前控制入口不支持 InstantHMR；请选择 SAM'
        if window.motion_source not in ('sam', 'sam_hand_imu'): return '姿态来源已切换'
        if not window.rgbd_pose_enabled.isChecked(): return '视觉观测已暂停'
        if window.sam_pose_runtime.epoch != window.vision_epoch: return '视觉会话变化，请重新采集参考'
        return None
    window.sam_pose_runtime.context_check = check_context
    row=QtWidgets.QHBoxLayout()
    tau=QtWidgets.QDoubleSpinBox();tau.setRange(0,120);tau.setDecimals(2);tau.setValue(3);tau.setSuffix(' s')
    rate=QtWidgets.QDoubleSpinBox();rate.setRange(.01,3600);rate.setDecimals(2);rate.setValue(3);rate.setSuffix(' °/s')
    row.addWidget(QtWidgets.QLabel('航偏时间常数（0=无指数平滑）'));row.addWidget(tau)
    row.addWidget(QtWidgets.QLabel('航偏最大补偿速度'));row.addWidget(rate)
    apply=QtWidgets.QPushButton('应用纠偏参数');row.addWidget(apply);layout.addLayout(row)
    path=window.settings_path.with_name('sam_heading_dynamics.json')
    try:
        data=(getattr(window.source, 'manifest', {}).get('heading_dynamics',{}) if window.replay_mode else json.loads(path.read_text()))
        window.live_fusion.set_dynamics(data.get('tau_s',3),data.get('max_rate_deg_s',3))
        tau.setValue(window.live_fusion.tau_s);rate.setValue(window.live_fusion.max_rate_deg_s)
    except (OSError,ValueError,TypeError):pass
    def change():
        try:
            window.live_fusion.set_dynamics(tau.value(),rate.value())
            if not window.replay_mode:
                path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(dict(tau_s=tau.value(),max_rate_deg_s=rate.value())))
                temporary.replace(path)
            window.statusBar().showMessage('航偏参数已应用；积分与标定保持不变')
        except (OSError,ValueError) as exc:QtWidgets.QMessageBox.warning(window,'纠偏参数',str(exc))
    apply.clicked.connect(change)
    button=QtWidgets.QPushButton('视觉全身 → STL 预览／视觉参考配置')
    window.sam_preview_button = button
    layout.addWidget(button);window.sam_stl_window=None
    def show():
        if window.sam_stl_window is None:window.sam_stl_window=Preview(window)
        window.sam_stl_window.show();window.sam_stl_window.raise_()
    button.clicked.connect(show)


from PySide6 import QtWidgets, QtCore
class Preview(QtWidgets.QDialog):
    def __init__(self, owner):
        super().__init__(owner);self.owner=owner
        if not hasattr(owner, "sam_pose_runtime"):
            from .sam_pose_runtime import SamPoseRuntime
            owner.sam_pose_runtime=SamPoseRuntime()
        self.runtime=owner.sam_pose_runtime;self.ref=None;self.stamp=None;self.capture_deadline=None
        self.rotation_filter=None
        self.setWindowTitle('视觉全身 · 固定尺寸 STL · 原地预览');self.resize(850,850)
        layout=QtWidgets.QVBoxLayout(self)
        self.status=QtWidgets.QLabel('站直、面向相机、双腿伸直、双臂自然下垂后采集参考；腿部默认关闭，启用前请全身入镜。骨盆位置固定，无需 IMU。');self.status.setWordWrap(True);layout.addWidget(self.status)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.capture_delay=QtWidgets.QDoubleSpinBox();self.capture_delay.setRange(0,60);self.capture_delay.setValue(3);self.capture_delay.setSuffix(' 秒准备时间')
        row.addWidget(self.capture_delay)
        self.capture_button=QtWidgets.QPushButton('倒计时采集自然下垂参考');row.addWidget(self.capture_button);self.capture_button.clicked.connect(self.start_capture)
        self.cancel_button=QtWidgets.QPushButton('取消采集');row.addWidget(self.cancel_button);self.cancel_button.setEnabled(False);self.cancel_button.clicked.connect(self.cancel_capture)
        filter_row=QtWidgets.QHBoxLayout();layout.addLayout(filter_row)
        self.filter_enabled=QtWidgets.QCheckBox('旋转 One Euro 防抖');self.filter_enabled.setChecked(True);filter_row.addWidget(self.filter_enabled)
        self.filter_controls=[]
        from .rotation_one_euro import DEFAULT_ROTATION_FILTER
        for (label,low,high),value in zip(
                [('最低截止 Hz',.01,20.),('速度响应 β',0.,20.),('速度截止 Hz',.01,20.)],
                DEFAULT_ROTATION_FILTER):
            filter_row.addWidget(QtWidgets.QLabel(label))
            spin=QtWidgets.QDoubleSpinBox();spin.setRange(low,high);spin.setDecimals(2);spin.setSingleStep(.1);spin.setValue(value)
            filter_row.addWidget(spin);self.filter_controls.append(spin)
            spin.valueChanged.connect(self.reset_filter)
        defaults=QtWidgets.QPushButton('恢复默认');filter_row.addWidget(defaults);defaults.clicked.connect(self.filter_defaults)
        filter_help=QtWidgets.QGroupBox('防抖调节建议（每次只改一项）')
        help_layout=QtWidgets.QVBoxLayout(filter_help)
        for text in (
            '静止仍抖 → 降低“最低截止”，如 1.0 → 0.5 Hz：静止与慢动作更稳；代价是跟随延迟增加，慢动作更容易拖尾。',
            '快速挥手明显拖尾 → 增大“速度响应 β”，如 0.5 → 1.0：快速动作更跟手；代价是运动时平滑减弱，可能放过更多抖动。',
            '刚开始运动时反应慢 → 增大“速度截止”，如 1.0 → 2.0 Hz：更快识别动作加速；代价是角速度估计更易受噪声影响，平滑强度可能波动。',
            'Hz 是滤波截止频率，不是相机帧率。若同时开启启动配置中的 One Euro MHR 骨架滤波，平滑与延迟会叠加。',
        ):
            hint=QtWidgets.QLabel(text);hint.setWordWrap(True)
            hint.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,QtWidgets.QSizePolicy.Policy.Minimum)
            help_layout.addWidget(hint)
        layout.addWidget(filter_help)
        self.filter_enabled.toggled.connect(self.reset_filter)
        self.reset_filter()
        group_grid=QtWidgets.QGridLayout();layout.addLayout(group_grid);self.group_checks={}
        for i,(label,keys) in enumerate(GROUPS.items()):
            check=QtWidgets.QCheckBox(label);check.setChecked('腿' not in label)
            group_grid.addWidget(check,i//3,i%3);self.group_checks[label]=check
            check.toggled.connect(self.groups_changed)
        self.axes_enabled=QtWidgets.QCheckBox('显示各部位坐标轴（便于检查手腕朝向）')
        layout.addWidget(self.axes_enabled);self.axes_enabled.toggled.connect(self.toggle_axes)
        from pyvistaqt import QtInteractor
        import pyvista as pv
        from .gui import MODEL_DIR
        self.plotter=QtInteractor(self);layout.addWidget(self.plotter.interactor)
        self.actors=[];self.axis_actors=[]
        from .gui import _axis_triad
        triad=_axis_triad(.10)
        for part in PARTS:
            mesh=pv.read(MODEL_DIR/part.mesh);mesh.points*=.001
            self.actors.append(self.plotter.add_mesh(mesh,color=part.color))
            axis=self.plotter.add_mesh(triad,scalars='axis_rgb',rgb=True,lighting=False,show_scalar_bar=False,pickable=False)
            axis.SetVisibility(False);self.axis_actors.append(axis)
        self.plotter.set_background('#1a1d23');self.plotter.camera_position=[(2.5,0,.15),(0,0,.15),(0,0,1)]
        self.plotter.reset_camera()
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.check_age);self.timer.start(250)
    @property
    def ref(self): return self.runtime.ref
    @ref.setter
    def ref(self, value): self.runtime.ref=value
    @property
    def rotation_filter(self): return self.runtime.rotation_filter
    @rotation_filter.setter
    def rotation_filter(self, value): self.runtime.rotation_filter=value
    def enabled_parts(self):
        return {key for label,check in self.group_checks.items() if check.isChecked() for key in GROUPS[label]}
    def groups_changed(self,*args):
        self.runtime.active=self.enabled_parts()
        self.reset_filter()
        e=self.owner.last_pose_estimate
        if e is not None and self.ref is not None:self.consume(e)
    def toggle_axes(self, visible):
        for actor in self.axis_actors:actor.SetVisibility(visible)
        self.plotter.render()
    def filter_defaults(self):
        from .rotation_one_euro import DEFAULT_ROTATION_FILTER
        for spin,value in zip(self.filter_controls,DEFAULT_ROTATION_FILTER):
            spin.blockSignals(True);spin.setValue(value);spin.blockSignals(False)
        self.filter_enabled.setChecked(True);self.reset_filter()
    def reset_filter(self, *args):
        if hasattr(self, "group_checks"): self.runtime.active=self.enabled_parts()
        self.runtime.reset()
        from .rotation_one_euro import RotationOneEuro
        self.rotation_filter=(RotationOneEuro(*(spin.value() for spin in self.filter_controls))
                              if self.filter_enabled.isChecked() else None)
    def filter_config(self):
        return dict(enabled=self.filter_enabled.isChecked(),active_parts=sorted(self.enabled_parts()),root_translation='fixed',mapping_version='mhr127-stl15-v1',algorithm='so3-one-euro-v1',angular_speed_unit='rad/s',max_gap_s=.5,
                    **dict(zip(('min_cutoff_hz','beta','d_cutoff_hz'),[s.value() for s in self.filter_controls])))
    def showEvent(self,event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0,self.fit_view)
    def fit_view(self):
        self.plotter.reset_camera();self.plotter.camera.zoom(.8);self.plotter.render()
    def start_capture(self):
        self.capture_deadline=time.monotonic_ns()+int(self.capture_delay.value()*1e9)
        self.capture_epoch=getattr(self.owner.last_pose_estimate,'diagnostics',{}).get('vision_epoch')
        self.capture_button.setEnabled(False);self.capture_delay.setEnabled(False);self.cancel_button.setEnabled(True)
        self.owner._render_dirty = True
        self.check_age()
    def cancel_capture(self):
        self.capture_deadline=None
        self.capture_button.setEnabled(True);self.capture_delay.setEnabled(True);self.cancel_button.setEnabled(False)
        self.owner._render_dirty = True
        self.status.setText('采集已取消；原视觉参考保留')
    def capture(self):
        try:
            e=self.owner.last_pose_estimate
            if e is None or (not self.owner.replay_mode and time.monotonic_ns()-e.captured_mono_ns>1e9):raise ValueError('等待新鲜视觉结果')
            self.runtime.bind(e);self.runtime.active=self.enabled_parts();self.epoch=self.runtime.epoch;self.reset_filter();self.consume(e)
        except (KeyError,ValueError,TypeError) as exc:self.status.setText(str(exc))
    def consume(self,e):
        if self.capture_deadline is not None:self.check_age()
        if self.ref is None:return
        try:
            if e.diagnostics.get('vision_epoch')!=self.epoch:
                self.reset_filter();raise ValueError('模型会话变化，请重新采集视觉参考')
            if not self.owner.replay_mode and time.monotonic_ns()-e.captured_mono_ns>1e9:raise ValueError('视觉结果过期，保持末次姿态')
            began=time.perf_counter()
            matrices=self.runtime.update(e)
            if self.runtime.error: raise ValueError(self.runtime.error)
            # Derived preview output stays separate from raw SAM predictions.
            e.diagnostics['sam_stl_preview']=dict(config=self.filter_config(),source_ns=e.captured_mono_ns,
                reference_camera_to_model=self.ref[1].tolist(),
                reference_rotations={key:self.ref[0][j].tolist() for key,j in JOINTS.items()},
                rotations={p.key:matrices[i][:3,:3].tolist() for i,p in enumerate(PARTS) if p.key in JOINTS},
                filter_and_fk_ms=(time.perf_counter()-began)*1000)
            for actor,axis,matrix in zip(self.actors,self.axis_actors,matrices):
                actor.user_matrix=matrix;axis.user_matrix=matrix
            self.plotter.render();self.stamp=e.captured_mono_ns
            model = 'InstantHMR' if e.diagnostics.get('observation_source') == 'instanthmr' else '纯 SAM'
            if self.capture_deadline is None:self.status.setText(model+' 全身，启用 '+str(len(self.enabled_parts()))+'/15 部位；骨盆原地、固定骨长；'+('One Euro 防抖' if self.rotation_filter is not None else '原始旋转')+'；未连接真机')
        except (KeyError,ValueError,TypeError) as exc:self.status.setText(str(exc))
    def check_age(self):
        if self.capture_deadline is not None:
            remaining=(self.capture_deadline-time.monotonic_ns())/1e9
            if remaining>0:
                self.status.setText(f'采集倒计时 {remaining:.1f} 秒：请站直、双腿伸直、双臂自然下垂并保持');return
            e=self.owner.last_pose_estimate
            if e is not None and e.diagnostics.get('vision_epoch')!=self.capture_epoch:
                self.cancel_capture();self.status.setText('模型会话变化，本次采集已取消');return
            # Wait for a frame captured AFTER the preparation interval, not an
            # old inference result containing the user's mouse-clicking pose.
            if e is not None and (self.owner.replay_mode or e.captured_mono_ns>=self.capture_deadline):
                self.cancel_capture();self.capture();return
            if remaining < -3:
                self.cancel_capture();self.status.setText('倒计时后 3 秒内无新视觉帧，未更改参考，请重试');return
            self.status.setText('倒计时结束，等待新视觉帧；请保持站立中立位');return
        if self.isVisible() and self.stamp and not self.owner.replay_mode and time.monotonic_ns()-self.stamp>1e9:
            self.status.setText('视觉超过 1 秒无新结果：保持末次姿态（非当前有效姿态）')
    def closeEvent(self,event):
        if self.capture_deadline is not None:self.cancel_capture()
        self.hide();event.ignore()  # Reuse the context; released with parent application.
