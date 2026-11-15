"""Shared gate for changes that invalidate IMU references or timing."""


def change_block_reason(window, *, include_settings=True):
    if window is None:
        return ''
    if (getattr(window, 'recorder', None) is not None or
            getattr(window, 'session', None) is not None or
            getattr(window, '_record_start_deadline', None) is not None):
        return '录制或预约期间不可修改 IMU 配置；请先结束或取消'
    for name in ('calibration_dialog', 'camera_calibration_dialog',
                 '_heading_calibration_dialog', '_visual_wearing_dialog',
                 '_combined_calibration_dialog', '_reuse_calibration_dialog',
                 'natural_hand_dialog'):
        dialog = getattr(window, name, None)
        if dialog is not None and dialog.isVisible():
            return '请先完成并关闭标定／参考采集窗口，再修改 IMU 配置'
    x1 = getattr(window, 'x1_preview_dialog', None)
    if x1 is not None and (getattr(x1, 'recorder', None) is not None or
                           vars(x1).get('sender') is not None):
        return '请先停止 X1 随动和诊断录制，再修改 IMU 配置'
    scene = getattr(window, 'scene_robot_dialog', None)
    if scene is not None and (scene.timer.isActive() or
            (getattr(scene, 'hand_mailbox', None) is not None and scene.hand_mailbox.snapshot()[0])):
        return '请先停止 CoppeliaSim 随动，再修改 IMU 配置'
    robot = getattr(window, 'real_robot_dialog', None)
    if robot is not None:
        auto = getattr(robot, 'auto_start', None)
        if (getattr(robot, 'busy', False) or getattr(robot, 'ik_worker', None) is not None or
                (auto is not None and auto.pending)):
            return '请先停止真机随动／自动流程，再修改 IMU 配置'
        worker = getattr(robot, 'worker', None)
        if worker is not None and hasattr(worker, 'hand_snapshot'):
            if any(isinstance(state, dict) and state.get('mode', 'paused') != 'paused'
                   for state in worker.hand_snapshot().values()):
                return '请先停止真机手指输出，再修改 IMU 配置'
    settings = getattr(window, 'settings_dialog', None)
    if include_settings and settings is not None and (
            settings.setting is not None or settings.calibration is not None):
        return '设备正在写入或校准；请等待完成后再修改姿态算法'
    return ''


def pending_setting_reason(window):
    settings = getattr(window, 'settings_dialog', None)
    if settings is not None and (settings.setting is not None or settings.calibration is not None):
        return '设备正在写入或校准；请等待完成后再启动或采集'
    return ''
