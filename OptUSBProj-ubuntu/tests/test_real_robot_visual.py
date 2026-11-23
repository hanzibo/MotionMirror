"""Hybrid/visual physical-task adapter tests. Only synthetic data and PTYs."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
import pty
import time
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from PySide6.QtWidgets import QApplication, QWidget, QMessageBox
import numpy as np
import test_sam_hand_imu as hybrid_fixture
from optusbproj_ubuntu.real_robot_arm_gui import RealRobotModesDialog
from optusbproj_ubuntu.real_robot_source import input_deadline, read_visual_sample
from optusbproj_ubuntu.real_robot_shared import SharedArmIK
from optusbproj_ubuntu.real_robot_arm import ArmLimits
from optusbproj_ubuntu.real_robot_protocol import encode, decode
from optusbproj_ubuntu.real_robot_transport import ElbowSerialWorker
from optusbproj_ubuntu.real_robot_recording import Recorder
from optusbproj_ubuntu.scene_robot_state import StaleImuInput
from optusbproj_ubuntu.sam_pose_runtime import SamFrameUnavailable

APP = QApplication.instance() or QApplication([])
BASE = encode([90.]*15,[0]*10)


def wait_for(condition, timeout=8):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        APP.processEvents()
        if condition(): return
        time.sleep(.003)
    raise AssertionError('offline visual chain timed out')


class VisualPhysicalTests(unittest.TestCase):
    def setUp(self):
        fixture=hybrid_fixture.HybridTests(); fixture.setUp()
        self.visual, self.e, self.engine, self.runtime = fixture.visual, fixture.e, fixture.engine, fixture.runtime
        self.runtime.capture()
        self.viewer=QWidget();v=self.viewer
        v.engine=self.engine;v.replay_mode=False;v.motion_source='sam_hand_imu'
        v.sam_hand_imu_runtime=self.runtime;v.sam_pose_runtime=self.visual
        self.dialog=RealRobotModesDialog(v);self.dialog.timer.stop()
        self.dialog.mode_select.setCurrentIndex(3)
        for row in self.dialog.right_axis_rows:row[0].setChecked(True)

    def tearDown(self):
        d=self.dialog
        if d.dry_run.running:
            d.dry_run.stop();wait_for(lambda:not d.dry_run.running)
        d._disconnect();wait_for(lambda:d.worker is None and d.ik_worker is None)
        d.close();self.viewer.close()

    def refresh(self):
        self.e.captured_mono_ns=time.monotonic_ns();self.visual.update(self.e)
        for side in ('left','right'):self.engine.received_at[side]=time.monotonic()

    def test_only_two_hand_imus_shared_modes_and_pure_visual_without_imus(self):
        d=self.dialog;d._poll()
        self.assertIsNotNone(d.arm_sample)
        self.assertEqual(set(d.arm_ages),{'left_hand','right_hand'})
        self.assertEqual(d._task_config()['scale'],'segments')
        d.mode_select.setCurrentIndex(1)
        with self.assertRaisesRegex(ValueError,'同源'):d._read_arm_sample()
        d.mode_select.setCurrentIndex(2)
        data,_,payload=d._read_arm_sample()
        self.assertIn('hand',payload)
        self.viewer.motion_source='sam';d._poll()
        self.assertIsNotNone(d.arm_sample);self.assertEqual(d.arm_ages,{})
        self.viewer.replay_mode=True
        with self.assertRaisesRegex(ValueError,'回放'):d._read_arm_sample()

    def test_original_camera_expiry_is_not_renewed_by_new_imu_or_ik(self):
        sample={'source_kind':'sam_hand_imu','at':9.8,'device_ages_ms':{'left_hand':10}}
        self.assertAlmostEqual(input_deadline(sample,10),10.05)
        sample['device_ages_ms']['left_hand']=240
        self.assertAlmostEqual(input_deadline(sample,10),10.01)
        sample['device_ages_ms']['left_hand']=0
        self.assertAlmostEqual(input_deadline(sample,10.02),10.05)
        self.assertLess(input_deadline(sample,10.06),10.06)
        self.assertAlmostEqual(input_deadline(dict(at=10,device_ages_ms={'A':100}),10),10.15)
        for bad in (float('nan'),float('inf'),251,-101):
            with self.assertRaises(ValueError):input_deadline(dict(sample,device_ages_ms={'H':bad}),10)
        with self.assertRaises(ValueError):input_deadline(dict(sample,at=float('nan')),10)

    def test_demo_hold_keeps_the_last_palm_and_only_the_camera_deadline(self):
        d = self.dialog
        hold = d.task_widgets['hold_stale_hands']
        self.assertFalse(hold.isChecked())
        self.refresh()
        before, strict_signature, _ = d._read_arm_sample()
        self.engine.received_at['right'] -= 60
        with self.assertRaises(StaleImuInput):
            d._read_arm_sample()

        hold.setChecked(True)
        held, demo_signature, _ = d._read_arm_sample()
        self.assertNotEqual(strict_signature, demo_signature)
        self.assertEqual(held['held_hands'], ['right'])
        self.assertGreater(held['device_ages_ms']['right_hand'], 60_000)
        np.testing.assert_allclose(held['sides']['right']['hand'], before['sides']['right']['hand'])
        self.assertAlmostEqual(input_deadline(held), held['at'] + .25)

        self.refresh()
        recovered, recovered_signature, _ = d._read_arm_sample()
        self.assertEqual(demo_signature, recovered_signature)
        self.assertEqual(recovered['held_hands'], [])
        self.e.captured_mono_ns -= 1_000_000_000
        with self.assertRaises(StaleImuInput):
            d._read_arm_sample()

    def test_reference_and_configuration_changes_invalidate_signature(self):
        d=self.dialog;_,sig,_=d._read_arm_sample()
        self.refresh();self.assertEqual(sig,d._read_arm_sample()[1])
        self.runtime.capture();self.assertNotEqual(sig,d._read_arm_sample()[1])
        _,sig,_=d._read_arm_sample()
        d.task_widgets['scale'].setCurrentIndex(1)
        self.assertNotEqual(sig,d._read_arm_sample()[1])
        self.engine.epochs['left']='changed'
        with self.assertRaisesRegex(ValueError,'参考'):d._read_arm_sample()

    def test_demo_rejects_invalid_fast_frame_before_the_old_frame_expires(self):
        d = self.dialog
        d.task_widgets['hold_stale_hands'].setChecked(True)
        self.e.diagnostics['sam_single_person'] = True
        self.refresh()
        invalid_ns = self.e.captured_mono_ns + 1
        self.assertTrue(self.visual.note_unavailable(self.visual.epoch, invalid_ns, '多人'))
        with self.assertRaisesRegex(SamFrameUnavailable, '多人'):
            d._read_arm_sample()
        self.refresh()
        self.assertFalse(self.visual.note_unavailable(self.visual.epoch, invalid_ns, '迟到的多人结果'))
        sample, _, _ = d._read_arm_sample()
        self.assertTrue(sample['sam_single_person'])
        self.e.captured_mono_ns -= 500_000_000
        with self.assertRaisesRegex(SamFrameUnavailable, '过期'):
            d._read_arm_sample()

    def test_same_scene_objective_and_seed_gives_same_command(self):
        d=self.dialog;sample,_,_=d._read_arm_sample()
        limits=ArmLimits(enabled=(True,)*6)
        config=d._task_config()
        solver=SharedArmIK(BASE,limits,task_config=config,offset={'enabled':True,'axis':'z','degrees':90})
        human=sample['sides']['left']
        request=dict(config,sides={'left':deepcopy(human)},palm_offsets={'left':solver.offset})
        expected=solver.solver.solve(request,{'left':solver.previous.copy()},100,100,1,
                                     step_override=np.full(6,2*np.pi))
        actual=solver.solve(human)
        np.testing.assert_allclose(actual['target'],limits.to_command(expected.targets['left']),atol=1e-8)

    def test_scene_configuration_copy_and_process_descriptor_preserve_task(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QComboBox, QCheckBox, QDoubleSpinBox
        from jetson_teleop.process_ik import describe
        scene=SimpleNamespace()
        for key,value in [('task','vectors'),('scale','uniform'),('solver_mode','joint')]:
            widget=QComboBox();widget.addItem(value,value);setattr(scene,key,widget)
        scene.segment_orientation=QCheckBox();scene.segment_orientation.setChecked(True)
        scene.segment_weight=QDoubleSpinBox();scene.segment_weight.setValue(0)
        scene.lhand=QCheckBox();scene.rhand=QCheckBox();scene.lhand.setChecked(True)
        offsets={'left':dict(enabled=True,axis='y',degrees=30),
                 'right':dict(enabled=True,axis='z',degrees=-90)}
        scene.palm_offsets=lambda:offsets
        self.viewer.scene_robot_dialog=scene
        d=self.dialog;d._copy_task_config()
        self.assertEqual(d._task_config(),dict(task='vectors',scale='uniform',solver_mode='joint',
                                              segment_orientation=False,segment_weight=0))
        self.assertEqual(d._palm_offset(),offsets['left'])
        self.assertEqual(d._right_offset(),offsets['right'])
        self.assertTrue(d.shared_palm.isChecked());self.assertFalse(d.right_options[0].isChecked())
        solver=d._new_shared_solver(BASE,d._limits())
        spec=describe(solver)
        for raw in spec['arms'].values():self.assertEqual(raw['task_config'],d._task_config())

    def test_dry_run_never_connects_or_calls_transport_and_saves_pipeline(self):
        d=self.dialog
        with tempfile.TemporaryDirectory() as tmp, patch('optusbproj_ubuntu.real_robot_dry_run.Recorder',
                side_effect=lambda _:Recorder(Path(tmp)/'events.jsonl')), patch(
                'optusbproj_ubuntu.real_robot_gui.ElbowSerialWorker') as uart:
            from PySide6.QtCore import QTimer
            updater=QTimer();updater.setInterval(20);updater.timeout.connect(self.refresh)
            self.refresh();updater.start()
            try:
                d.dry_run.start()
                self.assertTrue(d.dry_run.running)
                results=[];d.dry_run.worker.result.connect(results.append)
                d._connect();uart.assert_not_called()
                d._start();self.assertFalse(d.busy)
                wait_for(lambda:bool(results))
            finally:
                updater.stop();d.dry_run.stop()
            wait_for(lambda:not d.dry_run.running)
            rows=[json.loads(line) for line in (Path(tmp)/'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(r['event']=='dry_run_input' and r['timing']['source_kind']=='sam_hand_imu' for r in rows))
            self.assertTrue(any(r['event']=='dry_run_ik' and 'captured_mono_ns' in r['timing']['pipeline'] for r in rows))
            uart.assert_not_called();self.assertIsNone(d.worker)

    def test_cancel_process_preparation_never_reserves_output(self):
        from unittest.mock import Mock
        d=self.dialog
        self.refresh();d._poll()
        d.arm_capture=(d.arm_sample[0],time.monotonic(),d.arm_sample[2])
        d.worker=Mock(active=False, pending_start=None, quit_requested=False)
        d.worker.return_snapshot.return_value=(None,None,False)
        d.connected=True;d.origin=d.last_frame=BASE;d.safety.setChecked(True)
        try:
            d.process_start.begin(False)
            initial=d.ik_worker
            self.assertTrue(d.stop_button.isEnabled())
            d.stop_button.click()
            wait_for(lambda:d.ik_worker is None)
            d.worker.begin_control.assert_not_called()
            self.assertFalse(d.busy)
            if initial.solver is not None:self.assertFalse(initial.solver.process.is_alive())
        finally:
            d.worker=None;d.connected=False

    def test_virtual_uart_hybrid_follow_and_visual_loss_brakes_despite_fresh_imus(self):
        self._virtual_uart_visual_loss(demo=False)

    def test_virtual_uart_demo_holds_then_recovers_single_person(self):
        self._virtual_uart_visual_loss(demo=True)

    def _virtual_uart_visual_loss(self, *, demo):
        d=self.dialog;master,slave=pty.openpty()
        self.e.diagnostics['sam_single_person'] = True
        d.task_widgets['hold_stale_hands'].setChecked(demo)
        updater=__import__('PySide6.QtCore',fromlist=['QTimer']).QTimer()
        updater.setInterval(20);updater.timeout.connect(self.refresh)
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.object(QMessageBox,'warning',return_value=QMessageBox.Yes):
                for rows in (d.axis_rows,d.right_axis_rows):
                    for row in rows:row[0].setChecked(False)
                    rows[3][0].setChecked(True)
                d.shared_palm.setChecked(False);d.right_options[0].setChecked(False)
                w=ElbowSerialWorker(os.ttyname(slave),Recorder(Path(tmp)/'control.jsonl'),d)
                d.worker=w
                w.ready.connect(d._ready);w.progress.connect(d._progress)
                w.sent.connect(d._sent);w.failed.connect(d._failed);w.finished.connect(d._finished)
                writes=[];w.sent.connect(writes.append)
                updater.start();d.timer.start();w.start();wait_for(lambda:d.connected)
                d.origin=d.last_frame=BASE;d.safety.setChecked(True)
                wait_for(lambda:len(d.arm_history)>28)
                d._capture();self.assertIsNotNone(d.arm_capture)
                d._start();wait_for(lambda:d.busy)
                wait_for(lambda:d.shared_phase=='await_confirmation')
                d._confirm_follow();wait_for(lambda:d.shared_phase=='following')
                self.assertEqual(writes[0],BASE)
                # Keep high-frequency hands fresh while freezing camera capture time.
                updater.timeout.disconnect(self.refresh)
                updater.timeout.connect(lambda:[self.engine.received_at.__setitem__(s,time.monotonic()) for s in ('left','right')])
                if demo:
                    self.assertTrue(self.visual.note_unavailable(self.visual.epoch, time.monotonic_ns(), '多人'))
                    d.on_sam_frame_unavailable('多人')
                    wait_for(lambda:bool(w.last_state and w.last_state.get('visual_stopped')))
                    held_frame = writes[-1]
                    until = time.monotonic() + .65
                    first_hold_frame = len(writes)
                    wait_for(lambda:time.monotonic() >= until)
                    self.assertTrue(d.busy and d.safety.isChecked(), (w.input_snapshot(), d.status.text()))
                    self.assertGreater(len(writes), first_hold_frame)
                    self.assertTrue(all(frame == held_frame for frame in writes[first_hold_frame:]))
                    updater.timeout.connect(self.refresh)
                    wait_for(lambda:w.input_snapshot()['mode'] == 'active')
                    d._pause('用户暂停')
                wait_for(lambda:not d.busy and d.ik_worker is None)
                self.assertFalse(d.safety.isChecked())
                for frame in writes:
                    q,f=decode(frame)
                    self.assertEqual([v for i,v in enumerate(q) if i not in (3,9)],[90.]*13)
                    self.assertEqual(f,[0]*10)
                d._disconnect();wait_for(lambda:d.worker is None)
                rows=[json.loads(line) for line in (Path(tmp)/'control.jsonl').read_text().splitlines()]
                self.assertTrue(any(r['event']=='arm_ik' and r['timing']['input_timing']['source_kind']=='sam_hand_imu' for r in rows))
                events = {r['event'] for r in rows}
                if demo:
                    self.assertTrue({'visual_hold_started', 'visual_hold_recovered'} <= events)
                    self.assertNotIn('input_timeout', events)
                else:
                    self.assertIn('input_timeout', events)
                self.assertTrue(any(r['event']=='paused' for r in rows))
        finally:
            updater.stop();d.timer.stop();d._disconnect()
            wait_for(lambda:d.worker is None and d.ik_worker is None)
            os.close(master);os.close(slave)
