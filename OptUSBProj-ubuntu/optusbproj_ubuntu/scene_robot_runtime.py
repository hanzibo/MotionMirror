"""Qt-free runtime orchestration with injected callbacks and clock.

The GUI owns PoseEngine; this runtime reads copied snapshots only.
"""
import time
import numpy as np
from .pose import PoseEngine
from .scene_robot_state import dispatch_reason, cycle_wait_ms
from .scene_robot_solver import SceneSolver
from .scene_robot_session import SceneSession
from .scene_robot_log import SceneLog, SceneDiagnostics
from .scene_demo_motion import SceneDemoMotion
from .wrist_diagnostics import WristDiagnostics
from .x1_live import MAX_JOINT_STEP_DEG, MAX_JOINT_SPEED_DEG_S, NOMINAL_TICK_S


class SceneRuntime:
    def __init__(self, port, mailbox, speed, angle, logging, wrist_speed,
                 hand_mailbox, report, failed, interrupted, sleep_ms, *,
                 bridge_factory=None, clock=time.monotonic, log_folder=None, wait_update=None):
        self.wait_update = wait_update
        self.port, self.mailbox, self.speed, self.angle = port, mailbox, speed, angle
        self.logging, self.wrist_speed, self.hand_mailbox = logging, wrist_speed, hand_mailbox
        self.report, self.failed = report, failed
        self.interrupted, self.sleep_ms = interrupted, sleep_ms
        self.bridge_factory, self.clock, self.log_folder = bridge_factory, clock, log_folder

    def run(self):
        log = None
        solver = None
        session = SceneSession(
            self.port, self.mailbox, self.hand_mailbox, self.report,
            self.interrupted, self.sleep_ms, bridge_factory=self.bridge_factory,
            clock=self.clock)
        try:
            C, previous = session.connect(self.angle)
            models = session.models
            human_rest = PoseEngine().transforms(include_natural=False)
            solver = SceneSolver(models, C, human_rest, clock=self.clock)
            solver.cancelled = self.interrupted
            config={'scene':session.bridge.data,'axes':C.tolist(),'neutral':{s:m.neutral.tolist() for s,m in models.items()},
                    'preview_limits':{s:[m.lower.tolist(),m.upper.tolist()] for s,m in models.items()},
                    'speed_deg_s':self.speed,'wrist_speed_deg_s':self.wrist_speed,
                    'joint_speed_limits_deg_s':[self.speed]*4+[self.wrist_speed]*2,
                    'demo_acceleration_deg_s2':[2*self.speed]*4+[2*self.wrist_speed]*2,
                    'joint_step_caps_deg':[MAX_JOINT_STEP_DEG]*4+
                        [MAX_JOINT_STEP_DEG*self.wrist_speed/MAX_JOINT_SPEED_DEG_S]*2,
                    'scheduling':{'snapshot':'visual_result_and_50ms_timer',
                                  'worker':'latest_slot_condition_wakeup',
                                  'min_arm_send_interval_s':NOMINAL_TICK_S,
                                  'max_ik_lead_s':.04},'version':2}
            log = SceneLog(self.logging, config, folder=self.log_folder)
            session.log = log
            self.report({'connected':True,'angles':previous,'axes':C,'config':config,
                         'log':str(log.path) if log.path else None})
            last=self.clock(); last_read=last
            last_send=None
            ik_lead=0.
            demo_motion = None
            demo_single_person = False
            motion_generation = None
            hold_notice = None
            wrist_tracker=WristDiagnostics()
            diagnose = SceneDiagnostics(self.report, log, clock=self.clock).emit
            while not self.interrupted():
                revision=self.mailbox.token()
                # Start close enough to the next allowed send to avoid solving
                # an old snapshot far ahead of time. Read latest input afterwards.
                if last_send is not None:
                    due=last_send+NOMINAL_TICK_S-ik_lead
                    while self.clock()<due and self.mailbox.get()[0] and not self.interrupted():
                        self.sleep_ms(max(1,min(10,int((due-self.clock())*1000+.999))))
                if self.interrupted():break
                sent_this_cycle=False
                now=self.clock(); dt=max(.001,now-last);last=now
                if last_send is not None:
                    dt=max(.001,max(now,last_send+NOMINAL_TICK_S)-last_send)
                enabled,sample,generation,hold=self.mailbox.read()
                if not enabled or (hold is None and generation != motion_generation):
                    demo_motion = None
                    demo_single_person = False
                motion_generation = generation
                braking = hold is not None and demo_motion is not None and demo_motion.moving()
                fresh = enabled and sample is not None and now-sample['at'] < .25
                if hold is not None:
                    fresh = (fresh and sample.get('sam_single_person') is True
                             and sample.get('source_kind') in ('sam', 'sam_hand_imu')
                             and sample.get('source_frame_ns', 0) > hold.after_frame_ns)
                    notice = (generation, braking)
                    if notice != hold_notice:
                        hold_notice = notice
                        if braking:
                            message = 'SAM 观测中断：按仿真加速度减速'
                        elif demo_single_person:
                            message = '已保持当前关节角，等待有效单人姿态与新 IK'
                        else:
                            message = '已保持当前关节角；当前方案缺少单人确认，画面恢复后请停止并重新启动随动'
                        self.report({'visual_demo_status':message})
                        diagnose('visual_hold_braking' if braking else 'visual_hold_stopped', message, reason=hold.reason)
                if braking:
                    ik_lead = 0.
                    if last_send is not None and now < last_send+NOMINAL_TICK_S:
                        self.sleep_ms(max(1, int((last_send+NOMINAL_TICK_S-now)*1000+.999)))
                    trajectory = demo_motion.step(previous, {s:previous[s] for s in demo_motion.velocity},
                                                  braking=True)
                    if not self.interrupted() and self.mailbox.get()[2] == generation:
                        last_send = self.clock()
                        sent_this_cycle = True
                        actual = session.exchange(trajectory[0])
                        if actual is None:break
                        if self.mailbox.blocked:
                            previous = actual
                            continue
                        if any(np.max(np.abs(actual[s]-q))>1e-5 for s,q in trajectory[0].items()):
                            raise ValueError('场景未应用减速目标角度')
                        demo_motion.commit(trajectory)
                        previous = actual
                        self.report({'angles':previous,'following':False})
                elif fresh:
                    if demo_motion is None and sample.get('visual_demo'):
                        demo_motion = SceneDemoMotion(models, self.speed, self.wrist_speed)
                        demo_single_person = sample.get('sam_single_person') is True
                    solve_start=self.clock()
                    if sample.get('solver_mode') == 'curobo' and getattr(solver, 'curobo_adapter', None) is None:
                        self.report({'diagnostic':'正在后台加载并预热 cuRobo；预热期间不发送运动目标'})
                    result = solver.solve(sample, previous, self.speed, self.wrist_speed, dt)
                    targets, errors = result.targets, result.errors
                    segment_errors, side_ms = result.segment_errors, result.side_ms
                    palm_targets, relative_targets = result.palm_targets, result.relative_targets
                    step = result.step
                    solve_completed=self.clock()
                    ik_lead=min(.04,max(0.,solve_completed-solve_start))
                    # New input may wake IK early, but arm writes stay at <=20 Hz.
                    gate_started=self.clock()
                    while last_send is not None and self.clock()<last_send+NOMINAL_TICK_S:
                        active,_,current_generation=self.mailbox.get()
                        if self.interrupted() or not active or current_generation!=generation:break
                        self.sleep_ms(max(1,min(10,int((last_send+NOMINAL_TICK_S-self.clock())*1000+.999))))
                    if self.interrupted():break
                    # Re-check stop/staleness AFTER rate gating and before sending.
                    still_on,current,current_generation=self.mailbox.get()
                    finished=self.clock()
                    timing={'ik_ms':(solve_completed-solve_start)*1000,
                            'send_gate_wait_ms':(finished-gate_started)*1000,'side_ik_ms':side_ms,
                            'input_age_at_solve_ms':(solve_start-sample['at'])*1000,
                            'freshness_budget_at_solve_ms':(.25-(solve_start-sample['at']))*1000,
                            'snapshot_age_ms':(finished-sample['at'])*1000,
                            'latest_snapshot_age_ms':None if current is None else (finished-current['at'])*1000,
                            'device_ages_ms':sample.get('device_ages_ms',{}),'gui_interval_ms':sample.get('gui_interval_ms')}
                    reason=dispatch_reason(still_on,generation,current_generation,current,sample,finished)
                    from .scene_pipeline import solve_pipeline
                    pipeline = solve_pipeline(sample, solve_start, solve_completed)
                    log.write(dict(event='solve_attempt', mono_s=finished,
                                   source_frame_ns=sample.get('source_frame_ns'),
                                   outcome=reason or 'ready_to_send', pipeline=pipeline, timing=timing))
                    if reason is None:
                        trajectory = demo_motion.step(previous, targets) if demo_motion is not None else None
                        if trajectory is not None:
                            targets = trajectory[0]
                            # Planning can overlap a new hold or a user stop.
                            active, newest, current_generation = self.mailbox.get()
                            if dispatch_reason(active, generation, current_generation, newest, sample, self.clock()):
                                continue
                        rpc_start=self.clock()
                        sent_this_cycle=True
                        last_send=rpc_start
                        actual=session.exchange(targets)
                        timing['rpc_ms']=(self.clock()-rpc_start)*1000
                        if actual is None:break
                        if trajectory is not None and not self.mailbox.blocked:
                            demo_motion.commit(trajectory)
                        if self.mailbox.get()[2]!=generation:
                            previous=actual
                            wrist_tracker.reset()
                            continue
                        if any(np.max(np.abs(actual[s]-q))>1e-5 for s,q in targets.items()):
                            raise ValueError('场景未应用目标角度，请检查其他控制器')
                        readback_at=self.clock()
                        wrist={side:wrist_tracker.measure(side,sample['at'],readback_at,palm_targets[side],
                            models[side].tool_frame(actual[side])[:3,:3],actual[side],previous[side],step,
                            models[side].lower,models[side].upper,relative_targets[side]) for side in targets}
                        previous=actual
                        if hold is not None and self.mailbox.finish_visual_hold(generation):
                            hold_notice = None
                            self.report({'visual_demo_status':'单人姿态已恢复，按仿真限速和限加速度继续随动'})
                            diagnose('visual_hold_recovered', '新鲜单人 IK 已发送', source_frame_ns=sample['source_frame_ns'])
                        log.write({'mono_s':readback_at,'input_mono_s':sample['at'],
                            'source_kind':sample.get('source_kind','imu'),
                            'forearm_twist_enabled':sample.get('forearm_twist_enabled',False),
                            'forearm_twist_strength':sample.get('forearm_twist_strength',.5),
                            'forearm_twist_response':sample.get('forearm_twist_response',{}),
                            'upper_arm_share_config':sample.get('upper_arm_share_config',{}),
                            'forearm_twist':sample.get('forearm_twist',{}),
                            'source_frame_ns':sample.get('source_frame_ns'),
                            'pipeline':pipeline,
                            'target':{s:q.tolist() for s,q in targets.items()},
                            'actual':{s:q.tolist() for s,q in actual.items()},'errors':errors,
                            'task':sample.get('task','positions'),'scale':sample.get('scale','uniform'),
                            'segment_orientation':sample.get('segment_orientation',False),
                            'segment_weight':sample.get('segment_weight',.15),
                            'segment_errors_deg':segment_errors,'timing':timing,
                            'palm_offsets':sample.get('palm_offsets',{}),
                            'solver_mode':sample.get('solver_mode','staged'),
                            'wrist_diagnostics':wrist})
                        diagnose('sent','正在发送：IK %.0f ms；通信 %.0f ms；快照 %.0f ms'%(timing['ik_ms'],timing['rpc_ms'],timing['snapshot_age_ms']),**timing)
                        self.report({'angles':actual,'errors':errors,'following':True,'task':sample.get('task','positions'),
                                          'segment_errors':segment_errors,'solver_mode':sample.get('solver_mode','staged'),
                                          'wrist_diagnostics':wrist})
                    else:
                        # Hand authorization is independent of a rejected arm snapshot.
                        if self.hand_mailbox.snapshot()[0]:
                            actual=session.exchange()
                            if actual is None:break
                            previous=actual
                        messages={'sending_stopped':'发送已停止：'+self.mailbox.stop_reason,
                                  'generation_changed':'授权已改变：丢弃旧求解结果',
                                  'missing_snapshot':'没有 GUI 快照：本轮不发送',
                                  'solve_snapshot_expired':'求解快照过期：%.0f ms ≥ 250 ms；IK %.0f ms；最新快照 %s ms，本轮不发送'%(
                                      timing['snapshot_age_ms'],timing['ik_ms'],
                                      '无' if current is None else '%.0f'%timing['latest_snapshot_age_ms'])}
                        diagnose(reason,messages[reason],**timing)
                else:
                    wrist_tracker.reset()
                    if now-last_read>.2 or self.hand_mailbox.snapshot()[0]:
                        actual=session.exchange()
                        if actual is None:break
                        previous=actual;last_read=now
                        self.report({'angles':previous,'following':False})
                    if not enabled:
                        diagnose('sending_stopped','发送已停止：'+self.mailbox.stop_reason)
                    elif hold is not None:
                        diagnose('visual_hold_waiting','保持当前关节角，等待新鲜单人姿态与新 IK')
                    elif sample is None:
                        diagnose('missing_snapshot','没有 GUI 快照：保持当前角度')
                    else:
                        diagnose('gui_snapshot_expired','GUI 快照超时：%.0f ms ≥ 250 ms；等待新快照，保持当前角度'%((now-sample['at'])*1000),snapshot_age_ms=(now-sample['at'])*1000)
                if sent_this_cycle:
                    wait=max(0,int((last_send+NOMINAL_TICK_S-ik_lead-self.clock())*1000+.999))
                else:
                    wait=cycle_wait_ms(now,self.clock())
                if wait:
                    if self.wait_update is None:self.sleep_ms(wait)
                    else:self.wait_update(revision,wait/1000)
        except Exception as exc:
            if log is not None:
                log.write({'event':'failure','error':str(exc),'mono_s':self.clock()},
                          ensure_ascii=False)
            self.mailbox.set(False)
            self.hand_mailbox.stop()
            self.failed(str(exc))
        finally:
            try:
                if log is not None:
                    log.write({'event':'worker_closed','mono_s':self.clock()})
            finally:
                try:
                    if log is not None:
                        log.close()
                finally:
                    try:
                        if solver is not None: solver.close()
                    finally:
                        session.close()
