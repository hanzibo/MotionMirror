"""One capture, separate mounting/heading fits; never use held-out poses for fitting."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration_reuse import proper
from .camera_protocol import camera_phases
from .guided_calibration import fit_guided_arm, neutral_matrices_by_mode, reference_motion_deg
from .pose import GYRO_TILT, WEARING_CAMERA_MODES
from .calibration_options import capture_prior_weight
from .rgbd_fusion import ARM_SEGMENTS, angle_deg, gravity_alignment, load_live_series, visual_direction, unit
from .visual_wearing import PASS, REVIEW, analyze_wearing, apply_wearing_report
from .analysis_context import AnalysisContext

FORMAT = 'wt901-combined-arm-camera-calibration-v1'
PHASES = {'neutral': 'neutral', 'forward': 'forward', 'lateral': 'lateral',
          'check_forward': 'forward_repeat', 'check_neutral': 'neutral_return'}


def load_capture(session, *, context=None):
    session = Path(session)
    context = context or AnalysisContext(session)
    context.check_session(session)
    manifest = context.manifest
    guide = context.guide
    if manifest.get('error') or guide.get('status') != 'complete':raise ValueError('录制未完整结束，不能联合标定')
    parts = guide.get('participants', list(guide.get('devices', {})))
    if not parts or len(set(parts)) != len(parts) or not set(parts).issubset(ARM_SEGMENTS):raise ValueError('参与部位无效')
    origin = int(manifest['started_mono_ns']);cutoff = int(manifest['retained_until_mono_ns'])
    windows = {}
    for e in guide['events']:
        if e['phase'] == 'hold' and e.get('end_s') is not None:
            if e['step'] in windows:raise ValueError('静止窗口重复，不能确定拟合/复测数据')
            start = origin+round((e['start_s']+.5)*1e9)
            end = min(cutoff, origin+round((e['end_s']-.2)*1e9))
            if end <= start:raise ValueError('静止窗口太短')
            windows[e['step']] = (start, end)
    required = set(PHASES.values()) | {'lateral_repeat'}
    train_phases, check_phases = camera_phases(guide)
    required |= set(train_phases) | set(check_phases)
    if not required.issubset(windows):raise ValueError('缺少联合标定训练/复测窗口')
    return manifest, guide, parts, windows


def imu_wearing(session, *, prior_weight=None, context=None):
    """Reuse original guided fitter with gravity-aligned FIT poses and RAW neutral streams."""
    session = Path(session);context = context or AnalysisContext(session)
    manifest, guide, parts, windows = load_capture(session, context=context)
    prior_weight = capture_prior_weight(guide, prior_weight)
    raw = context.imu_index
    runtime = context.runtime
    report = {'format': 'wt901-combined-imu-wearing-v1', 'session': str(session.resolve()),
              'camera_epoch': manifest['camera_epoch'], 'vision_epoch': manifest.get('vision_epoch'),
              'vision_config': manifest.get('vision_config'), 'prior_weight': prior_weight, 'parts': {}}
    for part in parts:
        device = guide['devices'][part]
        try:
            neutral_ns = windows['neutral']
            mode = manifest.get('algorithm_modes_at_start', {}).get(part, GYRO_TILT)
            if mode not in WEARING_CAMERA_MODES:
                raise ValueError('联合穿戴标定需使用陀螺＋加计或 VQF')
            _, up, rows, _ = load_live_series(session, device, neutral_ns, context=context, mode=mode)
            aligned = gravity_alignment(up, [0, 0, 1]);samples = {step: [] for step in PHASES}
            reference_samples = {step: [] for step in PHASES}
            torso = manifest['assignments_at_start'].get('torso')
            for step, phase in PHASES.items():
                start, end = windows[phase]
                for row in runtime:
                    stamp = row['host_recv_mono_ns']
                    if not start <= stamp <= end or row['device_id'] not in (device, torso):continue
                    packet = raw.get((stamp, row['device_id']))
                    if packet is None:continue
                    sample = {name: float(packet[name]) for name in ('roll','pitch','yaw','gyro_x','gyro_y','gyro_z','acc_x','acc_y','acc_z')}
                    sample['received_ns'] = stamp
                    sample['orientation_by_mode'] = row['orientation_by_mode']
                    if row['device_id'] == device:
                        if row['epoch'] != rows[0]['epoch']:raise ValueError('积分参考系变化')
                        if mode not in row['orientation_by_mode']:
                            continue
                        sample['orientation_mode'] = mode
                        sample['orientation_matrix'] = (aligned @ np.asarray(row['orientation_by_mode'][mode])).tolist()
                        samples[step].append(sample)
                    else:reference_samples[step].append(sample)
            result = fit_guided_arm(part, device, samples, tuple(manifest['axis_mappings_at_start'][part]), prior_weight=prior_weight)
            entry = asdict(result)
            paired = {m: n.tolist() for m,n in neutral_matrices_by_mode(samples['neutral']).items()}
            if mode not in paired:raise ValueError('缺少采样算法的同步中立位')
            entry.update(attitude_mode=mode, neutral_matrix=paired[mode], neutral_matrices_by_mode=paired,
                         reference_epoch=rows[0]['epoch'], up_world=up.tolist())
            if torso and all(reference_samples.values()):
                motions = reference_motion_deg(reference_samples);entry['torso_motion_deg'] = motions
                if max(motions.values()) > 12:entry['status'] = '需重录';entry['warnings'].append('躯干转动超过12°')
                elif max(motions.values()) >= 5:entry['warnings'].append('提示：躯干移动超过建议5°')
            if part.endswith('forearm') and result.fit_error_deg['lateral'] >= 15:
                entry['warnings'].append('提示：前臂侧举误差≥15°，检查肘伸直和前臂旋转')
            entry['accepted'] = entry['status'] == '通过'
            report['parts'][part] = entry
        except (ValueError, KeyError) as exc:
            report['parts'][part] = {'device_id': device, 'accepted': False, 'status': '需重录', 'warnings': [str(exc)]}
    return report


def validate_camera(session, report, *, context=None):
    context = context or AnalysisContext(session)
    context.check_session(session)
    key = json.dumps(report, sort_keys=True, allow_nan=False)
    if key in context.camera_validation:
        cached = deepcopy(context.camera_validation[key])
        report.clear();report.update(cached)
        return report
    result = _validate_camera(session, report, context)
    context.camera_validation[key] = deepcopy(result)
    # Validation is idempotent. In particular, retain failed-part evidence on
    # the CLI's second validation pass instead of clearing rejection metrics.
    next_key = json.dumps(result, sort_keys=True, allow_nan=False)
    context.camera_validation[next_key] = deepcopy(result)
    return result


def _validate_camera(session, report, context):
    """Independent repeat/return observation tests, not GT and not folded into the fit."""
    if not any(d.get('accepted') for d in report['parts'].values()):return report
    session = Path(session);_, guide, parts, windows = load_capture(session, context=context)
    _, check_phases = camera_phases(guide)
    vision = context.vision
    for part in parts:
        data = report['parts'].get(part)
        if data is None:continue
        if not data.get('accepted'):continue
        data['independent_validation'] = {};failures = []
        try:
            series, _, _, _ = load_live_series(session, data['device_id'], windows['neutral'], context=context)
            q = proper(data['Q_camera_from_imu_world']);bone = np.asarray(data['bone_axis_sensor'])
            for phase in check_phases:
                errors = []
                for row in vision:
                    if not windows[phase][0] <= row['captured_mono_ns'] <= windows[phase][1]:continue
                    r = series.at(row['captured_mono_ns']);d, _ = visual_direction(row, part, data['bone_length_m'])
                    if r is not None and d is not None:errors.append(angle_deg(q@r@bone, d))
                metrics = {'samples': len(errors)}
                if len(errors) < 8:failures.append(f'{phase} 同期可信观测不足8帧')
                else:
                    metrics.update(median_deg=float(np.median(errors)), p90_deg=float(np.percentile(errors,90)))
                    if metrics['median_deg'] >= 12 or metrics['p90_deg'] >= 25:failures.append(f'{phase} 方向误差过大')
                data['independent_validation'][phase] = metrics
        except (ValueError, KeyError) as exc:failures.append(str(exc))
        if failures:data['accepted'] = False;data['reason'] = '；'.join(failures)
        # Diagnostics do not enter either fit or acceptance; never subtract a
        # neutral residual to make a failed absolute consistency check pass.
        try:
            data['camera_diagnostics'] = camera_diagnostics(
                vision, series, part, data, windows, check_phases)
        except (ValueError, KeyError, TypeError) as exc:
            data['camera_diagnostics'] = {'error':str(exc)}
    return report


def camera_diagnostics(vision, series, part, data, windows, check_phases):
    """Separate absolute fit residual, return change, and RGB-D endpoint depth.

    All numbers describe noisy cross-modal consistency, not measured GT.
    Uses exactly the same valid observations as independent acceptance.
    """
    q=proper(data['Q_camera_from_imu_world']);bone=np.asarray(data['bone_axis_sensor'])
    a,b=ARM_SEGMENTS[part]
    summaries={};samples={}
    for phase in ('neutral',*check_phases):
        rotations=[];predicted=[];observed=[];points=[];invalid={}
        for row in vision:
            stamp=row['captured_mono_ns']
            if not windows[phase][0]<=stamp<=windows[phase][1]:continue
            r=series.at(stamp);d,reason=visual_direction(row,part,data['bone_length_m'])
            if r is None or d is None:
                reason='没有同期IMU姿态/间隔过大' if r is None else reason
                invalid[reason]=invalid.get(reason,0)+1;continue
            rotations.append(r);predicted.append(q@r@bone);observed.append(d)
            points.append(np.asarray(row['points_camera_m'],float)[[a,b]])
        metric={'samples':len(rotations),'excluded':invalid}
        if rotations:
            p=unit(np.mean(predicted,axis=0));v=unit(np.mean(observed,axis=0))
            errors=[angle_deg(x,y) for x,y in zip(predicted,observed)]
            xyz=np.median(points,axis=0)
            metric.update(median_deg=float(np.median(errors)),p90_deg=float(np.percentile(errors,90)),
                visual_direction_spread_p90_deg=float(np.percentile([angle_deg(x,v) for x in observed],90)),
                predicted_direction_spread_p90_deg=float(np.percentile([angle_deg(x,p) for x in predicted],90)),
                endpoints_camera_m=xyz.tolist(),endpoint_depth_difference_m=float(xyz[1,2]-xyz[0,2]))
            samples[phase]=(Rotation.from_matrix(rotations).mean().as_matrix(),p,v)
        summaries[phase]=metric
    sam_reference=bool(vision) and all(row.get('format')=='sam3d-bone-observation-v1' for row in vision)
    diagnostic={'note':('IMU预测与SAM模型骨段方向的一致性，非GT；端点Z差来自模型，不是深度测量；不改变拟合/验收门槛'
                        if sam_reference else '预测与RGB-D表面方向的一致性，非GT；不改变拟合/验收门槛'),
                'windows':summaries,'return_vs_initial':{}}
    if 'neutral' in samples and 'neutral_return' in samples:
        n=samples['neutral'];r=samples['neutral_return']
        diagnostic['return_vs_initial']={
            'imu_orientation_change_deg':float(np.degrees(Rotation.from_matrix(n[0].T@r[0]).magnitude())),
            'predicted_direction_change_deg':angle_deg(n[1],r[1]),
            'visual_direction_change_deg':angle_deg(n[2],r[2]),
            'endpoint_depth_difference_change_m':summaries['neutral_return']['endpoint_depth_difference_m']-summaries['neutral']['endpoint_depth_difference_m']}
    return diagnostic


def analyze_apriltag_neutral(session, camera_report, *, tag_config=None, extrinsics_path=None, context=None):
    """Read-only neutral-window AprilTag reference capture & Q cross-check.

    Never feeds into wearing or RGB-D fusion calibration or acceptance.
    """
    import sys
    session = Path(session)
    context = context or AnalysisContext(session)
    context.check_session(session)
    manifest, guide, parts, windows = load_capture(session, context=context)
    cfg = dict(tag_config or manifest.get('apriltag_config') or {})
    part_to_tag = cfg.get('part_to_tag_id') or {
        'left_upper_arm': 23, 'right_upper_arm': 20,
        'left_forearm': 22, 'right_forearm': 21,
    }
    raw_sizes = cfg.get('tag_sizes_mm') or {}
    default_size = float(cfg.get('default_size_mm', 80.0))
    sizes = {
        int(tid): float(raw_sizes.get(int(tid), raw_sizes.get(str(tid), default_size)))
        for tid in part_to_tag.values()
    }
    detector_name = str(cfg.get('detector', 'apriltag3'))
    calib_path = session / 'camera_calibration.json'
    cam_jsonl = session / 'camera.jsonl'
    if not calib_path.is_file() or not cam_jsonl.is_file():
        return {'available': False, 'reason': '缺少 camera_calibration.json 或 camera.jsonl'}

    eval_dir = Path(__file__).resolve().parents[2] / 'experiments' / 'imu_rgbd_eval'
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    import cv2
    from apriltag_ref import (
        camera_model, create_detector, detect_tags_in_frame,
        robust_mean_rotation, rotation_angle_deg,
    )

    extrinsics_parts = {}
    ext_file = Path(extrinsics_path) if extrinsics_path else (eval_dir / 'hardware' / 'tag_imu_extrinsics.json')
    if ext_file.is_file():
        try:
            extrinsics_parts = json.loads(ext_file.read_text(encoding='utf-8')).get('parts', {})
        except Exception:
            extrinsics_parts = {}

    calibration = json.loads(calib_path.read_text(encoding='utf-8'))
    neutral_start, neutral_end = windows['neutral']
    per_tag_rotations = {int(tid): [] for tid in part_to_tag.values()}
    per_tag_reproj = {int(tid): [] for tid in part_to_tag.values()}
    per_tag_edges = {int(tid): [] for tid in part_to_tag.values()}
    per_tag_ambig = {int(tid): 0 for tid in part_to_tag.values()}
    neutral_frames = 0
    detector = create_detector(detector_name)
    k = d = None
    try:
        with cam_jsonl.open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                stamp = int(row['captured_mono_ns'])
                if not neutral_start <= stamp <= neutral_end:
                    continue
                bgr = cv2.imread(str(session / row['frame']))
                if bgr is None:
                    continue
                neutral_frames += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if k is None:
                    k, d = camera_model(calibration, rgb.shape)
                found = detect_tags_in_frame(rgb, detector, k, d, sizes)
                for tid, info in found.items():
                    if not info.get('valid'):
                        continue
                    if info.get('ambiguous'):
                        per_tag_ambig[tid] += 1
                        continue
                    per_tag_rotations[tid].append(np.asarray(info['R_camera_from_tag'], dtype=float))
                    per_tag_reproj[tid].append(float(info['error_px']))
                    per_tag_edges[tid].append(float(info['min_edge_px']))
    finally:
        detector.close()

    summary_parts = {}
    for part in parts:
        if part not in part_to_tag:
            continue
        tid = int(part_to_tag[part])
        rots = per_tag_rotations.get(tid, [])
        entry = {
            'tag_id': tid,
            'size_mm': sizes[tid],
            'neutral_frames': neutral_frames,
            'valid_frames': len(rots),
            'ambiguous_frames': per_tag_ambig.get(tid, 0),
        }
        if rots:
            mean_r_ct, spread = robust_mean_rotation(rots)
            entry.update({
                'R_camera_from_tag_neutral': mean_r_ct.tolist(),
                'spread_p90_deg': float(np.percentile(spread, 90)),
                'median_reproj_px': float(np.median(per_tag_reproj[tid])),
                'median_min_edge_px': float(np.median(per_tag_edges[tid])),
            })
            # Optional independent cross-check against fusion Q when hardware R_ST exists.
            cam_part = (camera_report or {}).get('parts', {}).get(part, {})
            ext_part = extrinsics_parts.get(part, {})
            if cam_part.get('accepted') and ext_part.get('accepted'):
                try:
                    series, _, _, _ = load_live_series(session, guide['devices'][part], windows['neutral'], context=context)
                    stamps = np.linspace(neutral_start, neutral_end, min(20, max(5, len(rots))), dtype=np.int64)
                    ws_rots = [r for s in stamps if (r := series.at(int(s))) is not None]
                    if ws_rots:
                        mean_r_ws, _ = robust_mean_rotation(ws_rots)
                        r_st = proper(ext_part['R_sensor_from_tag'])
                        q_tag = mean_r_ct @ r_st.T @ mean_r_ws.T
                        q_fusion = proper(cam_part['Q_camera_from_imu_world'])
                        entry['Q_tag_from_imu_world'] = q_tag.tolist()
                        entry['Q_consistency_deg'] = float(rotation_angle_deg(q_tag, q_fusion))
                except Exception as exc:
                    entry['Q_consistency_error'] = str(exc)
        summary_parts[part] = entry
    return {
        'available': True,
        'detector': detector_name,
        'neutral_window_ns': [int(neutral_start), int(neutral_end)],
        'neutral_frames': neutral_frames,
        'parts': summary_parts,
        'note': '只读 AprilTag 中立位基准与独立一致性检查；绝不参与穿戴或融合拟合',
    }


def build_joint_report(session, camera_report, method='imu', *, prior_weight=None, context=None, tag_config=None):
    context = context or AnalysisContext(session)
    context.check_session(session)
    if method not in ('imu','visual'):raise ValueError('未知穿戴标定方法')
    try:wearing = imu_wearing(session, prior_weight=prior_weight, context=context) if method == 'imu' else analyze_wearing(Path(session), prior_weight=prior_weight, context=context)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        manifest,guide,parts,_ = load_capture(session, context=context)
        wearing = {'camera_epoch':manifest['camera_epoch'],'vision_epoch':manifest.get('vision_epoch'),
                   'vision_config':manifest.get('vision_config'),'parts':{
                       p:{'device_id':guide['devices'][p],'accepted':False,'status':'需重录','warnings':[str(exc)]} for p in parts}}
    camera = deepcopy(camera_report)
    try:camera = validate_camera(session, camera, context=context)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        for data in camera['parts'].values():data.update(accepted=False,reason='相机独立复测失败：'+str(exc))
    for data in wearing['parts'].values():
        if method == 'visual':data['accepted'] = data.get('status') in (PASS,REVIEW) and not data.get('hard_failures')
    result = {'format': FORMAT, 'session': str(Path(session).resolve()), 'wearing_method': method,
              'wearing': wearing, 'camera': camera, 'note': '同一次采集，两路独立拟合和验收；不自动应用'}
    if tag_config is not None or context.manifest.get('apriltag_config'):
        try:
            result['apriltag_neutral'] = analyze_apriltag_neutral(session, camera, tag_config=tag_config, context=context)
        except Exception as exc:
            result['apriltag_neutral'] = {'available': False, 'reason': str(exc)}
    return result


def apply_joint(owner, report, wearing_parts, camera_parts, *, review_acknowledged=False):
    """Validate on copies, then transactional install: mounting first, camera second."""
    if report.get('format') != FORMAT:raise ValueError('联合报告格式错误')
    parts = set(wearing_parts) | set(camera_parts)
    if not parts:raise ValueError('请选择至少一项合格结果')
    if len(set(wearing_parts)) != len(wearing_parts) or len(set(camera_parts)) != len(camera_parts):raise ValueError('重复选择部位')
    if owner.replay_mode or owner.session is not None or owner._record_start_deadline is not None:raise ValueError('录制、预约或回放中不能应用')
    if owner.x1_preview_dialog is not None and owner.x1_preview_dialog.sender is not None:raise ValueError('请先停止X1随动')
    wearing = report['wearing'];camera = report['camera']
    owner._check_vision_report(wearing);owner._check_vision_report(camera)
    epoch = getattr(owner.camera_worker,'capture_epoch',None)
    if epoch is None or any(r.get('camera_epoch') != epoch for r in (wearing,camera)):raise ValueError('相机会话已变化')
    for part in parts:
        if part not in ARM_SEGMENTS or owner.engine.algorithm_modes[part] not in WEARING_CAMERA_MODES:raise ValueError('参与部位须使用陀螺＋加计或 VQF')
        if not owner.engine.is_live(owner.engine.assignments[part],max_age=2):raise ValueError('参与设备不在线')
    camera_selected = deepcopy(camera);camera_selected['parts'] = {p:camera['parts'][p] for p in camera_parts}
    if any(not d.get('accepted') for d in camera_selected['parts'].values()):raise ValueError('不能应用未通过的相机结果')

    def install_wearing(engine):
        if not wearing_parts:return
        if report['wearing_method'] == 'visual':
            apply_wearing_report(engine,wearing,epoch,wearing_parts,review_acknowledged=review_acknowledged)
        else:
            for part in wearing_parts:
                data = wearing['parts'][part];device = data['device_id']
                if not data.get('accepted') or engine.assignments[part] != device or engine.epochs.get(device) != data.get('reference_epoch'):
                    raise ValueError('穿戴结果未通过或设备/参考系已变化')
                mode = data.get('attitude_mode', GYRO_TILT)
                if mode not in WEARING_CAMERA_MODES or engine.algorithm_modes[part] != mode:
                    raise ValueError('姿态算法与穿戴标定采样时不一致')
                up = engine.up_for_mode(device, mode)
                if up is None or angle_deg(up, data['up_world']) > 5:
                    raise ValueError('穿戴重力参考不一致')
                neutral = proper(data['neutral_matrix'])
                paired = data['neutral_matrices_by_mode']
                if mode not in paired or not np.allclose(proper(paired[mode]), neutral, atol=1e-6):
                    raise ValueError('中立姿态与标定算法的同步中立位不一致')
                engine.apply_calibration(part, device, proper(data['basis_matrix']), neutral, paired,
                    reference_mode=mode, reference_epoch=data['reference_epoch'])
    from .live_rgbd_fusion import LiveRGBDFusion
    trial = deepcopy(owner.engine);install_wearing(trial)
    trial_fusion = LiveRGBDFusion(trial);trial_fusion.max_offset_deg = owner.live_fusion.max_offset_deg
    if camera_parts:trial_fusion.install(camera_selected)
    fields = ('continuous_basis','calibration_references','natural_hand_references','natural_hand_previews','mode_neutral','current','neutral','mode_current','fusion_corrections','fusion_ready')
    backup = {k:deepcopy(getattr(owner.engine,k)) for k in fields}
    fusion_backup = {k:deepcopy(getattr(owner.live_fusion,k)) for k in ('bindings','states','last_stamp','events')}
    camera_epoch = owner._live_camera_epoch
    try:
        install_wearing(owner.engine)
        for part in set(wearing_parts)-set(camera_parts):
            owner.engine.fusion_ready.discard(owner.engine.assignments[part])
            owner.live_fusion.states[part] = {'reason':'本轮仅应用穿戴映射，旧相机标定已停用','offset_deg':0.}
        if camera_parts:owner.apply_camera_report(camera_selected)
    except Exception:
        for k,v in backup.items():setattr(owner.engine,k,v)
        for k,v in fusion_backup.items():setattr(owner.live_fusion,k,v)
        owner._live_camera_epoch = camera_epoch
        raise
    owner.live_fusion.events.append({'type':'combined_calibration_application','time_ns':time.monotonic_ns(),
        'wearing_parts':list(wearing_parts),'camera_parts':list(camera_parts),'source_session':report['session']})
    owner._render_dirty = True
