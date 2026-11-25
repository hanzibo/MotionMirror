"""SAM model landmarks in camera axes, never surface depth measurements."""
import time
import numpy as np
from .rgbd_pose import RGBDPoseEstimate, BONES, INDICES


def observation_from_pose(pose, observation, metadata, elapsed, epoch, *, source='sam3d'):
    model = 'InstantHMR' if source == 'instanthmr' else 'SAM'
    # MHR70 semantic shoulder/elbow/wrist/hip mapping, NOT MHR127 indices.
    key = ('mhr_keypoints_3d_one_euro' if metadata['config'].get('one_euro_enabled')
           else 'pred_keypoints_3d')
    if key not in pose:
        if key != 'pred_keypoints_3d':
            raise ValueError('请求的 MHR 滤波结果缺失')
    points = np.asarray(pose[key], float)[[5, 6, 7, 8, 62, 41, 9, 10]]
    if source == 'instanthmr':
        points += pose['pred_cam_t']
    if points.shape != (8, 3) or not np.isfinite(points).all():
        raise ValueError('SAM 骨架无效')
    xy = np.full((133, 2), np.nan)
    xy[INDICES] = np.asarray(pose.get('mhr_keypoints_2d_one_euro',pose['pred_keypoints_2d']) if metadata['config'].get('one_euro_enabled') else pose['pred_keypoints_2d'])[[5,6,7,8,62,41,9,10]]
    lengths = {name: float(np.linalg.norm(points[b]-points[a])) for name,(a,b) in BONES.items()}
    diagnostics = dict(vision_config=metadata, vision_epoch=epoch, observation_source=source,
        raw_mhr70=np.asarray(pose['pred_keypoints_3d']).tolist(),
        raw_mhr127_rotations=np.asarray(pose['pred_global_rots']).tolist(),
        raw_mhr127=np.asarray(pose['pred_joint_coords']).tolist(),
        reject_reason=('InstantHMR 骨架预览' if source == 'instanthmr'
                       else 'SAM 模型骨架直接参考实验') + '；非深度测量')
    if 'pred_cam_t' in pose:
        diagnostics['pred_cam_t'] = np.asarray(pose['pred_cam_t']).tolist()
    if source == 'sam3d':
        diagnostics['vrm_foot_pixels'] = np.asarray(pose['pred_keypoints_2d'])[13:21].tolist()
    return RGBDPoseEstimate(observation.captured_mono_ns, xy, np.zeros(133), points,
        np.ones(8, bool), [f'{model} 模型预测']*8, np.full((8,2),np.nan),
        np.zeros(8), np.full(8,np.nan), lengths, elapsed, time.monotonic_ns(),
        observation.frame_rgb, diagnostics)
