"""SAM model landmarks in camera axes, never surface depth measurements."""
import time
import numpy as np
from .rgbd_pose import RGBDPoseEstimate, BONES, INDICES, MODEL_SOURCES


def observation_from_pose(pose, observation, metadata, elapsed, epoch, *, source='sam3d'):
    model = MODEL_SOURCES[source]
    # MHR70 semantic shoulder/elbow/wrist/hip mapping, NOT MHR127 indices.
    points = np.asarray(pose['pred_keypoints_3d'], float)[[5, 6, 7, 8, 62, 41, 9, 10]]
    if source in ('instanthmr', 'fab'):
        points += pose['pred_cam_t']
    if points.shape != (8, 3) or not np.isfinite(points).all():
        raise ValueError('SAM 骨架无效')
    xy = np.full((133, 2), np.nan)
    xy[INDICES] = np.asarray(pose['pred_keypoints_2d'])[[5,6,7,8,62,41,9,10]]
    lengths = {name: float(np.linalg.norm(points[b]-points[a])) for name,(a,b) in BONES.items()}
    diagnostics = dict(vision_config=metadata, vision_epoch=epoch, observation_source=source,
        raw_mhr70=np.asarray(pose['pred_keypoints_3d']).tolist(),
        raw_mhr127_rotations=np.asarray(pose['pred_global_rots']).tolist(),
        raw_mhr127=np.asarray(pose['pred_joint_coords']).tolist(),
        reject_reason=(f'{model} 骨架观测' if source != 'sam3d'
                       else 'SAM 模型骨架直接参考实验') + '；非深度测量')
    if 'pred_cam_t' in pose:
        diagnostics['pred_cam_t'] = np.asarray(pose['pred_cam_t']).tolist()
    if source in ('sam3d', 'fab'):
        diagnostics['vrm_foot_pixels'] = np.asarray(pose['pred_keypoints_2d'])[13:21].tolist()
    return RGBDPoseEstimate(observation.captured_mono_ns, xy, np.zeros(133), points,
        np.ones(8, bool), [f'{model} 模型预测']*8, np.full((8,2),np.nan),
        np.zeros(8), np.full(8,np.nan), lengths, elapsed, time.monotonic_ns(),
        observation.frame_rgb, diagnostics)
