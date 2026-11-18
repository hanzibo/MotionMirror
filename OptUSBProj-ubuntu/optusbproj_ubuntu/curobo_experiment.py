"""Optional, offline-only cuRobo V2 adapter. No serial, simulator or GUI access.

The generated URDF contains kinematics only: no collision geometry or certified
hardware limits. Importing this module does not import Torch or initialize CUDA.
"""
from pathlib import Path
import json
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .scene_robot_model import SceneArm
from .real_robot_arm import load_profile

SIDES = ('left', 'right')


def models_and_axes():
    models = {}
    axes = None
    for side in SIDES:
        data, current_axes, _ = load_profile(side)
        if axes is not None and not np.allclose(axes, current_axes):
            raise ValueError('The two scene profiles use different axes')
        axes = current_axes
        models[side] = SceneArm(data, np.full(6, -np.pi), np.full(6, np.pi))
    return models, axes


def export_robot(folder, models=None):
    """Convert the exact nominal PoE chain, including reference-angle offsets."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    models = models or models_and_axes()[0]
    robot = ET.Element('robot', name='wt901_nominal_dual_arm')
    ET.SubElement(robot, 'link', name='base')
    names, tools, neutral = [], [], []

    def joint(name, parent, child, origin, revolute=False, limits=None):
        ET.SubElement(robot, 'link', name=child)
        node = ET.SubElement(robot, 'joint', name=name,
                             type='revolute' if revolute else 'fixed')
        ET.SubElement(node, 'parent', link=parent)
        ET.SubElement(node, 'child', link=child)
        xyz = origin[:3, 3]
        # URDF accepts a canonical Euler representation at gimbal lock too.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
            rpy = Rotation.from_matrix(origin[:3, :3]).as_euler('xyz')
        ET.SubElement(node, 'origin', xyz=' '.join(map(str, xyz)),
                      rpy=' '.join(map(str, rpy)))
        if revolute:
            ET.SubElement(node, 'axis', xyz='0 0 1')
            ET.SubElement(node, 'limit', lower=str(limits[0]), upper=str(limits[1]),
                          effort='1', velocity='6.283185307179586')

    for side in SIDES:
        model = models[side]
        zero = np.zeros(6)
        bases = [model.frame(zero, home, i) for i, home in enumerate(model.homes)]
        parent, previous = 'base', np.eye(4)
        for i, base in enumerate(bases):
            name, child = f'{side}_j{i+1}', f'{side}_link{i+1}'
            joint(name, parent, child, np.linalg.inv(previous) @ base, True,
                  (model.lower[i], model.upper[i]))
            names.append(name)
            parent, previous = child, base
        for label, parent_index, target in (
                ('upper', 2, bases[3]), ('forearm', 3, bases[4]),
                ('wrist', 5, model.tool_frame(zero))):
            child = f'{side}_{label}'
            joint(child+'_fixed', f'{side}_link{parent_index+1}', child,
                  np.linalg.inv(bases[parent_index]) @ target)
            tools.append(child)
        neutral.extend(model.neutral.tolist())
    urdf = folder/'robot.urdf'
    ET.indent(robot)
    ET.ElementTree(robot).write(urdf, encoding='unicode', xml_declaration=True)
    config = {'robot_cfg': {'kinematics': {
        'format_version': 2.0, 'base_link': 'base', 'urdf_path': str(urdf),
        'tool_frames': tools, 'collision_link_names': [], 'collision_spheres': {},
        'cspace': {'joint_names': names, 'default_joint_position': neutral,
                   'cspace_distance_weight': [1.]*12, 'null_space_weight': [1.]*12,
                   'max_acceleration': 15., 'max_jerk': 500.}}}}
    path = folder/'robot.yml'
    # JSON is a YAML subset; avoid adding PyYAML to the production environment.
    path.write_text(json.dumps(config, indent=2))
    return path


class CuroboOfflineIK:
    """Warm-started dual-arm multi-link IK, experimental joint-task allocation.

    Candidate and success flag are separate: an unreachable target still returns
    a candidate for offline error analysis. This is NOT output authorization.
    """
    def __init__(self, config, iterations=80, seeds=1):
        import torch
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import ToolPoseCriteria
        self.torch = torch
        cfg = InverseKinematicsCfg.create(
            str(config), num_seeds=seeds, self_collision_check=False,
            load_collision_spheres=False, use_cuda_graph=True,
            optimizer_configs=['ik/lbfgs_ik.yml'],
            override_optimizer_num_iters={'lbfgs': iterations},
            override_iters_for_multi_link_ik=iterations,
            success_requires_convergence=False)
        self.solver = InverseKinematics(cfg)
        criteria = {}
        for side in SIDES:
            criteria[side+'_upper'] = ToolPoseCriteria.track_pose(
                xyz=(2.5,)*3, rpy=(.15,)*3)
            criteria[side+'_forearm'] = ToolPoseCriteria.track_orientation(rpy=(.15,)*3)
            criteria[side+'_wrist'] = ToolPoseCriteria.track_pose(
                xyz=(5.,)*3, rpy=(.3,)*3)
        self.solver.update_tool_pose_criteria(criteria)
        self.joint_names = self.solver.kinematics.joint_names
        if list(self.joint_names) != [f'{side}_j{i+1}' for side in SIDES for i in range(6)]:
            raise ValueError('Unexpected cuRobo joint order')

    def solve(self, targets, previous):
        from curobo.types import GoalToolPose, JointState, Pose
        torch = self.torch
        previous = np.asarray(previous, dtype=float)
        if previous.shape != (12,) or not np.isfinite(previous).all():
            raise ValueError('Expected twelve finite scene angles in radians')
        expected = {side+'_'+label for side in SIDES for label in ('upper', 'forearm', 'wrist')}
        if set(targets) != expected:
            raise ValueError('Expected all six dual-arm target frames')
        poses = {}
        for name, frame in targets.items():
            frame = np.asarray(frame, dtype=float)
            if frame.shape != (4, 4) or not np.isfinite(frame).all():
                raise ValueError('Expected finite 4x4 target frames')
            quat = Rotation.from_matrix(frame[:3, :3]).as_quat(scalar_first=True)
            poses[name] = Pose(
                position=torch.as_tensor(frame[None, :3, 3], dtype=torch.float32, device='cuda'),
                quaternion=torch.as_tensor(quat[None], dtype=torch.float32, device='cuda'))
        state = JointState.from_position(
            torch.as_tensor(previous[None], dtype=torch.float32, device='cuda'),
            joint_names=self.joint_names)
        result = self.solver.solve_pose(GoalToolPose.from_poses(poses),
                                       current_state=state, seed_config=state.position[:, None])
        q = result.solution.reshape(-1, 12)[0].detach().cpu().numpy().astype(float)
        if not np.isfinite(q).all():
            raise RuntimeError('cuRobo returned a nonfinite candidate')
        return q, bool(result.success.reshape(-1)[0].item())
