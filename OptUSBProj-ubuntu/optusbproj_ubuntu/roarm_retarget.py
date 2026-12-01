"""Wrist position, tool direction and table approach for the RoArm-M3 simulation."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from .x1_retarget import _origin_transform


MODEL_PATH = Path(
    'official/roarm_ws/src/roarm_main/roarm_description/urdf/roarm_m3/roarm_m3.xacro'
)
PARK_DEG = (0., -10., 105., 20., 0., 0.)
DOWN = np.array([0., 0., -1.])
TABLE_CLEARANCE = .005
TABLE_TILT_LIMIT = np.deg2rad(12.)


def shoulder_relative_points(payload):
    points = np.asarray(payload['points'], dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError('肩、肘、腕点无效')
    return points[1:] - points[0]


class RoArmModel:
    def __init__(self, model_path):
        root = ET.parse(model_path).getroot()
        joints = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
        chain = []
        link = 'hand_tcp'
        while link != 'world':
            joint = joints[link]
            chain.append((link, joint))
            link = joint.find('parent').get('link')
        self.chain = []
        limits = []
        for link, joint in reversed(chain):
            active = joint.get('type') == 'revolute'
            if active:
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                if not np.array_equal(axis, [0., 0., 1.]):
                    raise ValueError('RoArm-M3 模型关节轴不匹配')
                limit = joint.find('limit')
                limits.append((float(limit.get('lower')), float(limit.get('upper'))))
            self.chain.append((link, _origin_transform(joint), active))
        if len(limits) != 5 or 'link3' not in joints or 'gripper_link' not in joints:
            raise ValueError('RoArm-M3 模型须包含五个运动轴和独立夹爪')
        self.bounds = np.asarray(limits).T[:, :4]

        self.roll_bounds = limits[4]
        gripper = joints['gripper_link']
        self.gripper_origin = _origin_transform(gripper)
        self.gripper_limits = tuple(float(gripper.find('limit').get(key)) for key in ('lower', 'upper'))
        self.model_path = Path(model_path)
        self.links = {link.get('name'): link for link in root.findall('link')}
        self.table_vertices = {}

    def geometry(self, q, frames=None):
        tf = np.eye(4)
        centers, axes = [], []
        for link, origin, active in self.chain:
            tf = tf @ origin
            if link == 'link3':
                elbow = tf[:3, 3].copy()
            if active:
                i = len(axes)
                centers.append(tf[:3, 3].copy())
                axes.append(tf[:3, 2].copy())
                c, s = np.cos(q[i]), np.sin(q[i])
                tf[:3, :3] = tf[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            if frames is not None:
                frames[link] = tf.copy()
        return elbow, tf[:3, 3].copy(), np.array(centers), np.array(axes)


    def tool_axes(self, q):
        frames = {}
        self.geometry(q, frames)
        # Link5 +Z is the TCP offset axis. +Y points toward the movable jaw hinge.
        return frames['link5'][:3, 1:3]

    def load_table_geometry(self):
        if self.table_vertices:
            return
        triangles = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('flag', '<u2')])
        vertices = {}
        for name in ('link2', 'link3', 'link4', 'link5', 'gripper_link'):
            collision = self.links[name].find('collision')
            mesh = collision.find('geometry/mesh')
            filename = mesh.get('filename').split(')/', 1)[1]
            data = (self.model_path.parents[2] / filename).read_bytes()
            count = int.from_bytes(data[80:84], 'little')
            if count == 0 or len(data) != 84 + count * triangles.itemsize:
                raise ValueError(f'{name} 碰撞网格不是有效的二进制 STL')
            points = np.frombuffer(data, triangles, count, offset=84)['vertices'].reshape(-1, 3)
            points = points * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            origin = _origin_transform(collision)
            vertices[name] = points[ConvexHull(points).vertices] @ origin[:3, :3].T + origin[:3, 3]
        self.table_vertices = vertices

    def minimum_height(self, q):
        frames = {}
        _, tcp, _, _ = self.geometry(q, frames)
        jaw = frames['link5'] @ self.gripper_origin
        c, s = np.cos(q[5]), np.sin(q[5])
        jaw[:3, :3] = jaw[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        frames['gripper_link'] = jaw
        return min([tcp[2]] + [
            (points @ frames[name][2, :3]).min() + frames[name][2, 3]
            for name, points in self.table_vertices.items()
        ])

    def table_path_clear(self, current, target, floor):
        # The bridge advances each axis at the same rate until it reaches its target.
        delta = target - current
        distances = np.abs(delta)
        samples = np.linspace(0., distances.max(), int(np.ceil(distances.max() / .02)) + 1)
        return all(self.minimum_height(current + np.sign(delta) * np.minimum(step, distances)) >= floor
                   for step in np.union1d(samples, distances))


class WristFollower:
    def __init__(self, model, human_reference, robot_degrees, gain, *, elbow_weight=0.,
                 hand_reference=None, table_z=None, approach_height=.05, wrist_pivot=False):
        if wrist_pivot and (hand_reference is None or table_z is not None):
            raise ValueError('腕部随动需要手背参考；桌面下探请选择夹爪 TCP')
        self.model = model
        self.human_reference = np.asarray(human_reference, dtype=float)
        self.reference = np.deg2rad(robot_degrees)
        self.previous = self.reference[:4].copy()
        self.elbow_reference, tcp, centers, _ = model.geometry(self.reference)
        self.wrist_pivot = wrist_pivot
        self.position_reference = centers[3] if wrist_pivot else tcp
        self.gain = gain
        self.elbow_weight = elbow_weight
        self.hand_reference = hand_reference
        self.tool_reference = model.tool_axes(self.reference) if hand_reference is not None else None
        self.table_z = table_z
        self.approach_height = approach_height
        self.locked_xy = None
        self.tilt_error = None
        self.hold_reason = ''
        self.aligning = False
        self.alignment_tcp = None
        self.desired_pitch = self.reference[3]
        self.desired_roll = self.reference[4]

    def wrist_pitch(self, arm, direction):
        # Rotating J4 moves the approach vector around the pitch axis. Its
        # component parallel to that axis is unaffected by pitch.
        _, _, _, axes = self.model.geometry(np.r_[arm, 0., 0.])
        axis, approach = axes[3:5]
        transverse = direction - (direction @ axis) * axis
        baseline = approach - (approach @ axis) * axis
        if np.linalg.norm(transverse) > 1e-4:
            pitch = np.arctan2(axis @ np.cross(baseline, transverse), baseline @ transverse)
            self.desired_pitch += (pitch - self.desired_pitch + np.pi) % (2. * np.pi) - np.pi
        return np.clip(self.desired_pitch, *self.model.bounds[:, 3])

    def solve(self, human_points, *, hand=None, gripper=None, current=None):
        elbow_delta, wrist_delta = self.gain * (human_points - self.human_reference)
        target = self.position_reference + wrist_delta
        if self.locked_xy is not None:
            target[:2] = self.locked_xy
        elbow_target = self.elbow_reference + elbow_delta
        arm_axes = slice(0, 3) if self.wrist_pivot else slice(0, 4)
        prior = self.previous[arm_axes]
        reference = self.reference[arm_axes]
        identity = np.eye(prior.size)
        self.hold_reason = ''
        self.tilt_error = None
        self.aligning = False
        if self.tool_reference is not None and hand is None:
            raise ValueError('手背朝向无效')
        tool = hand @ self.hand_reference.T @ self.tool_reference if self.tool_reference is not None else None
        direction = tool[:, 1] if tool is not None else None
        floor = self.table_z + TABLE_CLEARANCE if self.table_z is not None else None
        near = floor is not None and target[2] <= floor + self.approach_height
        if floor is not None:
            actual = np.deg2rad(current)
            target[2] = max(target[2], floor)
        if near:
            direction = DOWN
            _, actual_tcp, _, axes = self.model.geometry(actual)
            descending = target[2] < actual_tcp[2] - .003
            self.aligning = descending and axes[4] @ DOWN < np.cos(TABLE_TILT_LIMIT)
            if self.aligning:
                if self.alignment_tcp is None:
                    self.alignment_tcp = actual_tcp
                target[:] = self.alignment_tcp
        elif floor is not None and target[2] < floor + 2 * self.approach_height:
            weight = 2. - (target[2] - floor) / self.approach_height
            blended = (1. - weight) * direction + weight * DOWN
            if np.linalg.norm(blended) > 1e-6:
                direction = blended / np.linalg.norm(blended)
        if not self.aligning:
            self.alignment_tcp = None
        tilt_weight = .13 if near else .055
        fit_direction = direction is not None and not self.wrist_pivot
        # In pivot mode wrist-only updates must not change the arm objective.
        continuity = 0. if self.wrist_pivot else (.006 if tool is not None else .015)
        reference_weight = .002 if tool is not None else .006

        def position_geometry(q):
            # Keep the FK input at four arm values plus roll for both modes.
            angles = np.r_[q, 0., self.reference[4]] if self.wrist_pivot else np.r_[q, self.reference[4]]
            elbow, tcp, centers, axes = self.model.geometry(angles)
            return elbow, centers[3] if self.wrist_pivot else tcp, centers, axes

        def residual(q):
            elbow, position, _, axes = position_geometry(q)
            base = np.r_[position - target, self.elbow_weight * (elbow - elbow_target),
                         continuity * (q - prior), reference_weight * (q - reference)]
            return np.r_[base, tilt_weight * (axes[4] - direction)] if fit_direction else base

        def jacobian(q):
            elbow, position, centers, axes = position_geometry(q)
            position_jac = np.cross(axes[arm_axes], position - centers[arm_axes]).T
            elbow_jac = np.zeros((3, prior.size))
            elbow_jac[:, :2] = np.cross(axes[:2], elbow - centers[:2]).T
            base = np.vstack((position_jac, self.elbow_weight * elbow_jac,
                              continuity * identity, reference_weight * identity))
            return np.vstack((base, tilt_weight * np.cross(axes[:4], axes[4]).T)) if fit_direction else base

        result = least_squares(residual, prior, jac=jacobian, bounds=self.model.bounds[:, arm_axes],
                               max_nfev=24, ftol=1e-5, gtol=1e-6, xtol=1e-5)
        roll_seed = self.reference[4] if current is None else np.deg2rad(current[4])
        arm = np.r_[result.x, self.wrist_pitch(result.x, direction)] if self.wrist_pivot else result.x
        q = np.r_[arm, roll_seed, self.reference[5] if gripper is None else gripper]
        error_m = np.linalg.norm(result.fun[:3])
        if tool is not None:
            jaw, approach = self.model.tool_axes(np.r_[arm, 0.]).T
            self.tilt_error = np.arccos(np.clip(approach @ direction, -1., 1.))
            transverse = tool[:, 0] - (tool[:, 0] @ approach) * approach
            if np.linalg.norm(transverse) > 1e-4:
                roll = np.arctan2(approach @ np.cross(jaw, transverse), jaw @ transverse)
                # Unwrap against the previous target, so crossing ±180° cannot reverse the wrist.
                self.desired_roll += (roll - self.desired_roll + np.pi) % (2. * np.pi) - np.pi
                q[4] = np.clip(self.desired_roll, *self.model.roll_bounds)
        if near and (error_m > .008 or self.tilt_error > TABLE_TILT_LIMIT):
            self.hold_reason = '下探目标超出位置／俯仰容差，请抬手或移回可达区域'
        elif floor is not None and not self.model.table_path_clear(actual, q, floor):
            self.hold_reason = '模拟夹爪或连杆过于接近桌面，请抬手或移回可达区域'
        if self.hold_reason:
            return list(current), target, float(error_m)
        self.previous = arm
        return np.rad2deg(q).tolist(), target, float(error_m)
