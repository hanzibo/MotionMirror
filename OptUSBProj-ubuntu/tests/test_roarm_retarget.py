"""Verify wrist-only input stays out of the shoulder and elbow solver."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from optusbproj_ubuntu.roarm_retarget import RoArmModel, WristFollower


def arm_fixture():
    # Yaw, three coplanar pitch axes, and roll aligned to the TCP offset.
    model = RoArmModel.__new__(RoArmModel)
    model.chain = []
    for link, offset, rotation in (
        ('link1', (0, 0, 0), np.eye(3)),
        ('link2', (0, 0, .08), Rotation.from_euler('x', -90, degrees=True).as_matrix()),
        ('link3', (.24, 0, 0), np.eye(3)),
        ('link4', (.15, 0, 0), np.eye(3)),
        ('link5', (.05, 0, 0), Rotation.from_euler('y', 90, degrees=True).as_matrix()),
        ('hand_tcp', (0, 0, .115), np.eye(3)),
    ):
        origin = np.eye(4)
        origin[:3, :3] = rotation
        origin[:3, 3] = offset
        model.chain.append((link, origin, link != 'hand_tcp'))
    model.bounds = np.deg2rad([[-180, -90, -150, -90], [180, 90, 150, 90]])
    model.roll_bounds = (-np.pi, np.pi)
    return model


class RoArmWristTests(unittest.TestCase):
    def test_fixed_wrist_point_keeps_shoulder_and_elbow_fixed(self):
        model = arm_fixture()
        initial = np.array([0., -25., 60., -10., 0., 0.])
        _, tcp, centers, axes = model.geometry(np.deg2rad(initial))
        points = np.zeros((2, 3))
        hand = Rotation.from_rotvec(np.deg2rad(20.) * axes[3]).as_matrix()
        pivot = WristFollower(model, points, initial, .55, hand_reference=np.eye(3), wrist_pivot=True)
        joints, target, error = pivot.solve(points, hand=hand)
        np.testing.assert_allclose(target, centers[3])
        np.testing.assert_allclose(joints - initial, [0, 0, 0, 20, 0, 0], atol=1e-6)
        self.assertLess(error, 1e-9)

        tcp_mode = WristFollower(model, points, initial, .55, hand_reference=np.eye(3))
        joints, target, _ = tcp_mode.solve(points, hand=hand)
        np.testing.assert_allclose(target, tcp)
        self.assertGreater(np.linalg.norm(joints[:3] - initial[:3]), 1.)
