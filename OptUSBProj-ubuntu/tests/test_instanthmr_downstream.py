"""Regression coverage for InstantHMR downstream routing (X1, sims, VRM, real robot)."""
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from PySide6.QtCore import QObject

from optusbproj_ubuntu.instanthmr_worker import validate_single_person
from optusbproj_ubuntu.real_robot_source import read_visual_sample
from optusbproj_ubuntu.roarm_retarget import WristFollower, shoulder_relative_points
from optusbproj_ubuntu.sam_pose_runtime import SamFrameUnavailable, selected_sample
from optusbproj_ubuntu.scene_robot_model import SceneArm, position_targets
from optusbproj_ubuntu.vrm_preview import PoseBridge
from optusbproj_ubuntu.x1_live import LiveRetargeter, readiness
from test_roarm_retarget import arm_fixture
from test_sam_pose_runtime import URDF
from test_scene_robot import fixture as scene_fixture
import test_sam_hand_imu as hybrid_fixture


class InstantHMRDownstreamTests(TestCase):
    def test_validate_single_person_contract(self):
        self.assertTrue(validate_single_person({'detected_candidates': 1, 'truncated': False}))
        self.assertFalse(validate_single_person({'hmr_ms': 12.0}))
        with self.assertRaisesRegex(ValueError, '未检测'):
            validate_single_person({'detected_candidates': 0, 'truncated': False})
        for report in (
            {'detected_candidates': 2, 'truncated': True},
            {'detected_candidates': 2, 'truncated': False},
            {'detected_candidates': 1, 'truncated': True},
            {'detected_candidates': True, 'truncated': False},
        ):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, '单人'):
                validate_single_person(report)

    def test_instanthmr_drives_x1_simulations_vrm_and_enforces_real_robot_single_person_gate(self):
        fixture = hybrid_fixture.HybridTests()
        fixture.setUp()
        runtime, visual, estimate = fixture.runtime, fixture.visual, fixture.e
        estimate.diagnostics.update(observation_source='instanthmr', sam_single_person=False)
        visual.context_check = (
            lambda *, allow_instanthmr=False, allow_fab=False:
            None if allow_instanthmr else '当前控制入口不支持 InstantHMR；请选择 SAM'
        )
        now = estimate.captured_mono_ns / 1e9
        runtime.capture(('left', 'right'), now)
        viewer = SimpleNamespace(motion_source='sam_hand_imu', sam_hand_imu_runtime=runtime)

        # Default opt-in guard still rejects unapproved callers
        with self.assertRaisesRegex(ValueError, '不支持 InstantHMR'):
            selected_sample(viewer, ('left',), ('left',))

        # Simulation entry points (CoppeliaSim / RoArm / X1) succeed even before single-person report
        sample, _ = selected_sample(viewer, ('left',), ('left',), allow_instanthmr=True)
        self.assertEqual(sample['visual_backend'], 'instanthmr')
        self.assertFalse(sample['sam_single_person'])

        self.assertEqual(readiness(fixture.engine, pose_runtime=runtime, now=now), [])
        x1 = LiveRetargeter(fixture.engine, URDF, pose_runtime=runtime)
        joints, _ = x1.step(now=now)
        self.assertEqual(len(joints), 12)
        self.assertTrue(np.isfinite(joints).all())

        payload = sample['sides']['left']
        moved = tuple(point + offset for point, offset in zip(
            payload['points'], (np.zeros(3), np.zeros(3), np.array([.01, 0., 0.]))))
        scene = SceneArm(scene_fixture(), np.full(6, -3.), np.full(6, 3.))
        targets = position_targets(scene, np.eye(3), payload['points'], moved)
        scene_q, _, _ = scene.fit(None, scene.neutral, .1, payload['hand'], positions=targets)
        self.assertTrue(np.isfinite(scene_q).all())

        model = arm_fixture()
        points = shoulder_relative_points(payload)
        follower = WristFollower(model, points, np.array([0., -25., 60., -10., 0., 0.]),
                                 .55, hand_reference=payload['hand'], wrist_pivot=True)
        roarm_q, _, _ = follower.solve(
            shoulder_relative_points(dict(payload, points=moved)), hand=payload['hand'])
        self.assertTrue(np.isfinite(roarm_q).all())

        class VisiblePreview(QObject):
            def isVisible(self):
                return True

        preview = VisiblePreview()
        bridge = PoseBridge(preview)
        matrices, _ = runtime.compose(('left',), now)
        bridge.publish('instanthmr_hand_imu', matrices)
        packet = json.loads(bridge.latest(-1))
        self.assertEqual(packet['source'], 'InstantHMR + 手背 IMU')
        self.assertEqual(len(packet['rotations']), 15)

        # Real-robot gate rejects InstantHMR without verified single-person check
        with self.assertRaisesRegex(ValueError, '缺少单人入镜校验'):
            read_visual_sample(viewer, ('left',), {'task': 'positions'})

        # Once verified single-person is present, real-robot gate accepts the stream
        estimate.diagnostics['sam_single_person'] = True
        rr_sample, _ = read_visual_sample(viewer, ('left',), {'task': 'positions'}, hold_stale_hands=True)
        self.assertEqual(rr_sample['visual_backend'], 'instanthmr')
        self.assertTrue(rr_sample['sam_single_person'])

        # Multi-person / missing-person frame immediately raises SamFrameUnavailable to trigger hold
        visual.note_unavailable(visual.epoch, estimate.captured_mono_ns + 1, 'InstantHMR 需要单人入镜')
        with self.assertRaisesRegex(SamFrameUnavailable, '单人入镜'):
            read_visual_sample(viewer, ('left',), {'task': 'positions'}, hold_stale_hands=True)
