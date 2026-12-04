"""Regression coverage for FAB's frame contract and simulation inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from PySide6.QtCore import QObject

from optusbproj_ubuntu.fab_worker import FIELDS, FORMAT, STREAM, check_ready, read_mesh, read_pose
from optusbproj_ubuntu.rgbd_pose import RGBDPoseEstimate
from optusbproj_ubuntu.roarm_retarget import WristFollower, shoulder_relative_points
from optusbproj_ubuntu.sam3d_observation import observation_from_pose
from optusbproj_ubuntu.sam_pose_runtime import SamFrameUnavailable, selected_sample
from optusbproj_ubuntu.scene_robot_model import SceneArm, position_targets
from optusbproj_ubuntu.vrm_preview import PoseBridge
from optusbproj_ubuntu.x1_live import LiveRetargeter, readiness
from test_roarm_retarget import arm_fixture
from test_sam_pose_runtime import URDF
from test_scene_robot import fixture as scene_fixture
import test_sam_hand_imu as hybrid_fixture


class FabTests(TestCase):
    def test_input_contract_rejects_wrong_job_multiplayer_and_unsupported_engine(self):
        pose = {name: np.zeros(shape, np.float32) for name, shape in FIELDS.items()}
        pose['pred_global_rots'][:] = np.eye(3)
        pose['pred_cam_t'][:] = [.1, .2, 3.]
        matrix = np.diag([100., 100., 1.]).astype(np.float32)
        with TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            path = folder / 'skeleton.npz'
            event = dict(type='result', job='a', people=1, detected_candidates=1, truncated=False,
                stream_format=STREAM, mhr127_format=FORMAT, image_width=80, image_height=60,
                skeleton_path=str(path), matrix=matrix.tolist())
            np.savez(path, **pose, job='a', image_size=[80, 60], matrix=matrix)
            accepted = read_pose(event, 'a', folder, (60, 80, 3), matrix)
            observation = SimpleNamespace(captured_mono_ns=1, frame_rgb=None)
            estimate = observation_from_pose(accepted, observation, {'config': {}}, 10., 'fab-run', source='fab')
            expected_points = np.broadcast_to(pose['pred_cam_t'], (8, 3))
            np.testing.assert_allclose(estimate.points_camera_m, expected_points)
            np.testing.assert_array_equal(estimate.diagnostics['raw_mhr127_rotations'], pose['pred_global_rots'])
            np.testing.assert_array_equal(estimate.diagnostics['raw_mhr127'], pose['pred_joint_coords'])
            row = estimate.to_record()
            self.assertEqual(row['format'], 'fab-bone-observation-v1')
            self.assertEqual(RGBDPoseEstimate.from_record(row).diagnostics['observation_source'], 'fab')
            for edits, message in (({'job': 'previous'}, '请求编号'), ({'detected_candidates': 2}, '单人'),
                                   ({'detected_candidates': 0}, '未检测'), ({'matrix': np.eye(3)}, '相机内参')):
                with self.subTest(edits=edits), self.assertRaisesRegex(ValueError, message):
                    read_pose(dict(event, **edits), 'a', folder, (60, 80, 3), matrix)
            np.savez(path, **pose, job='previous', image_size=[80, 60], matrix=matrix)
            with self.assertRaisesRegex(ValueError, '本帧元数据'):
                read_pose(event, 'a', folder, (60, 80, 3), matrix)
        with self.assertRaisesRegex(ValueError, '缺少关节'):
            check_ready({'capabilities': {STREAM: {'supported': False, 'reason': '引擎缺少关节输出'}}})

    def test_fab_hybrid_can_drive_simulation_and_drops_invalid_frames(self):
        fixture = hybrid_fixture.HybridTests()
        fixture.setUp()
        runtime, visual, estimate = fixture.runtime, fixture.visual, fixture.e
        estimate.diagnostics.update(observation_source='fab', sam_single_person=True)
        visual.context_check = lambda *, allow_instanthmr, allow_fab=False: None if allow_fab else 'FAB 入口未启用'
        now = estimate.captured_mono_ns / 1e9
        runtime.capture(('left', 'right'), now)
        viewer = SimpleNamespace(motion_source='sam_hand_imu', sam_hand_imu_runtime=runtime)
        with self.assertRaisesRegex(ValueError, 'FAB 入口'):
            selected_sample(viewer, ('left',), ('left',))
        sample, _ = selected_sample(viewer, ('left',), ('left',), allow_fab=True)
        self.assertEqual(sample['visual_backend'], 'fab')
        self.assertEqual(set(sample['device_ages_ms']), {'left_hand'})

        class VisiblePreview(QObject):
            def isVisible(self):
                return True

        preview = VisiblePreview()
        bridge = PoseBridge(preview)
        matrices, _ = runtime.compose(('left',), now)
        bridge.publish('fab_hand_imu', matrices)
        packet = json.loads(bridge.latest(-1))
        self.assertEqual(packet['source'], 'FAB + 手背 IMU')
        self.assertEqual(len(packet['rotations']), 15)

        self.assertEqual(readiness(fixture.engine, pose_runtime=runtime, now=now), [])
        x1 = LiveRetargeter(fixture.engine, URDF, pose_runtime=runtime)
        joints, _ = x1.step(now=now)
        self.assertEqual(len(joints), 12)
        self.assertTrue(np.isfinite(joints).all())

        # The same sampled arm and palm can enter the two simulation solvers.
        payload = sample['sides']['left']
        moved = tuple(point + offset for point, offset in zip(
            payload['points'], (np.zeros(3), np.zeros(3), np.array([.01, 0., 0.]))))
        scene = SceneArm(scene_fixture(), np.full(6, -3.), np.full(6, 3.))
        targets = position_targets(scene, np.eye(3), payload['points'], moved)
        joints, _, _ = scene.fit(None, scene.neutral, .1, payload['hand'], positions=targets)
        self.assertTrue(np.isfinite(joints).all())
        model = arm_fixture()
        points = shoulder_relative_points(payload)
        initial = np.array([0., -25., 60., -10., 0., 0.])
        follower = WristFollower(model, points, initial, .55, hand_reference=payload['hand'], wrist_pivot=True)
        joints, _, _ = follower.solve(shoulder_relative_points(dict(payload, points=moved)), hand=payload['hand'])
        self.assertTrue(np.isfinite(joints).all())

        visual.note_unavailable(visual.epoch, estimate.captured_mono_ns+1, '多人入镜')
        with self.assertRaisesRegex(SamFrameUnavailable, '多人入镜'):
            runtime.sample(('left',), ('left',), now=now, allow_fab=True)

    def test_fab_on_demand_mesh_contract_and_static_faces_cache(self):
        pose = {name: np.zeros(shape, np.float32) for name, shape in FIELDS.items()}
        pose['pred_global_rots'][:] = np.eye(3)
        pose['pred_cam_t'][:] = [0.15, -0.05, 2.4]
        with TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            faces_cache = {}
            for kind, n_verts, n_faces in (('mhr', 12, 8), ('smpl', 9, 6)):
                v_path = folder / f'mesh_{kind}_000001_1_p00.npy'
                f_path = folder / f'faces_mesh_{kind}.npy'
                verts = np.linspace(-0.5, 0.5, n_verts * 3, dtype=np.float32).reshape(n_verts, 3)
                faces = np.arange(n_faces * 3, dtype=np.uint32).reshape(n_faces, 3) % n_verts
                np.save(v_path, verts)
                np.save(f_path, faces)
                event = dict(
                    mesh_path=str(v_path),
                    faces_path=str(f_path),
                    mesh_kind=kind,
                    mesh_includes_cam_t=False,
                    mesh_coordinate_frame='opencv_camera_local_m',
                )
                frame = read_mesh(event, folder, faces_cache, pose, 123456)
                self.assertEqual(frame.model_kind, kind)
                self.assertEqual(frame.source, 'fab')
                self.assertFalse(frame.vertices_in_camera_world)
                np.testing.assert_allclose(frame.cam_t, pose['pred_cam_t'])
                self.assertIn(str(f_path), faces_cache)
                # Remove faces file after first frame to prove static cache reuse
                f_path.unlink()
                frame2 = read_mesh(event, folder, faces_cache, pose, 123457)
                self.assertEqual(frame2.faces.shape, (n_faces, 3))

            # Absent mesh_path returns None (include_mesh=False path)
            self.assertIsNone(read_mesh({'mesh_path': None, 'faces_path': None}, folder, faces_cache, pose, 1))

            # Wrong translation convention or escaped path must be rejected
            with self.assertRaisesRegex(ValueError, '平移约定'):
                read_mesh(
                    dict(mesh_path=str(v_path), faces_path=str(folder / 'faces_mesh_smpl.npy'),
                         mesh_kind='smpl', mesh_includes_cam_t=True),
                    folder, faces_cache, pose, 2,
                )

    def test_fab_dialog_execution_options_default_to_auto(self):
        from PySide6 import QtWidgets
        from optusbproj_ubuntu.fab_dialog import FabDialog

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with TemporaryDirectory() as studio_dir:
            studio = Path(studio_dir)
            (studio / 'studio_paths.py').write_text('# stub\n', encoding='utf-8')
            dialog = FabDialog(None, studio)
            modes = [dialog.execution.itemData(i) for i in range(dialog.execution.count())]
            self.assertEqual(modes, ['auto', 'compiled', 'eager'])
            self.assertEqual(dialog.execution.currentData(), 'auto')
            dialog._apply()
            self.assertIsNotNone(dialog.settings)
            self.assertEqual(dialog.settings['config']['execution'], 'auto')
            self.assertEqual(dialog.settings['signature'], 'fab-s-auto-mhr127-v1')
            dialog.close()

            # Restoring a previous explicit compiled profile preserves selection
            restored = FabDialog(None, studio, previous={'config': {'execution': 'compiled', 'fit': True, 'mesh_kind': 'smpl'}})
            self.assertEqual(restored.execution.currentData(), 'compiled')
            restored._apply()
            self.assertEqual(restored.settings['config']['execution'], 'compiled')
            self.assertTrue(restored.settings['config']['fit'])
            self.assertEqual(restored.settings['signature'], 'fab-s-compiled-mhr127-v1-smpl')
            restored.close()
            app.processEvents()
