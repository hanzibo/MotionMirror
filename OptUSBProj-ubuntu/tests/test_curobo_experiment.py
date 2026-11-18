"""URDF contract tests run without cuRobo, Torch, a GPU, or robot hardware."""
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.curobo_experiment import export_robot, models_and_axes, SIDES


def urdf_fk(path, values):
    world = {'base': np.eye(4)}
    pending = list(ET.parse(path).getroot().findall('joint'))
    while pending:
        progress = False
        for node in pending[:]:
            parent = node.find('parent').get('link')
            if parent not in world:
                continue
            origin = node.find('origin')
            T = np.eye(4)
            T[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
            T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
            if node.get('type') == 'revolute':
                axis = np.fromstring(node.find('axis').get('xyz'), sep=' ')
                T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(axis*values[node.get('name')]).as_matrix()
            world[node.find('child').get('link')] = world[parent] @ T
            pending.remove(node)
            progress = True
        if not progress:
            raise ValueError('Disconnected URDF graph')
    return world


class ExportTests(unittest.TestCase):
    def test_exact_poe_chain_including_nonzero_reference(self):
        models, _ = models_and_axes()
        with tempfile.TemporaryDirectory() as folder:
            config = export_robot(folder, models)
            data = json.loads(config.read_text())['robot_cfg']['kinematics']
            self.assertEqual(len(data['cspace']['joint_names']), 12)
            self.assertEqual(data['collision_spheres'], {})
            rng = np.random.default_rng(17)
            for sample in range(25):
                q = {side: (models[side].neutral if sample == 0 else rng.uniform(-2., 2., 6))
                     for side in SIDES}
                values = {f'{side}_j{i+1}': angle for side in SIDES for i, angle in enumerate(q[side])}
                actual = urdf_fk(Path(data['urdf_path']), values)
                for side in SIDES:
                    for label, expected in (
                            ('upper', models[side].segment_frame(q[side], 'upper_arm')),
                            ('forearm', models[side].segment_frame(q[side], 'forearm')),
                            ('wrist', models[side].tool_frame(q[side]))):
                        np.testing.assert_allclose(actual[f'{side}_{label}'], expected, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
