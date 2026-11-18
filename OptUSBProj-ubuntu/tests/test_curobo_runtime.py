"""CPU-only boundary tests for optional GPU IK: no simulator or devices."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from optusbproj_ubuntu.curobo_experiment import models_and_axes
from optusbproj_ubuntu.curobo_runtime import CuroboAdapter
from optusbproj_ubuntu.pose import PoseEngine
from optusbproj_ubuntu.scene_robot_solver import SceneSolver
from optusbproj_ubuntu.scene_robot_state import sides_from_transforms
from optusbproj_ubuntu.real_robot_shared import shared_task_config


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.models,self.axes=models_and_axes()
        self.rest=PoseEngine().transforms(include_natural=False)
        self.owner=SceneSolver(self.models,self.axes,self.rest)
        self.previous={s:m.neutral.copy() for s,m in self.models.items()}
        self.sample=dict(sides=sides_from_transforms(self.rest,('left','right'),('left','right')),
                         task='positions',scale='segments',solver_mode='curobo',
                         segment_orientation=True,segment_weight=.2)

    def test_deduplicate_full_target_but_keep_step_limit_and_hand_updates(self):
        with patch('optusbproj_ubuntu.curobo_runtime.CuroboProcess') as process:
            client=process.return_value
            client.solve.side_effect=lambda frames,seed,criteria:(seed+.2,True)
            adapter=CuroboAdapter(self.models)
            step=np.full(6,.05)
            r=adapter.solve(self.owner,self.sample,self.previous,step)
            for s in self.previous:np.testing.assert_allclose(r.targets[s]-self.previous[s],step)
            r2=adapter.solve(self.owner,self.sample,r.targets,step)
            self.assertEqual(client.solve.call_count,1)
            for s in self.previous:np.testing.assert_allclose(r2.targets[s]-r.targets[s],step)
            self.sample['sides']['left']['hand']=Rotation.from_euler('x',.1).as_matrix()@self.sample['sides']['left']['hand']
            adapter.solve(self.owner,self.sample,r2.targets,step)
            self.assertEqual(client.solve.call_count,2)
            self.assertEqual(client.solve.call_args.args[2]['left_upper'],(2.5,.2))

    def test_inactive_side_and_palm_are_zero_weight_and_not_output(self):
        self.sample['sides'].pop('right');self.sample['sides']['left']['hand']=None
        with patch('optusbproj_ubuntu.curobo_runtime.CuroboProcess') as process:
            client=process.return_value
            client.solve.side_effect=lambda frames,seed,criteria:(seed,True)
            r=CuroboAdapter(self.models).solve(self.owner,self.sample,self.previous,np.ones(6))
            self.assertEqual(set(r.targets),{'left'})
            criteria=client.solve.call_args.args[2]
            self.assertEqual(criteria['right_wrist'],(0.,0.))
            self.assertEqual(criteria['left_wrist'],(5.,0.))

    def test_failure_and_out_of_limits_do_not_produce_candidate(self):
        with patch('optusbproj_ubuntu.curobo_runtime.CuroboProcess') as process:
            client=process.return_value
            client.solve.return_value=(np.zeros(12),False)
            adapter=CuroboAdapter(self.models)
            with self.assertRaisesRegex(RuntimeError,'不发送'):
                adapter.solve(self.owner,self.sample,self.previous,np.ones(6))
            client.solve.return_value=(np.full(12,100.),True)
            with self.assertRaisesRegex(ValueError,'限位'):
                adapter.solve(self.owner,self.sample,self.previous,np.ones(6))

    def test_no_silent_vector_fallback(self):
        with self.assertRaisesRegex(ValueError,'肘腕位置'):
            shared_task_config(dict(task='vectors',solver_mode='curobo'))
        self.sample['task']='vectors'
        with patch('optusbproj_ubuntu.curobo_runtime.CuroboProcess') as process:
            with self.assertRaisesRegex(ValueError,'肘腕位置'):
                self.owner.solve(self.sample,self.previous,120,240,.05)
            process.assert_not_called()

if __name__=='__main__':unittest.main()
