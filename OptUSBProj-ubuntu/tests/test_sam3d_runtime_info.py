"""Source identity and state compatibility without camera/model/GPU loading."""
import tempfile
from pathlib import Path
import unittest

from optusbproj_ubuntu.sam3d_runtime_info import (implementation_fingerprint,
                                               optimization_snapshot, record_runtime,
                                               backbone_identity)


class RuntimeInfoTests(unittest.TestCase):
    def test_untracked_sources_and_flags_change_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'fast_execution.py').write_text('version1')
            first=implementation_fingerprint(root, {'SECRET':'not recorded'})
            (root/'fast_execution.py').write_text('version2')
            second=implementation_fingerprint(root,{})
            self.assertNotEqual(first['id'],second['id'])
            third=implementation_fingerprint(root,{'BODYSTUDIO_BODY_IO':'0'})
            self.assertNotEqual(second['id'],third['id'])
            self.assertNotIn('SECRET',str(first))
            self.assertIsNone(first['studio_head'])

    def test_old_workers_unknown_and_snapshots_owned(self):
        self.assertEqual(optimization_snapshot({'type':'ready'}),{})
        old={'feedback_cache':{'enabled':True}}
        snapshot=optimization_snapshot(old)
        old['feedback_cache']['enabled']=False
        self.assertTrue(snapshot['feedback_cache']['enabled'])
        self.assertEqual(optimization_snapshot({'runtime_status':{'execution':{}}}),{'execution':{}})

    def test_recording_keeps_separate_model_runs(self):
        registry={}
        record_runtime(registry,None)
        record_runtime(registry,{'run_id':'a','frame_status':{}})
        record_runtime(registry,{'run_id':'b','frame_status':{}})
        record_runtime(registry,{'run_id':'a','frame_status':{'updated':True}})
        self.assertEqual(set(registry),{'a','b'})
        self.assertTrue(registry['a']['frame_status']['updated'])

    def test_embedl_resource_and_execution_are_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'embedl_backbone.py'
            source.write_text('version1')
            first=implementation_fingerprint(root,{})
            source.write_text('version2')
            self.assertNotEqual(first['id'],implementation_fingerprint(root,{})['id'])
            engine=root/'backbone.engine';engine.write_bytes(b'test-engine')
            state={'backbone':{'engine':str(engine),'calls':12,'precision':'INT8/FP16 mixed'}}
            snapshot=optimization_snapshot({'runtime_status':state})
            self.assertEqual(snapshot['backbone']['calls'],12)
            self.assertEqual(backbone_identity(snapshot)['size_bytes'],11)
            self.assertIsNone(backbone_identity({}))
            engine.unlink()
            self.assertEqual(backbone_identity(snapshot)['stat_error'],'FileNotFoundError')


if __name__=='__main__':unittest.main()
