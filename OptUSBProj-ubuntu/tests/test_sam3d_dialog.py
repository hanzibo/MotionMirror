"""Launch selection and profile compatibility; no model or camera required."""
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from PySide6 import QtWidgets

from optusbproj_ubuntu.sam3d_dialog import SAM3DDialog, DEFAULT
from optusbproj_ubuntu.sam3d_config_probe import normalize_settings


class LaunchDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_import_preserves_precision_and_other_studio_fields(self):
        dialog=SAM3DDialog(settings={'config':dict(DEFAULT,backbone_precision='int8',schema_version=1,
                                                smpl_enabled=False,one_euro_target='both',one_euro_enabled=True)})
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.config()['backbone_precision'],'int8')
        self.assertEqual(dialog.config()['schema_version'],1)
        self.assertEqual(dialog.config()['one_euro_target'],'both')
        self.assertFalse(dialog.config()['one_euro_enabled'])
        self.assertFalse(dialog.fields['trt_backbone'].isEnabled())
        self.assertTrue(dialog.fields['trt_backbone'].isChecked())

    def test_presets_and_constraints(self):
        dialog=SAM3DDialog();self.addCleanup(dialog.close)
        self.assertEqual(dialog.config()['backbone_precision'],'fp16')
        dialog.presets.setCurrentIndex(3)
        config=dialog.config()
        self.assertEqual((config['backend'],config['image_size'],config['backbone_precision']),('fast',384,'int8'))
        dialog.fields['mode'].setCurrentIndex(1)
        self.assertEqual(dialog.config()['backbone_precision'],'fp16')
        self.assertEqual(dialog.config()['image_size'],512)
        dialog.presets.setCurrentIndex(2)
        self.assertEqual(dialog.config()['backend'],'standard')
        self.assertFalse(dialog.config()['trt_backbone'])
        dialog.presets.setCurrentIndex(3)
        self.assertEqual(dialog.config()['backbone_precision'],'int8')
        self.assertTrue(dialog.config()['trt_backbone'])

        dialog.presets.setCurrentIndex(4)
        config=dialog.config()
        self.assertEqual((config['backend'],config['mode'],config['image_size'],config['backbone_precision']),
                         ('fast','body',512,'int8'))
        self.assertTrue(config['trt_backbone'])
        dialog.presets.setCurrentIndex(1)
        self.assertEqual(dialog.config()['backbone_precision'],'fp16')

    def test_legacy_profile_signature_is_refreshed(self):
        original={'studio':'/tmp/studio','config':{'backend':'fast'},'signature':'old','imgsz':384}
        normalized={'config':dict(DEFAULT),'signature':'new','launcher':'/tmp/studio/run-fast.sh'}
        with patch('optusbproj_ubuntu.sam3d_config_probe.subprocess.run',return_value=
                   SimpleNamespace(returncode=0,stdout=json.dumps(normalized))) as run:
            actual=normalize_settings(original)
        self.assertEqual(actual['signature'],'new')
        self.assertEqual(actual['config']['backbone_precision'],'fp16')
        self.assertEqual(original['signature'],'old')
        self.assertEqual(actual['imgsz'],384)
        self.assertIn('sam3d_config_probe.py',run.call_args.args[0][1])


if __name__=='__main__':unittest.main()
