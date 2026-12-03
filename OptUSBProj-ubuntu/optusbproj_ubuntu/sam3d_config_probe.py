"""Validate Studio configuration without importing Torch, Qt or loading assets."""
import json
import sys
from pathlib import Path
import subprocess


def normalize_settings(settings):
    """Revalidate against the current Studio schema, including legacy defaults."""
    root=str(Path(settings['studio']).expanduser().resolve())
    config = dict(settings['config'], one_euro_enabled=False, smpl_smoothing=False)
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),root,
                           json.dumps(config)],
                          capture_output=True,text=True,timeout=15)
    if result.returncode:
        raise ValueError(result.stderr[-2000:])
    return dict(settings,**json.loads(result.stdout))

if __name__ == '__main__':
    from importlib import import_module
    from sam3d_studio_layout import load_launch_config, studio_module_name

    root = Path(sys.argv[1]).expanduser().resolve()
    sys.path.insert(0, str(root))
    backends = import_module(studio_module_name(root, 'studio.core.backends'))
    config = load_launch_config(root).from_dict(json.loads(sys.argv[2]))
    missing = backends.missing_resources(config.backend, config)
    if missing:
        raise ValueError('缺少资源：' + ', '.join(missing))
    print(json.dumps(dict(config=config.to_dict(), signature=config.config_id,
                         launcher=str(backends.BACKENDS[config.backend]['launcher']))))
