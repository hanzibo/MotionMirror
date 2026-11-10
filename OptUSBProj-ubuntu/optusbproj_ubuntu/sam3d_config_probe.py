"""Validate Studio configuration without importing Torch, Qt or loading assets."""
import json
import sys
from pathlib import Path
import subprocess


def normalize_settings(settings):
    """Revalidate against the current Studio schema, including legacy defaults."""
    root=str(Path(settings['studio']).expanduser().resolve())
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),root,
                           json.dumps(settings['config'])],
                          capture_output=True,text=True,timeout=15)
    if result.returncode:
        raise ValueError(result.stderr[-2000:])
    return dict(settings,**json.loads(result.stdout))

if __name__ == '__main__':
    root = Path(sys.argv[1]).expanduser().resolve()
    sys.path.insert(0, str(root))
    from launch_config import LaunchConfig
    from backends import missing_resources, BACKENDS
    config = LaunchConfig.from_dict(json.loads(sys.argv[2]))
    missing = missing_resources(config.backend, config)
    if missing:
        raise ValueError('缺少资源：' + ', '.join(missing))
    print(json.dumps(dict(config=config.to_dict(), signature=config.config_id,
                         launcher=str(BACKENDS[config.backend]['launcher']))))
