"""Resolve Studio modules in packaged and older flat checkouts."""
from importlib import import_module
from pathlib import Path


def studio_module_name(root, qualified_name):
    if (Path(root) / 'studio' / '__init__.py').is_file():
        return qualified_name
    return qualified_name.rsplit('.', 1)[-1]


def load_launch_config(root):
    return import_module(studio_module_name(root, 'studio.core.launch_config')).LaunchConfig
