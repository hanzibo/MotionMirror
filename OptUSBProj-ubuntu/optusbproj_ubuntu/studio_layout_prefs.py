"""Presentation-only workspace layout presets and per-machine persistence.

Stores splitter ratio, active layout preset, and PiP visibility beside
settings_path (`studio_layout.json`). Switching presets never touches
acquisition, inference, calibration, or robot control state.
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6 import QtCore

# key -> (display_label, viewport_ratio, preferred_tab_name_or_None, pip_visible)
LAYOUT_PRESETS: dict[str, tuple[str, float, str | None, bool]] = {
    "standard": ("默认工作台", 0.59, None, False),
    "presentation": ("演示大屏", 0.74, "动捕预览", True),
    "engineering": ("工程调试", 0.50, "视觉观测", False),
    "robot": ("真机监控", 0.54, "机器人", True),
}

DEFAULT_PREFS = {
    "preset": "standard",
    "splitter_ratio": 0.59,
    "pip_visible": False,
}


def prefs_path(settings_path: Path) -> Path:
    return Path(settings_path).with_name("studio_layout.json")


def load_layout_prefs(settings_path: Path) -> dict:
    """Load saved studio layout preferences with safe bounds validation."""
    result = dict(DEFAULT_PREFS)
    try:
        raw = json.loads(prefs_path(settings_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return result
    if not isinstance(raw, dict):
        return result
    preset = raw.get("preset")
    if isinstance(preset, str) and preset in LAYOUT_PRESETS:
        result["preset"] = preset
    ratio = raw.get("splitter_ratio")
    if isinstance(ratio, (int, float)) and 0.25 <= float(ratio) <= 0.85:
        result["splitter_ratio"] = round(float(ratio), 4)
    pip = raw.get("pip_visible")
    if isinstance(pip, bool):
        result["pip_visible"] = pip
    return result


def save_layout_prefs(settings_path: Path, data: dict) -> None:
    """Atomically write studio layout preferences; silently ignore I/O errors."""
    path = prefs_path(settings_path)
    payload = {
        "preset": data.get("preset", "standard")
        if data.get("preset") in LAYOUT_PRESETS
        else "standard",
        "splitter_ratio": round(
            min(0.85, max(0.25, float(data.get("splitter_ratio", 0.59)))), 4
        ),
        "pip_visible": bool(data.get("pip_visible", False)),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _apply_splitter_ratio(window, ratio: float) -> None:
    splitter = getattr(window, "workspace_splitter", None)
    if splitter is None or splitter.count() < 2:
        return
    total = sum(splitter.sizes())
    if total < 400:
        total = max(1000, window.width() or 1500)
    left = max(320, int(round(total * ratio)))
    right = max(320, total - left)
    splitter.setSizes([left, right])


def _select_tab_by_name(window, tab_name: str | None) -> None:
    if not tab_name:
        return
    tabs = getattr(window, "workspace_tabs", None)
    if tabs is None:
        return
    for index in range(tabs.count()):
        if tabs.tabText(index) == tab_name:
            tabs.setCurrentIndex(index)
            break


def apply_layout_preset(window, preset_key: str, *, persist: bool = True) -> None:
    """Switch main-window layout preset without disrupting any backend state."""
    if preset_key not in LAYOUT_PRESETS:
        return
    _label, ratio, tab_name, pip_visible = LAYOUT_PRESETS[preset_key]
    _apply_splitter_ratio(window, ratio)
    _select_tab_by_name(window, tab_name)

    stage = getattr(window, "viewport_stage", None)
    if stage is not None:
        with QtCore.QSignalBlocker(stage.pip_button):
            stage.pip_button.setChecked(pip_visible)
        stage.set_pip_visible(pip_visible)

    header = getattr(window, "studio_header", None)
    if header is not None and hasattr(header, "layout_combo"):
        idx = header.layout_combo.findData(preset_key)
        if idx >= 0 and header.layout_combo.currentIndex() != idx:
            with QtCore.QSignalBlocker(header.layout_combo):
                header.layout_combo.setCurrentIndex(idx)

    window.studio_layout_state = {
        "preset": preset_key,
        "splitter_ratio": ratio,
        "pip_visible": pip_visible,
    }
    if persist and not getattr(window, "replay_mode", False):
        save_layout_prefs(window.settings_path, window.studio_layout_state)


def install_layout_persistence(window) -> None:
    """Restore saved layout prefs and wire header preset + splitter persistence."""
    prefs = load_layout_prefs(window.settings_path)
    window.studio_layout_state = dict(prefs)

    header = getattr(window, "studio_header", None)
    if header is not None and hasattr(header, "layout_combo"):
        idx = header.layout_combo.findData(prefs["preset"])
        if idx >= 0:
            with QtCore.QSignalBlocker(header.layout_combo):
                header.layout_combo.setCurrentIndex(idx)
        header.layout_combo.currentIndexChanged.connect(
            lambda _i: apply_layout_preset(
                window, header.layout_combo.currentData(), persist=True
            )
        )

    _apply_splitter_ratio(window, prefs["splitter_ratio"])
    stage = getattr(window, "viewport_stage", None)
    if stage is not None:
        with QtCore.QSignalBlocker(stage.pip_button):
            stage.pip_button.setChecked(prefs["pip_visible"])
        stage.set_pip_visible(prefs["pip_visible"])

        def _on_pip_toggled(visible: bool) -> None:
            window.studio_layout_state["pip_visible"] = bool(visible)
            if not getattr(window, "replay_mode", False):
                save_layout_prefs(window.settings_path, window.studio_layout_state)

        stage.pip_button.toggled.connect(_on_pip_toggled)

    splitter = getattr(window, "workspace_splitter", None)
    if splitter is not None:
        def _on_splitter_moved(_pos: int, _index: int) -> None:
            sizes = splitter.sizes()
            total = sum(sizes)
            if total > 0:
                window.studio_layout_state["splitter_ratio"] = round(sizes[0] / total, 4)
                if not getattr(window, "replay_mode", False):
                    save_layout_prefs(window.settings_path, window.studio_layout_state)

        splitter.splitterMoved.connect(_on_splitter_moved)
