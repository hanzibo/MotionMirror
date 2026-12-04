"""Global dark/light studio design system with automatic OS color-scheme sync."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets

THEME_DARK_NAME = "dongying-dark-studio-v1"
THEME_LIGHT_NAME = "dongying-light-studio-v1"
THEME_NAME = THEME_DARK_NAME  # Backward-compatible alias.

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
DARK_THEME_PATH = ASSETS_DIR / "theme_dark.qss"
LIGHT_THEME_PATH = ASSETS_DIR / "theme_light.qss"
THEME_PATH = DARK_THEME_PATH  # Backward-compatible alias.

PALETTE_TOKENS = {
    "window": "#12151B",
    "window_text": "#E2E8F0",
    "base": "#141821",
    "alternate_base": "#181D27",
    "tooltip_base": "#1E2533",
    "tooltip_text": "#E2E8F0",
    "text": "#E2E8F0",
    "button": "#222938",
    "button_text": "#E2E8F0",
    "bright_text": "#FFFFFF",
    "highlight": "#0284C7",
    "highlighted_text": "#FFFFFF",
    "link": "#38BDF8",
    "link_visited": "#818CF8",
    "mid": "#2A3346",
    "dark": "#0D1015",
    "light": "#334155",
    "disabled_text": "#566175",
    "disabled_highlight": "#1E293B",
    "placeholder": "#64748B",
}

LIGHT_PALETTE_TOKENS = {
    "window": "#F1F5F9",
    "window_text": "#0F172A",
    "base": "#FFFFFF",
    "alternate_base": "#F8FAFC",
    "tooltip_base": "#FFFFFF",
    "tooltip_text": "#0F172A",
    "text": "#0F172A",
    "button": "#FFFFFF",
    "button_text": "#0F172A",
    "bright_text": "#020617",
    "highlight": "#0284C7",
    "highlighted_text": "#FFFFFF",
    "link": "#0284C7",
    "link_visited": "#4F46E5",
    "mid": "#CBD5E1",
    "dark": "#94A3B8",
    "light": "#FFFFFF",
    "disabled_text": "#94A3B8",
    "disabled_highlight": "#E2E8F0",
    "placeholder": "#64748B",
}

_THEME_LISTENERS: list[Callable[[str], None]] = []


def _build_palette(tokens: dict[str, str]) -> QtGui.QPalette:
    palette = QtGui.QPalette()
    color = QtGui.QColor
    role = QtGui.QPalette.ColorRole
    group = QtGui.QPalette.ColorGroup

    mapping = (
        (role.Window, tokens["window"]),
        (role.WindowText, tokens["window_text"]),
        (role.Base, tokens["base"]),
        (role.AlternateBase, tokens["alternate_base"]),
        (role.ToolTipBase, tokens["tooltip_base"]),
        (role.ToolTipText, tokens["tooltip_text"]),
        (role.Text, tokens["text"]),
        (role.Button, tokens["button"]),
        (role.ButtonText, tokens["button_text"]),
        (role.BrightText, tokens["bright_text"]),
        (role.Highlight, tokens["highlight"]),
        (role.HighlightedText, tokens["highlighted_text"]),
        (role.Link, tokens["link"]),
        (role.LinkVisited, tokens["link_visited"]),
        (role.Mid, tokens["mid"]),
        (role.Dark, tokens["dark"]),
        (role.Light, tokens["light"]),
        (role.PlaceholderText, tokens["placeholder"]),
    )
    for color_role, hex_value in mapping:
        palette.setColor(color_role, color(hex_value))

    disabled_text = color(tokens["disabled_text"])
    for color_role in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(group.Disabled, color_role, disabled_text)
    palette.setColor(group.Disabled, role.Highlight, color(tokens["disabled_highlight"]))
    palette.setColor(group.Disabled, role.HighlightedText, disabled_text)
    return palette


def build_dark_palette() -> QtGui.QPalette:
    """Create a cohesive charcoal dark QPalette matching theme_dark.qss."""
    return _build_palette(PALETTE_TOKENS)


def build_light_palette() -> QtGui.QPalette:
    """Create a cohesive cool-slate light QPalette matching theme_light.qss."""
    return _build_palette(LIGHT_PALETTE_TOKENS)


def _query_gnome_color_scheme() -> str | None:
    """Read GNOME/Ubuntu desktop color-scheme preference via gsettings."""
    exe = shutil.which("gsettings")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "get", "org.gnome.desktop.interface", "color-scheme"],
            capture_output=True,
            text=True,
            timeout=0.4,
            check=False,
        )
        value = out.stdout.strip().strip("'\"").lower()
        if "dark" in value:
            return "dark"
        if "light" in value:
            return "light"
        if value == "default":
            theme_out = subprocess.run(
                [exe, "get", "org.gnome.desktop.interface", "gtk-theme"],
                capture_output=True,
                text=True,
                timeout=0.4,
                check=False,
            )
            gtk_theme = theme_out.stdout.strip().strip("'\"").lower()
            return "dark" if "dark" in gtk_theme else "light"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _scheme_from_qt_enum(color_scheme) -> str | None:
    if color_scheme == QtCore.Qt.ColorScheme.Dark:
        return "dark"
    if color_scheme == QtCore.Qt.ColorScheme.Light:
        return "light"
    return None


def detect_system_scheme(app: QtWidgets.QApplication | None = None) -> str:
    """Detect the current OS color scheme ('dark' or 'light')."""
    target = app or QtWidgets.QApplication.instance()
    if target is not None and hasattr(target, "styleHints"):
        resolved = _scheme_from_qt_enum(target.styleHints().colorScheme())
        if resolved is not None:
            return resolved

    gnome = _query_gnome_color_scheme()
    if gnome is not None:
        return gnome

    if target is not None and isinstance(target, QtWidgets.QApplication):
        initial_lightness = target.property("studio_initial_window_lightness")
        if isinstance(initial_lightness, int):
            return "dark" if initial_lightness < 128 else "light"
        lightness = target.palette().color(QtGui.QPalette.ColorRole.Window).lightness()
        return "dark" if lightness < 128 else "light"

    return "dark"


def current_theme_scheme(app: QtWidgets.QApplication | None = None) -> str:
    """Return active studio theme scheme ('dark' or 'light')."""
    target = app or QtWidgets.QApplication.instance()
    if target is not None:
        active = target.property("studio_theme_scheme")
        if active in ("dark", "light"):
            return active
    return "dark"


def load_stylesheet(path: Path | None = None, *, scheme: str = "dark") -> str:
    """Read the dark or light studio QSS stylesheet from disk."""
    target_path = path or (LIGHT_THEME_PATH if scheme == "light" else DARK_THEME_PATH)
    return target_path.read_text(encoding="utf-8")


def register_theme_listener(callback: Callable[[str], None]) -> None:
    """Register a callback invoked as callback(scheme) whenever theme switches."""
    if callback not in _THEME_LISTENERS:
        _THEME_LISTENERS.append(callback)


def _notify_theme_listeners(scheme: str) -> None:
    alive: list[Callable[[str], None]] = []
    for callback in list(_THEME_LISTENERS):
        try:
            keep = callback(scheme)
        except RuntimeError:
            # Target Qt/VTK widget was deleted.
            continue
        except Exception:
            alive.append(callback)
            continue
        if keep is not False:
            alive.append(callback)
    _THEME_LISTENERS[:] = alive


class _SystemThemeWatcher(QtCore.QObject):
    """Listens to Qt6 colorSchemeChanged and (on GNOME desktop) gsettings monitor."""

    def __init__(self, app: QtWidgets.QApplication) -> None:
        super().__init__(app)
        self.app = app
        self._gsettings_proc: QtCore.QProcess | None = None

        hints = app.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_qt_scheme_changed)

        # Event-driven fallback for Ubuntu/GNOME sessions where Qt portal signals
        # may not fire; skipped under offscreen headless tests.
        platform = os.environ.get("QT_QPA_PLATFORM", "").lower()
        exe = shutil.which("gsettings")
        if exe and platform != "offscreen":
            proc = QtCore.QProcess(self)
            proc.readyReadStandardOutput.connect(self._on_gsettings_output)
            proc.start(exe, ["monitor", "org.gnome.desktop.interface", "color-scheme"])
            self._gsettings_proc = proc
            app.aboutToQuit.connect(self._stop_monitor)

    def _stop_monitor(self) -> None:
        if self._gsettings_proc is not None:
            try:
                self._gsettings_proc.terminate()
                self._gsettings_proc.waitForFinished(300)
                if self._gsettings_proc.state() != QtCore.QProcess.ProcessState.NotRunning:
                    self._gsettings_proc.kill()
            except RuntimeError:
                pass
            self._gsettings_proc = None

    def _on_qt_scheme_changed(self, color_scheme) -> None:
        if self.app.property("studio_theme_mode") != "auto":
            return
        resolved = _scheme_from_qt_enum(color_scheme) or detect_system_scheme(self.app)
        _apply_resolved_scheme(self.app, resolved, mode="auto", force=False)

    def _on_gsettings_output(self) -> None:
        if self._gsettings_proc is None:
            return
        raw = bytes(self._gsettings_proc.readAllStandardOutput()).decode("utf-8", "ignore")
        if self.app.property("studio_theme_mode") != "auto":
            return
        lowered = raw.lower()
        if "prefer-dark" in lowered:
            resolved = "dark"
        elif "prefer-light" in lowered or "'default'" in lowered or "default" in lowered:
            resolved = _query_gnome_color_scheme() or "light"
        else:
            resolved = detect_system_scheme(self.app)
        _apply_resolved_scheme(self.app, resolved, mode="auto", force=False)


def _ensure_watcher(app: QtWidgets.QApplication) -> _SystemThemeWatcher:
    watcher = getattr(app, "_studio_theme_watcher", None)
    if watcher is None:
        watcher = _SystemThemeWatcher(app)
        app._studio_theme_watcher = watcher
    return watcher


def _apply_resolved_scheme(
    app: QtWidgets.QApplication,
    resolved: str,
    *,
    mode: str,
    force: bool,
) -> bool:
    theme_name = THEME_LIGHT_NAME if resolved == "light" else THEME_DARK_NAME
    app.setProperty("studio_theme_mode", mode)
    if not force and app.property("studio_theme") == theme_name:
        return False

    app.setStyle("Fusion")
    app.setPalette(build_light_palette() if resolved == "light" else build_dark_palette())
    app.setStyleSheet(load_stylesheet(scheme=resolved))
    app.setProperty("studio_theme", theme_name)
    app.setProperty("studio_theme_scheme", resolved)
    _notify_theme_listeners(resolved)
    return True


def apply_studio_theme(
    app: QtWidgets.QApplication | None = None,
    *,
    scheme: str = "auto",
    force: bool = False,
) -> bool:
    """Apply Fusion style, palette, and studio QSS to the QApplication.

    `scheme`:
      - `"auto"` (default): follows OS dark/light theme and watches live changes.
      - `"dark"` / `"light"`: pins a specific theme until switched back to `"auto"`.
    Returns True if the stylesheet was applied/changed on this call.
    """
    target = app or QtWidgets.QApplication.instance()
    if target is None or not isinstance(target, QtWidgets.QApplication):
        return False
    if scheme not in ("auto", "dark", "light"):
        raise ValueError(f"Unsupported studio theme scheme: {scheme!r}")

    if target.property("studio_initial_window_lightness") is None:
        lightness = target.palette().color(QtGui.QPalette.ColorRole.Window).lightness()
        target.setProperty("studio_initial_window_lightness", int(lightness))

    _ensure_watcher(target)
    resolved = detect_system_scheme(target) if scheme == "auto" else scheme
    return _apply_resolved_scheme(target, resolved, mode=scheme, force=force)


def set_widget_role(widget: QtWidgets.QWidget, role: str | None) -> None:
    """Assign a semantic QSS role property and repolish the widget."""
    widget.setProperty("role", role)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
