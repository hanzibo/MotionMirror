"""Global dark studio design system and QSS theme loader for MotionMirror Studio."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtGui, QtWidgets

THEME_NAME = "dongying-dark-studio-v1"
THEME_PATH = Path(__file__).resolve().parent.parent / "assets" / "theme_dark.qss"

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
    "placeholder": "#64748B",
}


def build_dark_palette() -> QtGui.QPalette:
    """Create a cohesive charcoal dark QPalette matching theme_dark.qss."""
    palette = QtGui.QPalette()
    color = QtGui.QColor
    role = QtGui.QPalette.ColorRole
    group = QtGui.QPalette.ColorGroup

    mapping = (
        (role.Window, PALETTE_TOKENS["window"]),
        (role.WindowText, PALETTE_TOKENS["window_text"]),
        (role.Base, PALETTE_TOKENS["base"]),
        (role.AlternateBase, PALETTE_TOKENS["alternate_base"]),
        (role.ToolTipBase, PALETTE_TOKENS["tooltip_base"]),
        (role.ToolTipText, PALETTE_TOKENS["tooltip_text"]),
        (role.Text, PALETTE_TOKENS["text"]),
        (role.Button, PALETTE_TOKENS["button"]),
        (role.ButtonText, PALETTE_TOKENS["button_text"]),
        (role.BrightText, PALETTE_TOKENS["bright_text"]),
        (role.Highlight, PALETTE_TOKENS["highlight"]),
        (role.HighlightedText, PALETTE_TOKENS["highlighted_text"]),
        (role.Link, PALETTE_TOKENS["link"]),
        (role.LinkVisited, PALETTE_TOKENS["link_visited"]),
        (role.Mid, PALETTE_TOKENS["mid"]),
        (role.Dark, PALETTE_TOKENS["dark"]),
        (role.Light, PALETTE_TOKENS["light"]),
        (role.PlaceholderText, PALETTE_TOKENS["placeholder"]),
    )
    for color_role, hex_value in mapping:
        palette.setColor(color_role, color(hex_value))

    disabled_text = color(PALETTE_TOKENS["disabled_text"])
    for color_role in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(group.Disabled, color_role, disabled_text)
    palette.setColor(group.Disabled, role.Highlight, color("#1E293B"))
    palette.setColor(group.Disabled, role.HighlightedText, disabled_text)
    return palette


def load_stylesheet(path: Path = THEME_PATH) -> str:
    """Read the dark studio QSS stylesheet from disk."""
    return path.read_text(encoding="utf-8")


def apply_studio_theme(
    app: QtWidgets.QApplication | None = None,
    *,
    force: bool = False,
) -> bool:
    """Apply Fusion style, dark QPalette, and studio QSS to the QApplication.

    Idempotent by default so tests or secondary callers do not reset user state.
    Returns True if the theme was applied on this call.
    """
    target = app or QtWidgets.QApplication.instance()
    if target is None or not isinstance(target, QtWidgets.QApplication):
        return False
    if not force and target.property("studio_theme") == THEME_NAME:
        return False

    target.setStyle("Fusion")
    target.setPalette(build_dark_palette())
    target.setStyleSheet(load_stylesheet())
    target.setProperty("studio_theme", THEME_NAME)
    return True


def set_widget_role(widget: QtWidgets.QWidget, role: str | None) -> None:
    """Assign a semantic QSS role property and repolish the widget."""
    widget.setProperty("role", role)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
