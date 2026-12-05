"""Persist the desktop theme and apply colours to Matplotlib artists."""

from dataclasses import dataclass
import os
from pathlib import Path

from matplotlib.figure import Figure

@dataclass(frozen=True)
class ThemeColors:
    window: str
    panel: str
    text: str
    grid: str
    hover: str


THEME_COLORS = {
    "light": ThemeColors("#f7f8fa", "#ffffff", "#19212b", "#adb5bf", "#e4e9ef"),
    "dark": ThemeColors("#20252d", "#191d24", "#e5ebf5", "#8793a3", "#38424f"),
}


def theme_file() -> Path:
    config_dir = os.getenv("LOCALAPPDATA") or os.getenv("XDG_CONFIG_HOME")
    directory = Path(config_dir) if config_dir else Path.home() / ".config"
    return directory / "DeltaHedgingLab" / "theme.txt"


def load_theme(path: Path) -> str:
    try:
        theme = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        legacy_path = path.parent.parent / "NVDAHedgingDesktop" / path.name
        try:
            legacy_theme = legacy_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            return "light"
        if legacy_theme not in THEME_COLORS:
            return "light"
        try:
            save_theme(path, legacy_theme)
        except OSError:
            pass
        return legacy_theme
    except (OSError, UnicodeError):
        return "light"
    return theme if theme in THEME_COLORS else "light"


def save_theme(path: Path, theme: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(theme + "\n", encoding="utf-8")


def style_figure(figure: Figure, colors: ThemeColors) -> None:
    figure.set_facecolor(colors.window)
    for axis in figure.axes:
        axis.set_facecolor(colors.panel)
        axis.tick_params(colors=colors.text)
        axis.title.set_color(colors.text)
        for dimension in (axis.xaxis, axis.yaxis):
            dimension.label.set_color(colors.text)
            dimension.get_offset_text().set_color(colors.text)
        for spine in axis.spines.values():
            spine.set_color(colors.grid)
        axis.grid(color=colors.grid, alpha=.25)
        for line in axis.lines:
            if line.get_linestyle() == "--":
                line.set_color(colors.grid)
        legend = axis.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(colors.panel)
            legend.get_frame().set_edgecolor(colors.grid)
            for label in legend.get_texts():
                label.set_color(colors.text)


