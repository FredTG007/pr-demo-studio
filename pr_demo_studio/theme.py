"""Visual design tokens and font resolution with clean fallbacks."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

GOOGLE = Path("/usr/share/fonts/truetype/sand-box/google")
DEJAVU = Path("/usr/share/fonts/truetype/dejavu")

# Candidate files per role, best first. The first existing file wins.
FONT_CANDIDATES: dict[str, list[Path]] = {
    "black": [GOOGLE / "Fira Sans/FiraSans-Black.ttf", GOOGLE / "Fira Sans/FiraSans-ExtraBold.ttf",
              DEJAVU / "DejaVuSans-Bold.ttf"],
    "bold": [GOOGLE / "Fira Sans/FiraSans-Bold.ttf", DEJAVU / "DejaVuSans-Bold.ttf"],
    "semibold": [GOOGLE / "Fira Sans/FiraSans-SemiBold.ttf", GOOGLE / "Fira Sans/FiraSans-Bold.ttf",
                 DEJAVU / "DejaVuSans-Bold.ttf"],
    "medium": [GOOGLE / "Fira Sans/FiraSans-Medium.ttf", GOOGLE / "Fira Sans/FiraSans-Regular.ttf",
               DEJAVU / "DejaVuSans.ttf"],
    "regular": [GOOGLE / "Fira Sans/FiraSans-Regular.ttf",
                GOOGLE / "Noto Sans/NotoSans-VariableFont_wdth,wght.ttf", DEJAVU / "DejaVuSans.ttf"],
    "mono": [GOOGLE / "IBM Plex Mono/IBMPlexMono-Medium.ttf", GOOGLE / "IBM Plex Mono/IBMPlexMono-Regular.ttf",
             DEJAVU / "DejaVuSansMono.ttf", DEJAVU / "DejaVuSansMono-Bold.ttf"],
    "mono_bold": [GOOGLE / "IBM Plex Mono/IBMPlexMono-Bold.ttf", DEJAVU / "DejaVuSansMono-Bold.ttf"],
}


def font_path(role: str) -> str | None:
    override = os.environ.get(f"PR_DEMO_FONT_{role.upper()}")
    if override and Path(override).exists():
        return override
    for cand in FONT_CANDIDATES.get(role, []) + FONT_CANDIDATES["regular"]:
        if cand.exists():
            return str(cand)
    return None


@lru_cache(maxsize=256)
def font(role: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = font_path(role)
    if path is None:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow
            return ImageFont.load_default()
    return ImageFont.truetype(path, size=size)


# ---------------------------------------------------------------- palette (RGB)
BG = (9, 12, 20)
BG_2 = (14, 19, 31)
PANEL = (19, 25, 40)
PANEL_EDGE = (44, 54, 78)
GRID = (255, 255, 255)
TEXT = (236, 241, 250)
TEXT_DIM = (148, 160, 184)
TEXT_FAINT = (92, 104, 128)
ACCENT = (124, 108, 255)      # indigo
ACCENT_2 = (34, 211, 238)     # cyan
GREEN = (52, 211, 153)
GREEN_DEEP = (16, 120, 86)
RED = (248, 113, 113)
AMBER = (251, 191, 36)
RED_DEEP = (150, 42, 42)

CATEGORY_COLORS = {
    "ui": (124, 108, 255),
    "api": (34, 211, 238),
    "tests": (52, 211, 153),
    "config": (251, 191, 36),
    "deps": (244, 114, 182),
    "docs": (148, 163, 184),
    "backend": (96, 165, 250),
    "other": (148, 163, 184),
}
