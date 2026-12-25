"""Motion-graphics composer: Pillow frame renderer piped into FFmpeg (H.264 / AAC, 1080p30).

Every chapter kind has a renderer ``_render_<kind>(chapter, local_t) -> RGBA frame``. Static art
(backgrounds, pills, banners, highlight boxes, glow strips) is pre-rendered once with 2x
supersampling in :meth:`Composer.prepare`; per-frame work is limited to cheap pastes, alpha fades,
one crop/resize for camera moves, and crossfades between chapters. Frames are rendered in parallel
worker processes (fork) and streamed in order to ``ffmpeg`` as raw RGB.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import FPS, HEIGHT, SAMPLE_RATE, WIDTH
from . import theme as T
from .diff_parser import CATEGORY_LABELS, DiffSummary
from .script_gen import Chapter, Storyboard
from .spec import Callout, DemoSpec
from .utils import StudioError, require_tool

W, H = WIDTH, HEIGHT
CHROME_H = 64
PROGRESS_H = 6
XFADE = 0.42
SS = 2  # supersampling factor for pre-rendered vector art


# ================================================================== easing
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def ease_out_cubic(x: float) -> float:
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in_out_cubic(x: float) -> float:
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out_back(x: float, s: float = 1.4) -> float:
    x = clamp(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def anim(t: float, start: float, dur: float = 0.6, fn=ease_out_cubic) -> float:
    return fn((t - start) / dur) if dur > 0 else float(t >= start)


def lerp(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


# ================================================================== drawing primitives
def rgba(c: tuple, a: int = 255) -> tuple:
    return (c[0], c[1], c[2], a)


def text_size(text: str, font) -> tuple[int, int]:
    box = font.getbbox(text)
    return box[2] - box[0], box[3] - box[1]


def text_layer(text: str, role: str, size: int, color: tuple, alpha: int = 255) -> Image.Image:
    f = T.font(role, size * SS)
    l, t, r, b = f.getbbox(text)
    asc, desc = f.getmetrics()
    img = Image.new("RGBA", (max(1, r - l + 4 * SS), asc + desc + 2 * SS), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((-l + 2 * SS, SS), text, font=f, fill=rgba(color, alpha))
    return img.resize((max(1, img.width // SS), max(1, img.height // SS)), Image.LANCZOS)


def wrap(text: str, role: str, size: int, max_w: int) -> list[str]:
    f = T.font(role, size)
    words, lines, cur = text.split(), [], ""
    for wd in words:
        trial = f"{cur} {wd}".strip()
        if text_size(trial, f)[0] <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def rounded(w: int, h: int, r: int, fill: tuple | None, outline: tuple | None = None, width: int = 0) -> Image.Image:
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), radius=r * SS, fill=fill,
                                          outline=outline, width=width * SS)
    return img.resize((w, h), Image.LANCZOS)


def shadowed(layer: Image.Image, radius: int = 22, offset: tuple[int, int] = (0, 10), opacity: int = 150) -> tuple[Image.Image, int]:
    """Return (layer with soft drop shadow, padding) — paste at (x - pad, y - pad)."""
    pad = radius * 2 + max(abs(offset[0]), abs(offset[1]))
    out = Image.new("RGBA", (layer.width + 2 * pad, layer.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", layer.size, (0, 0, 0, opacity))
    sh.putalpha(layer.getchannel("A").point(lambda v: v * opacity // 255))
    out.alpha_composite(sh, (pad + offset[0], pad + offset[1]))
    out = out.filter(ImageFilter.GaussianBlur(radius))
    out.alpha_composite(layer, (pad, pad))
    return out, pad


def pill(text: str, *, size: int = 24, fg: tuple = T.TEXT, bg: tuple | None = (30, 38, 58, 255),
         outline: tuple | None = None, role: str = "bold", pad_x: int = 18, pad_y: int = 9,
         dot: tuple | None = None, radius: int | None = None) -> Image.Image:
    tl = text_layer(text, role, size, fg)
    f = T.font(role, size)
    asc, desc = f.getmetrics()
    th = asc + desc
    dot_w = int(size * 0.5) + 12 if dot else 0
    w, h = tl.width + 2 * pad_x + dot_w, th + 2 * pad_y
    img = rounded(w, h, radius if radius is not None else h // 2, bg, outline, 2 if outline else 0)
    if dot:
        d = int(size * 0.42)
        dot_img = rounded(d, d, d // 2, rgba(dot))
        glow = Image.new("RGBA", (d * 3, d * 3), (0, 0, 0, 0))
        glow.alpha_composite(rounded(d, d, d // 2, rgba(dot, 160)), (d, d))
        glow = glow.filter(ImageFilter.GaussianBlur(d // 2 + 1))
        cx, cy = pad_x + d // 2, h // 2
        img.alpha_composite(glow, (cx - d * 3 // 2, cy - d * 3 // 2))
        img.alpha_composite(dot_img, (cx - d // 2, cy - d // 2))
    img.alpha_composite(tl, (pad_x + dot_w - 2, (h - tl.height) // 2))
    return img


def radial_glow(size: int, color: tuple, strength: float = 0.35) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    a = np.clip(1 - d, 0, 1) ** 2.2 * 255 * strength
    arr = np.zeros((size, size, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    arr[..., 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def fade(layer: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.999:
        return layer
    out = layer.copy()
    a = int(clamp(alpha) * 256)
    out.putalpha(out.getchannel("A").point(lambda v: (v * a) >> 8))
    return out


def paste(base: Image.Image, layer: Image.Image, x: float, y: float, alpha: float = 1.0) -> None:
    """Alpha-composite ``layer`` onto ``base`` at (x, y) with opacity, clipping to the frame."""
    if alpha <= 0.003:
        return
    x, y = int(round(x)), int(round(y))
    l, t = max(0, x), max(0, y)
    r, b = min(base.width, x + layer.width), min(base.height, y + layer.height)
    if r <= l or b <= t:
        return
    src = layer if (l, t, r, b) == (x, y, x + layer.width, y + layer.height) else \
        layer.crop((l - x, t - y, r - x, b - y))
    base.alpha_composite(fade(src, alpha), (l, t))


def check_icon(d: int, color: tuple = T.GREEN) -> Image.Image:
    img = Image.new("RGBA", (d * SS, d * SS), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.ellipse((0, 0, d * SS - 1, d * SS - 1), fill=rgba(color, 40), outline=rgba(color), width=2 * SS)
    s = d * SS
    dr.line([(s * 0.28, s * 0.52), (s * 0.44, s * 0.68), (s * 0.73, s * 0.36)], fill=rgba(color),
            width=int(3 * SS), joint="curve")
    return img.resize((d, d), Image.LANCZOS)


# ================================================================== composer
@dataclass
class Mapping:
    """Screen transform for a screenshot shown below the chrome bar: screen = (src - origin) * scale + offset."""
    x0: float
    y0: float
    scale: float
    oy: float = CHROME_H

    def box(self, b) -> tuple[float, float, float, float]:
        x, y, w, h = b
        return ((x - self.x0) * self.scale, (y - self.y0) * self.scale + self.oy, w * self.scale, h * self.scale)


class Composer:
    def __init__(self, sb: Storyboard, summary: DiffSummary, spec: DemoSpec | None = None,
                 shots: dict[str, str | Path] | None = None, fps: int = FPS):
        self.sb, self.summary, self.spec, self.fps = sb, summary, spec or DemoSpec(), fps
        self.shot_paths = {k: Path(v) for k, v in (shots or {}).items()}
        self.prepared = False
        self._end_cache: dict[int, Image.Image] = {}

    # ------------------------------------------------------------ preparation
    def prepare(self) -> "Composer":
        if self.prepared:
            return self
        self.bg = self._background()
        self.glow_a = radial_glow(1100, T.ACCENT, 0.30)
        self.glow_b = radial_glow(900, T.ACCENT_2, 0.20)
        self.glow_g = radial_glow(900, T.GREEN, 0.16)
        self.shots: dict[str, Image.Image] = {}
        for name, p in self.shot_paths.items():
            if not p.exists():
                raise StudioError(f"Screenshot missing: {p}")
            im = Image.open(p).convert("RGBA")
            if im.size != (W, H):
                im = im.resize((W, int(im.height * W / im.width)), Image.LANCZOS)
                canvas = Image.new("RGBA", (W, H), rgba(T.BG))
                canvas.alpha_composite(im.crop((0, 0, W, min(H, im.height))), (0, 0))
                im = canvas
            self.shots[name] = im
        self.callouts = {"before": [c for c in self.spec.callouts if c.state == "before" and c.box],
                         "after": [c for c in self.spec.callouts if c.state != "before" and c.box]}
        self.hl_layers = {k: [self._highlight_layer(c, k) for c in v] for k, v in self.callouts.items()}
        self.annotated = {k: self._annotated(k) for k in self.shots}
        self.chrome = {k: self._chrome(k) for k in ("before", "after", "wipe")}
        self.banners = {}
        for ch in self.sb.chapters:
            if ch.kind in ("before", "after", "wipe") and (ch.banner or ch.detail):
                tone = {"before": T.AMBER, "after": T.GREEN, "wipe": T.ACCENT_2}[ch.kind]
                kicker = {"before": "CURRENT BEHAVIOUR", "after": "ENGINEERING IMPACT", "wipe": "WHAT CHANGED"}[ch.kind]
                self.banners[ch.id] = self._banner(kicker, ch.banner, ch.detail, tone)
        self.progress_grad = self._progress_gradient()
        self.indicators = [self._indicator(i, ch) for i, ch in enumerate(self.sb.chapters)]
        self.divider = self._divider()
        self.knob = self._knob()
        self.labels = {"before": pill("BEFORE", size=22, fg=(255, 236, 236), bg=(127, 29, 29, 235), dot=T.RED),
                       "after": pill("AFTER", size=22, fg=(220, 255, 240), bg=(6, 95, 70, 235), dot=T.GREEN)}
        self.full: dict[str, Image.Image] = {}
        self.full_annot: dict[str, Image.Image] = {}
        if "before" in self.shots or "after" in self.shots:
            self.full = {k: self._full_state(k, annotated=False) for k in self.shots}
            self.full_annot = {k: self._full_state(k, annotated=True) for k in self.shots}
        self._title_art = self._title_elements()
        self._outro_art = self._outro_elements()
        self._split_art = self._split_elements() if self.shots else None
        self._diff_art = self._diff_elements() if self.sb.mode == "diff" else None
        self.prepared = True
        return self

    def _background(self) -> Image.Image:
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, W, dtype=np.float32)[None, :]
        base = np.array(T.BG, np.float32)
        top = np.array(T.BG_2, np.float32)
        img = base + (top - base) * (1 - y)[..., None] * 0.9
        vign = 1 - 0.35 * ((x - 0.5) ** 2 * 1.6 + (y - 0.5) ** 2 * 2.2)
        img = img * vign[..., None]
        arr = np.clip(img, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(np.broadcast_to(arr, (H, W, 3)))
        out = Image.fromarray(arr, "RGB").convert("RGBA")
        grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        g = ImageDraw.Draw(grid)
        for gx in range(0, W, 64):
            g.line([(gx, 0), (gx, H)], fill=(255, 255, 255, 9))
        for gy in range(0, H, 64):
            g.line([(0, gy), (W, gy)], fill=(255, 255, 255, 9))
        for gx in range(0, W, 256):
            for gy in range(0, H, 256):
                g.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=(255, 255, 255, 28))
        out.alpha_composite(grid)
        return out

    def _progress_gradient(self) -> Image.Image:
        x = np.linspace(0, 1, W, dtype=np.float32)[:, None]
        c = np.array(T.ACCENT, np.float32) * (1 - x) + np.array(T.ACCENT_2, np.float32) * x
        arr = np.zeros((PROGRESS_H, W, 4), np.uint8)
        arr[..., :3] = c[None, :, :].astype(np.uint8)
        arr[..., 3] = 255
        return Image.fromarray(arr, "RGBA")

    def _indicator(self, i: int, ch: Chapter) -> Image.Image:
        n = len(self.sb.chapters)
        num = text_layer(f"{i + 1:02d}/{n:02d}", "mono_bold", 18, T.ACCENT_2)
        lab = text_layer(ch.title.upper(), "semibold", 18, T.TEXT)
        w, h = num.width + lab.width + 44, 38
        img = rounded(w, h, 12, (12, 16, 27, 215), (255, 255, 255, 30), 1)
        img.alpha_composite(num, (14, (h - num.height) // 2))
        img.alpha_composite(lab, (14 + num.width + 12, (h - lab.height) // 2))
        return img

    def _chrome(self, kind: str) -> Image.Image:
        img = Image.new("RGBA", (W, CHROME_H), (11, 14, 23, 255))
        d = ImageDraw.Draw(img)
        d.line([(0, CHROME_H - 1), (W, CHROME_H - 1)], fill=(255, 255, 255, 22))
        for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            img.alpha_composite(rounded(14, 14, 7, rgba(c)), (28 + i * 24, CHROME_H // 2 - 7))
        state = self.spec.after if kind == "after" else self.spec.before
        url = state.display_url or state.url or (f"localhost · {Path(state.html).name}" if state.html else "localhost")
        url = url.replace("https://", "").replace("http://", "")
        bar = rounded(720, 38, 10, (24, 30, 46, 255), (255, 255, 255, 18), 1)
        lock = rounded(10, 10, 5, rgba(T.GREEN))
        ut = text_layer(url, "mono", 18, T.TEXT_DIM)
        bar.alpha_composite(lock, (18, 14))
        bar.alpha_composite(ut, (38, (38 - ut.height) // 2))
        img.alpha_composite(bar, (140, (CHROME_H - 38) // 2))
        repo = self.sb.meta.repo
        ref = f"{repo}  #{self.sb.meta.number}" if self.sb.meta.number else repo
        if ref:
            rt = text_layer(ref, "mono", 18, T.TEXT_FAINT)
            img.alpha_composite(rt, (140 + 720 + 24, (CHROME_H - rt.height) // 2))
        if kind == "before":
            p = pill("BEFORE", size=20, fg=(255, 226, 226), bg=(127, 29, 29, 255), outline=(248, 113, 113, 120), dot=T.AMBER)
        elif kind == "after":
            p = pill("AFTER", size=20, fg=(216, 255, 236), bg=(6, 95, 70, 255), outline=(52, 211, 153, 130), dot=T.GREEN)
        else:
            p = pill("BEFORE  →  AFTER", size=20, fg=T.TEXT, bg=(40, 36, 92, 255), outline=(124, 108, 255, 150), dot=T.ACCENT_2)
        img.alpha_composite(p, (W - p.width - 28, (CHROME_H - p.height) // 2))
        return img

    def _banner(self, kicker: str, title: str, detail: str, tone: tuple) -> Image.Image:
        max_w = 1040
        title_lines = wrap(title, "bold", 38, max_w - 80)[:2]
        det_lines = wrap(detail, "regular", 24, max_w - 80)[:2] if detail else []
        kt = text_layer(kicker, "mono_bold", 17, tone)
        tls = [text_layer(s, "bold", 38, T.TEXT) for s in title_lines]
        dls = [text_layer(s, "regular", 24, T.TEXT_DIM) for s in det_lines]
        content_w = max([kt.width] + [x.width for x in tls + dls])
        w = min(max_w, content_w + 80)
        h = 30 + kt.height + 8 + sum(x.height + 2 for x in tls) + (10 + sum(x.height + 2 for x in dls) if dls else 0) + 26
        panel = rounded(w, h, 20, (10, 14, 24, 232), (255, 255, 255, 34), 1)
        panel.alpha_composite(rounded(6, h - 36, 3, rgba(tone)), (22, 18))
        y = 28
        panel.alpha_composite(kt, (46, y))
        y += kt.height + 8
        for x in tls:
            panel.alpha_composite(x, (44, y))
            y += x.height + 2
        if dls:
            y += 10
            for x in dls:
                panel.alpha_composite(x, (46, y))
                y += x.height + 2
        out, pad = shadowed(panel, 26, (0, 14), 170)
        out.info["pad"] = pad
        return out

    def _highlight_layer(self, c: Callout, state: str) -> tuple[Image.Image, int, int]:
        tone = T.GREEN if state == "after" else T.AMBER
        x, y, w, h = c.box
        pad = 26
        bw, bh = int(w + 16), int(h + 16)
        tag = pill(c.label, size=22, fg=(8, 12, 20), bg=rgba(tone), role="bold", pad_x=14, pad_y=7, radius=10)
        tag_h = tag.height + 10
        above = y - tag_h - 12 > CHROME_H
        lw, lh = max(bw, tag.width) + 2 * pad, bh + 2 * pad + tag_h
        layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        by = pad + (tag_h if above else 0)
        ring = rounded(bw, bh, 14, None, rgba(tone, 255), 4)
        glow = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        glow.alpha_composite(rounded(bw, bh, 14, None, rgba(tone, 200), 10), (pad, by))
        glow = glow.filter(ImageFilter.GaussianBlur(12))
        layer.alpha_composite(glow)
        layer.alpha_composite(rounded(bw, bh, 14, rgba(tone, 22)), (pad, by))
        layer.alpha_composite(ring, (pad, by))
        ty = by - tag_h + 2 if above else by + bh + 8
        tx = pad if above else max(pad, pad + bw - tag.width)  # below: right-align into free space
        layer.alpha_composite(tag, (tx, ty))
        return layer, int(x - 8 - pad), int(y - 8 - by)

    def _annotated(self, state: str) -> Image.Image:
        img = self.shots[state].copy()
        for layer, lx, ly in self.hl_layers.get(state, []):
            paste(img, layer, lx, ly)
        return img

    def _full_state(self, state: str, annotated: bool) -> Image.Image:
        frame = Image.new("RGBA", (W, H), rgba(T.BG))
        src = self.annotated[state] if annotated else self.shots[state]
        frame.alpha_composite(src.crop((0, 0, W, H - CHROME_H)), (0, CHROME_H))
        return frame

    def _divider(self) -> Image.Image:
        gw = 90
        img = Image.new("RGBA", (gw, H - CHROME_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle((gw // 2 - 7, 0, gw // 2 + 7, H), fill=rgba(T.ACCENT_2, 150))
        img = img.filter(ImageFilter.GaussianBlur(14))
        ImageDraw.Draw(img).rectangle((gw // 2 - 2, 0, gw // 2 + 1, H), fill=(235, 252, 255, 255))
        return img

    def _knob(self) -> Image.Image:
        d = 76
        img = Image.new("RGBA", (d * SS, d * SS), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        dr.ellipse((0, 0, d * SS - 1, d * SS - 1), fill=(240, 252, 255, 255), outline=rgba(T.ACCENT_2), width=3 * SS)
        s = d * SS
        for sgn in (-1, 1):
            cx = s / 2 + sgn * s * 0.17
            dr.polygon([(cx + sgn * s * 0.09, s / 2), (cx - sgn * s * 0.03, s / 2 - s * 0.12),
                        (cx - sgn * s * 0.03, s / 2 + s * 0.12)], fill=(15, 23, 42, 255))
        knob = img.resize((d, d), Image.LANCZOS)
        out, pad = shadowed(knob, 14, (0, 6), 160)
        out.info["pad"] = pad
        return out

    # ------------------------------------------------------------ shared overlays
    def _overlay(self, frame: Image.Image, t: float, idx: int) -> None:
        total = self.sb.total
        frac = clamp(t / total) if total else 0
        track = Image.new("RGBA", (W, PROGRESS_H), (255, 255, 255, 26))
        frame.alpha_composite(track, (0, H - PROGRESS_H))
        fw = int(W * frac)
        if fw > 0:
            frame.alpha_composite(self.progress_grad.crop((0, 0, fw, PROGRESS_H)), (0, H - PROGRESS_H))
            head = rounded(14, 14, 7, (235, 252, 255, 255))
            paste(frame, head, fw - 7, H - PROGRESS_H - 4)
        for ch in self.sb.chapters[1:]:
            x = int(W * ch.start / total)
            frame.paste((5, 7, 12, 255), (x - 1, H - PROGRESS_H, x + 2, H))
        ind = self.indicators[idx]
        ch = self.sb.chapters[idx]
        lt = t - ch.start
        a = anim(lt, 0.1, 0.45)
        paste(frame, ind, W - ind.width - 32, H - PROGRESS_H - ind.height - 22 + (1 - a) * 10, a)

    # ------------------------------------------------------------ timeline
    def chapter_at(self, t: float) -> int:
        for i, ch in enumerate(self.sb.chapters):
            if t < ch.end - 1e-9:
                return i
        return len(self.sb.chapters) - 1

    def _render_chapter(self, idx: int, lt: float) -> Image.Image:
        ch = self.sb.chapters[idx]
        fn = getattr(self, f"_render_{ch.kind}", None)
        if fn is None:
            raise StudioError(f"No renderer for chapter kind {ch.kind!r}")
        return fn(ch, lt)

    def frame(self, t: float) -> Image.Image:
        self.prepare()
        idx = self.chapter_at(t)
        ch = self.sb.chapters[idx]
        lt = t - ch.start
        img = self._render_chapter(idx, lt)
        if idx > 0 and lt < XFADE:
            if idx - 1 not in self._end_cache:
                prev = self.sb.chapters[idx - 1]
                self._end_cache[idx - 1] = self._render_chapter(idx - 1, prev.duration - 1.0 / self.fps)
            k = ease_in_out_cubic(lt / XFADE)
            img = Image.blend(self._end_cache[idx - 1], img, k)
        self._overlay(img, t, idx)
        return img.convert("RGB")

    # ------------------------------------------------------------ backgrounds with drifting glow
    def _stage(self, t: float, palette: str = "accent") -> Image.Image:
        img = self.bg.copy()
        ax = 1240 + 120 * math.sin(t * 0.45)
        ay = -260 + 60 * math.cos(t * 0.38)
        paste(img, self.glow_a, ax, ay)
        g2 = self.glow_g if palette == "green" else self.glow_b
        paste(img, g2, -300 + 80 * math.cos(t * 0.33), 560 + 50 * math.sin(t * 0.41))
        return img

    # ------------------------------------------------------------ title card
    def _title_elements(self) -> dict:
        meta, s = self.sb.meta, self.summary
        els: dict[str, object] = {}
        els["brand"] = pill("PR DEMO STUDIO", size=18, fg=T.TEXT_DIM, bg=(255, 255, 255, 14),
                            outline=(255, 255, 255, 30), role="mono_bold", dot=T.ACCENT_2)
        badge_items = []
        if meta.number:
            badge_items.append(pill(f"#{meta.number}", size=34, fg=(255, 255, 255), bg=rgba(T.ACCENT), role="black",
                                    pad_x=22, pad_y=10, radius=16))
        badge_items.append(pill("READY FOR REVIEW", size=20, fg=T.GREEN, bg=(52, 211, 153, 26),
                                outline=(52, 211, 153, 120), role="bold", dot=T.GREEN))
        els["badges"] = badge_items
        repo_line = meta.repo or ""
        if meta.head and meta.base:
            repo_line += f"   {meta.head} → {meta.base}"
        els["repo"] = text_layer(repo_line, "mono", 28, T.TEXT_DIM) if repo_line else None
        lines = wrap(meta.title, "black", 92, 1540)[:2]
        els["title"] = [text_layer(ln, "black", 92, T.TEXT) for ln in lines]
        # diff pill
        add_t = text_layer(f"+{s.additions}", "mono_bold", 34, T.GREEN)
        del_t = text_layer(f"−{s.deletions}", "mono_bold", 34, T.RED)
        files_t = text_layer(f"{s.file_count} files", "medium", 28, T.TEXT_DIM)
        bar_w = 180
        pw = add_t.width + del_t.width + files_t.width + bar_w + 120
        ph = 70
        dp = rounded(pw, ph, 20, (17, 23, 37, 245), (255, 255, 255, 30), 1)
        x = 26
        dp.alpha_composite(add_t, (x, (ph - add_t.height) // 2))
        x += add_t.width + 18
        dp.alpha_composite(del_t, (x, (ph - del_t.height) // 2))
        x += del_t.width + 24
        tot = max(1, s.additions + s.deletions)
        gw = int(bar_w * s.additions / tot)
        blocks = 10
        for i in range(blocks):
            col = T.GREEN if i < round(blocks * s.additions / tot) else T.RED
            dp.alpha_composite(rounded(bar_w // blocks - 4, 18, 4, rgba(col, 230)), (x + i * (bar_w // blocks), (ph - 18) // 2))
        _ = gw
        x += bar_w + 24
        dp.alpha_composite(files_t, (x, (ph - files_t.height) // 2))
        els["diff"] = shadowed(dp, 18, (0, 8), 140)
        chips = []
        for cat, v in list(s.by_category().items())[:5]:
            col = T.CATEGORY_COLORS.get(cat, T.TEXT_DIM)
            chips.append(pill(f"{v['label']}  {v['files']}", size=21, fg=T.TEXT, bg=(255, 255, 255, 12),
                              outline=(*col, 110), role="medium", dot=col))
        els["chips"] = chips
        return els

    def _render_title(self, ch: Chapter, lt: float) -> Image.Image:
        img = self._stage(lt)
        e = self._title_art
        x0 = 150
        a = anim(lt, 0.0, 0.5)
        paste(img, e["brand"], x0, 96 - (1 - a) * 12, a)
        y = 300 if len(e["title"]) > 1 else 350
        bx = x0
        for i, b in enumerate(e["badges"]):
            a = anim(lt, 0.12 + i * 0.08, 0.55, ease_out_back)
            paste(img, b, bx, y + (1 - a) * 26, clamp(a))
            bx += b.width + 16
        y += max(b.height for b in e["badges"]) + 26
        if e["repo"] is not None:
            a = anim(lt, 0.25, 0.55)
            paste(img, e["repo"], x0 + 2, y + (1 - a) * 20, a)
            y += e["repo"].height + 22
        for i, tl in enumerate(e["title"]):
            a = anim(lt, 0.32 + i * 0.1, 0.7)
            paste(img, tl, x0 - 4 + (1 - a) * 0, y + (1 - a) * 40, a)
            y += tl.height - 8
        # accent underline grows
        k = anim(lt, 0.7, 0.8, ease_in_out_cubic)
        if k > 0:
            ul = rounded(max(2, int(260 * k)), 6, 3, rgba(T.ACCENT_2))
            paste(img, ul, x0, y + 22)
        y += 64
        dp, pad = e["diff"]
        a = anim(lt, 0.75, 0.6)
        paste(img, dp, x0 - pad, y - pad + (1 - a) * 24, a)
        cx = x0 + dp.width - 2 * pad + 28
        for i, c in enumerate(e["chips"]):
            a = anim(lt, 0.95 + i * 0.07, 0.5)
            if cx + c.width > W - 120:
                break
            paste(img, c, cx, y + (70 - c.height) // 2 + (1 - a) * 18, a)
            cx += c.width + 12
        return img

    # ------------------------------------------------------------ full-frame states
    def _focus(self, state: str) -> tuple[float, float]:
        boxes = [c.box for c in self.callouts.get(state, [])]
        if not boxes:
            return W / 2, (H - CHROME_H) / 2
        cx = sum(b[0] + b[2] / 2 for b in boxes) / len(boxes)
        cy = sum(b[1] + b[3] / 2 for b in boxes) / len(boxes)
        return cx, cy

    def _camera(self, src: Image.Image, zoom: float, focus: tuple[float, float]) -> tuple[Image.Image, Mapping]:
        vh = H - CHROME_H
        if zoom <= 1.0005:
            return src.crop((0, 0, W, vh)), Mapping(0, 0, 1.0)
        cw, chh = W / zoom, vh / zoom
        # drift from the top-left-anchored crop toward the focus point as zoom increases
        k = clamp((zoom - 1) / 0.06)
        fx = lerp(cw / 2, focus[0], k)
        fy = lerp(chh / 2, focus[1], k)
        x0 = clamp(fx - cw / 2, 0, W - cw)
        y0 = clamp(fy - chh / 2, 0, src.height - chh)
        crop = src.resize((W, vh), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + chh))
        return crop, Mapping(x0, y0, zoom)

    def _render_state(self, ch: Chapter, lt: float, state: str) -> Image.Image:
        if state not in self.shots:
            return self._render_missing(ch, lt, state)
        frame = Image.new("RGBA", (W, H), rgba(T.BG))
        zoom = 1.0 + 0.022 * ease_in_out_cubic(lt / max(ch.duration, 0.1))
        canvas = self.shots[state].copy()
        for i, (layer, lx, ly) in enumerate(self.hl_layers.get(state, [])):
            a = anim(lt, 0.55 + i * 0.28, 0.5)
            paste(canvas, layer, lx, ly + (1 - a) * 10, a)
        view, _ = self._camera(canvas, zoom, self._focus(state))
        frame.paste(view, (0, CHROME_H))
        frame.alpha_composite(self.chrome[state], (0, 0))
        self._draw_banner(frame, ch, lt)
        return frame

    def _draw_banner(self, frame: Image.Image, ch: Chapter, lt: float, center: bool = False, delay: float = 0.4) -> None:
        bn = self.banners.get(ch.id)
        if bn is None:
            return
        pad = bn.info.get("pad", 0)
        a = anim(lt, delay, 0.6)
        y = H - PROGRESS_H - 40 - (bn.height - 2 * pad) - pad
        if center:
            paste(frame, bn, (W - bn.width) / 2, y + (1 - a) * 30, a)
        else:
            paste(frame, bn, 48 - pad - (1 - a) * 60, y, a)

    def _render_before(self, ch: Chapter, lt: float) -> Image.Image:
        return self._render_state(ch, lt, "before")

    def _render_after(self, ch: Chapter, lt: float) -> Image.Image:
        return self._render_state(ch, lt, "after")

    def _render_missing(self, ch: Chapter, lt: float, state: str) -> Image.Image:
        img = self._stage(lt)
        tl = text_layer(f"{state.upper()} state not captured", "bold", 48, T.TEXT_DIM)
        paste(img, tl, (W - tl.width) / 2, H / 2 - 40)
        return img

    # ------------------------------------------------------------ wipe
    def wipe_progress(self, lt: float, dur: float) -> float:
        a1, b1, a2, b2 = 0.10 * dur, 0.44 * dur, 0.58 * dur, 0.90 * dur
        if lt < a1:
            return 0.0
        if lt < b1:
            return 0.5 * ease_in_out_cubic((lt - a1) / (b1 - a1))
        if lt < a2:
            return 0.5
        return 0.5 + 0.5 * ease_in_out_cubic((lt - a2) / (b2 - a2))

    def _render_wipe(self, ch: Chapter, lt: float) -> Image.Image:
        if not ("before" in self.full and "after" in self.full):
            return self._render_state(ch, lt, "after" if "after" in self.shots else "before")
        p = self.wipe_progress(lt, ch.duration)
        x = int(round(p * W))
        frame = self.full["before"].copy()
        if x > 0:
            frame.paste(self.full_annot["after"].crop((0, CHROME_H, x, H)), (0, CHROME_H))
        frame.alpha_composite(self.chrome["wipe"], (0, 0))
        if 0 < x < W:
            paste(frame, self.divider, x - self.divider.width // 2, CHROME_H)
            kn = self.knob
            kp = kn.info.get("pad", 0)
            paste(frame, kn, x - kn.width // 2, CHROME_H + (H - CHROME_H) * 0.5 - kn.height // 2)
            _ = kp
        la, lb = self.labels["after"], self.labels["before"]
        ly = CHROME_H + 28
        if x > la.width + 40:
            paste(frame, la, x - la.width - 28, ly, clamp((x - la.width - 40) / 140))
        if x < W - lb.width - 40:
            paste(frame, lb, x + 28, ly, clamp((W - lb.width - 40 - x) / 140))
        self._draw_banner(frame, ch, lt, center=False, delay=0.25 * ch.duration)
        return frame

    # ------------------------------------------------------------ split
    def _split_elements(self) -> dict:
        pw = (W - 3 * 64) // 2
        ph = int(pw * 9 / 16)
        panels = {}
        for k in ("before", "after"):
            if k not in self.shots:
                continue
            im = self.annotated[k].resize((pw, ph), Image.LANCZOS)
            mask = rounded(pw, ph, 16, (255, 255, 255, 255)).getchannel("A")
            im.putalpha(mask)
            edge = rounded(pw, ph, 16, None, (255, 255, 255, 46), 2)
            im.alpha_composite(edge)
            panels[k] = shadowed(im, 26, (0, 16), 190)
        heads = {
            "before": pill("BEFORE", size=22, fg=(255, 226, 226), bg=(127, 29, 29, 255), dot=T.AMBER),
            "after": pill("AFTER", size=22, fg=(216, 255, 236), bg=(6, 95, 70, 255), dot=T.GREEN),
        }
        caps = {"before": text_layer(self.spec.before.label or "Current", "medium", 26, T.TEXT_DIM),
                "after": text_layer(self.spec.after.label or "Proposed", "medium", 26, T.TEXT_DIM)}
        kicker = text_layer("SIDE BY SIDE", "mono_bold", 20, T.ACCENT_2)
        title = text_layer("What changed", "black", 56, T.TEXT)
        cards = []
        metrics = self.sb.metrics[:3]
        if metrics:
            for m in metrics:
                cards.append(self._metric_card(m, 560))
        else:
            for c in [c for c in self.spec.callouts if c.state != "before"][:3]:
                cards.append(self._callout_card(c.label, c.detail, 560))
        return {"pw": pw, "ph": ph, "panels": panels, "heads": heads, "caps": caps, "kicker": kicker,
                "title": title, "cards": cards}

    def _metric_card(self, m: dict, w: int) -> Image.Image:
        h = 132
        card = rounded(w, h, 18, (16, 22, 36, 240), (255, 255, 255, 30), 1)
        lab = text_layer(str(m.get("label", "")).upper(), "mono_bold", 17, T.TEXT_DIM)
        card.alpha_composite(lab, (26, 20))
        before = text_layer(str(m.get("before", "")), "semibold", 32, T.TEXT_FAINT)
        arrow = text_layer("→", "bold", 32, T.TEXT_DIM)
        after = text_layer(str(m.get("after", "")), "black", 44, T.TEXT)
        y = 58
        x = 26
        card.alpha_composite(before, (x, y + 10))
        ImageDraw.Draw(card).line([(x, y + 10 + before.height // 2 + 2), (x + before.width - 4, y + 10 + before.height // 2 + 2)],
                                  fill=rgba(T.TEXT_FAINT, 200), width=2)
        x += before.width + 10
        card.alpha_composite(arrow, (x, y + 10))
        x += arrow.width + 12
        card.alpha_composite(after, (x, y))
        delta = str(m.get("delta", ""))
        if delta:
            good = m.get("good", True)
            col = T.GREEN if good else T.RED
            dp = pill(delta, size=24, fg=col, bg=(*col, 30), outline=(*col, 120), role="bold", pad_x=14, pad_y=6)
            card.alpha_composite(dp, (w - dp.width - 22, 18))
        return card

    def _callout_card(self, label: str, detail: str, w: int) -> Image.Image:
        h = 132
        card = rounded(w, h, 18, (16, 22, 36, 240), (255, 255, 255, 30), 1)
        ic = check_icon(40)
        card.alpha_composite(ic, (24, 24))
        lines = wrap(label, "bold", 30, w - 110)[:1]
        card.alpha_composite(text_layer(lines[0] if lines else label, "bold", 30, T.TEXT), (82, 24))
        if detail:
            d = wrap(detail, "regular", 22, w - 110)[:2]
            for i, s in enumerate(d):
                card.alpha_composite(text_layer(s, "regular", 22, T.TEXT_DIM), (84, 66 + i * 28))
        return card

    def _render_split(self, ch: Chapter, lt: float) -> Image.Image:
        img = self._stage(lt)
        e = self._split_art
        a = anim(lt, 0.0, 0.5)
        paste(img, e["kicker"], 64, 60 + (1 - a) * 10, a)
        paste(img, e["title"], 60, 92 + (1 - a) * 16, a)
        py = 236
        for i, k in enumerate(("before", "after")):
            if k not in e["panels"]:
                continue
            panel, pad = e["panels"][k]
            x = 64 + i * (e["pw"] + 64)
            a = anim(lt, 0.12 + i * 0.16, 0.75)
            dx = (1 - a) * (-70 if i == 0 else 70)
            head = e["heads"][k]
            paste(img, head, x + dx, py - head.height - 18, a)
            paste(img, e["caps"][k], x + head.width + 16 + dx, py - head.height - 18 + (head.height - e["caps"][k].height) // 2, a)
            paste(img, panel, x - pad + dx, py - pad, a)
        cards = e["cards"]
        if cards:
            cw = cards[0].width
            gap = (W - 128 - cw * len(cards)) // max(1, len(cards) - 1) if len(cards) > 1 else 0
            cy = py + e["ph"] + 52
            for i, c in enumerate(cards):
                a = anim(lt, 0.7 + i * 0.22, 0.55)
                x = 64 + i * (cw + gap) if len(cards) > 1 else (W - cw) / 2
                paste(img, c, x, cy + (1 - a) * 24, a)
        return img

    # ------------------------------------------------------------ diff-only chapters
    def _diff_elements(self) -> dict:
        s = self.summary
        cats = list(s.by_category().items())
        maxv = max([v["additions"] + v["deletions"] for _, v in cats] + [1])
        rows = []
        for cat, v in cats[:6]:
            col = T.CATEGORY_COLORS.get(cat, T.TEXT_DIM)
            rows.append((text_layer(v["label"], "semibold", 30, T.TEXT),
                         text_layer(f"+{v['additions']}  −{v['deletions']}  ·  {v['files']} files", "mono", 22, T.TEXT_DIM),
                         (v["additions"] + v["deletions"]) / maxv, col))
        files = []
        for f in s.top_files(7):
            name = f.path if len(f.path) <= 46 else "…" + f.path[-45:]
            files.append((text_layer(name, "mono", 22, T.TEXT), text_layer(f"+{f.additions}", "mono_bold", 22, T.GREEN),
                          text_layer(f"−{f.deletions}", "mono_bold", 22, T.RED)))
        hls = [self._callout_card(h.text, h.path, 860) for h in s.highlights[:6]]
        risks = [pill(r.text, size=20, fg={"high": T.RED, "medium": T.AMBER, "low": T.GREEN}[r.level],
                      bg=(255, 255, 255, 10), outline=(255, 255, 255, 40), role="medium",
                      dot={"high": T.RED, "medium": T.AMBER, "low": T.GREEN}[r.level]) for r in s.risks[:4]]
        return {"rows": rows, "files": files, "hls": hls, "risks": risks,
                "k1": text_layer("CHANGE MAP", "mono_bold", 20, T.ACCENT_2),
                "t1": text_layer("Where the change lands", "black", 56, T.TEXT),
                "k2": text_layer("KEY CHANGES", "mono_bold", 20, T.ACCENT_2),
                "t2": text_layer("What reviewers should know", "black", 56, T.TEXT)}

    def _render_overview(self, ch: Chapter, lt: float) -> Image.Image:
        img = self._stage(lt)
        e = self._diff_art
        a = anim(lt, 0, 0.5)
        paste(img, e["k1"], 120, 110, a)
        paste(img, e["t1"], 116, 142 + (1 - a) * 14, a)
        y = 300
        for i, (lab, stat, frac, col) in enumerate(e["rows"]):
            k = anim(lt, 0.2 + i * 0.12, 0.8, ease_in_out_cubic)
            paste(img, lab, 120, y, clamp(k * 2))
            paste(img, stat, 120, y + 44, clamp(k * 2))
            track = rounded(640, 16, 8, (255, 255, 255, 18))
            paste(img, track, 420, y + 18)
            bw = max(8, int(640 * frac * k))
            paste(img, rounded(bw, 16, 8, rgba(col)), 420, y + 18)
            y += 104
        panel = rounded(700, 640, 22, (14, 19, 31, 235), (255, 255, 255, 28), 1)
        pa = anim(lt, 0.3, 0.6)
        paste(img, panel, 1120, 300 + (1 - pa) * 20, pa)
        paste(img, text_layer("TOP FILES", "mono_bold", 18, T.TEXT_DIM), 1150, 326, pa)
        fy = 380
        for i, (name, ad, de) in enumerate(e["files"]):
            a = anim(lt, 0.45 + i * 0.08, 0.5)
            paste(img, name, 1150, fy, a)
            paste(img, ad, 1150, fy + 32, a)
            paste(img, de, 1150 + ad.width + 16, fy + 32, a)
            fy += 76
        return img

    def _render_highlights(self, ch: Chapter, lt: float) -> Image.Image:
        img = self._stage(lt)
        e = self._diff_art
        a = anim(lt, 0, 0.5)
        paste(img, e["k2"], 120, 110, a)
        paste(img, e["t2"], 116, 142 + (1 - a) * 14, a)
        for i, c in enumerate(e["hls"]):
            col, row = i % 2, i // 2
            a = anim(lt, 0.2 + i * 0.14, 0.55)
            paste(img, c, 120 + col * 900, 290 + row * 160 + (1 - a) * 20, a)
        rx = 120
        for i, r in enumerate(e["risks"]):
            a = anim(lt, 0.9 + i * 0.1, 0.5)
            paste(img, r, rx, 820, a)
            rx += r.width + 14
        return img

    # ------------------------------------------------------------ outro
    def _outro_elements(self) -> dict:
        s, sb = self.summary, self.sb
        els: dict[str, object] = {}
        els["kicker"] = text_layer("SUMMARY", "mono_bold", 20, T.ACCENT_2)
        els["title"] = text_layer("Ready for review", "black", 84, T.TEXT)
        sub = f"#{sb.meta.number} · {sb.meta.title}" if sb.meta.number else sb.meta.title
        sub_lines = wrap(sub, "medium", 30, 960)[:2]
        els["sub"] = [text_layer(x, "medium", 30, T.TEXT_DIM) for x in sub_lines]
        tiles = [("FILES", f"{s.file_count}", T.TEXT), ("ADDED", f"+{s.additions}", T.GREEN),
                 ("REMOVED", f"−{s.deletions}", T.RED)]
        for m in sb.metrics[:1]:
            tiles.append((str(m.get("label", "")).upper()[:18], str(m.get("delta", m.get("after", ""))), T.ACCENT_2))
        els["tiles"] = []
        for lab, val, col in tiles:
            tw = 228
            tile = rounded(tw, 150, 18, (16, 22, 36, 240), (255, 255, 255, 30), 1)
            tile.alpha_composite(text_layer(lab, "mono_bold", 16, T.TEXT_DIM), (22, 22))
            v = text_layer(val, "black", 56, col)
            tile.alpha_composite(v, (20, 56))
            els["tiles"].append(tile)
        panel_w = 680
        panel_h = 40 + 44 + 62 * len(sb.checks[:4]) + 26 + 44 + 48 * len(sb.chapters) + 30
        panel = rounded(panel_w, panel_h, 24, (13, 18, 30, 240), (255, 255, 255, 30), 1)
        els["panel"] = shadowed(panel, 28, (0, 16), 170)
        els["checks_head"] = text_layer("CHECKS", "mono_bold", 18, T.TEXT_DIM)
        els["checks"] = []
        for c in sb.checks[:4]:
            row = Image.new("RGBA", (panel_w - 64, 52), (0, 0, 0, 0))
            row.alpha_composite(check_icon(36), (0, 8))
            row.alpha_composite(text_layer(wrap(c, "semibold", 26, panel_w - 140)[0], "semibold", 26, T.TEXT), (52, 10))
            els["checks"].append(row)
        els["chapters_head"] = text_layer("CHAPTERS", "mono_bold", 18, T.TEXT_DIM)
        els["chapters"] = []
        for c in sb.chapters:
            row = Image.new("RGBA", (panel_w - 64, 40), (0, 0, 0, 0))
            row.alpha_composite(text_layer(c.timestamp, "mono_bold", 22, T.ACCENT_2), (0, 6))
            row.alpha_composite(text_layer(c.title, "medium", 24, T.TEXT), (84, 5))
            els["chapters"].append(row)
        return els

    def _render_outro(self, ch: Chapter, lt: float) -> Image.Image:
        img = self._stage(lt, "green")
        e = self._outro_art
        x0 = 140
        a = anim(lt, 0.0, 0.5)
        paste(img, e["kicker"], x0, 250 + (1 - a) * 10, a)
        a = anim(lt, 0.08, 0.6)
        paste(img, e["title"], x0 - 4, 284 + (1 - a) * 30, a)
        y = 284 + e["title"].height + 6
        for i, s in enumerate(e["sub"]):
            a = anim(lt, 0.2 + i * 0.06, 0.5)
            paste(img, s, x0, y + (1 - a) * 16, a)
            y += s.height + 4
        y += 50
        for i, tile in enumerate(e["tiles"]):
            a = anim(lt, 0.35 + i * 0.1, 0.55, ease_out_back)
            paste(img, tile, x0 + i * (tile.width + 20), y + (1 - clamp(a)) * 30, clamp(a))
        panel, pad = e["panel"]
        px, py = 1120, max(60, (H - (panel.height - 2 * pad)) // 2 - 10)
        a = anim(lt, 0.2, 0.7)
        paste(img, panel, px - pad + (1 - a) * 60, py - pad, a)
        cy = py + 40
        paste(img, e["checks_head"], px + 34, cy, a)
        cy += 44
        for i, row in enumerate(e["checks"]):
            k = anim(lt, 0.5 + i * 0.22, 0.45)
            paste(img, row, px + 32 + (1 - k) * 20, cy, k)
            cy += 62
        cy += 26
        paste(img, e["chapters_head"], px + 34, cy, a)
        cy += 44
        for i, row in enumerate(e["chapters"]):
            k = anim(lt, 0.7 + i * 0.08, 0.45)
            paste(img, row, px + 32, cy + (1 - k) * 10, k)
            cy += 48
        return img

    # ------------------------------------------------------------ keyframes
    def default_keyframes(self) -> list[float]:
        """Two representative timestamps: comparison in action, then the annotated after state."""
        sb = self.sb
        wipe, split, after, title = sb.chapter("wipe"), sb.chapter("split"), sb.chapter("after"), sb.chapter("title")
        first = (wipe.start + 0.52 * wipe.duration) if wipe else (split.start + 0.85 * split.duration if split
                                                                  else title.start + title.duration * 0.8)
        if after:
            second = after.start + 0.82 * after.duration
        elif split:
            second = split.start + 0.85 * split.duration
        else:
            hl = sb.chapter("highlights") or sb.chapters[-1]
            second = hl.start + 0.8 * hl.duration
        return [first, second]

    # ------------------------------------------------------------ rendering
    def render(self, out_mp4: str | Path, audio_wav: str | Path | None = None, *, workers: int | None = None,
               crf: int = 18, preset: str = "medium", keyframes: list[tuple[float, str | Path]] | None = None,
               log=None) -> Path:
        self.prepare()
        out = Path(out_mp4)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = int(round(self.sb.total * self.fps))
        cmd = [require_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(self.fps), "-i", "-"]
        if audio_wav:
            cmd += ["-i", str(audio_wav)]
        cmd += ["-map", "0:v:0"]
        if audio_wav:
            cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE), "-ac", "2"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-profile:v", "high", "-g", str(self.fps * 2), "-r", str(self.fps),
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-movflags", "+faststart", "-t", f"{n / self.fps:.3f}", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        workers = workers if workers is not None else max(1, min(8, (os.cpu_count() or 2)))
        try:
            if workers > 1 and n > 60 and "fork" in mp.get_all_start_methods():
                global _WORKER_COMPOSER
                _WORKER_COMPOSER = self
                ctx = mp.get_context("fork")
                with ctx.Pool(workers) as pool:
                    for i, buf in enumerate(pool.imap(_render_index, range(n), chunksize=6)):
                        proc.stdin.write(buf)
                        if log and i % (self.fps * 5) == 0:
                            log(f"  frame {i}/{n}")
                _WORKER_COMPOSER = None
            else:
                for i in range(n):
                    proc.stdin.write(self.frame(i / self.fps).tobytes())
                    if log and i % (self.fps * 5) == 0:
                        log(f"  frame {i}/{n}")
            proc.stdin.close()
        except BrokenPipeError:
            pass
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise StudioError(f"ffmpeg encode failed:\n{err[-2000:]}")
        for t, path in keyframes or []:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fi = min(n - 1, int(round(t * self.fps)))
            self.frame(fi / self.fps).save(p, optimize=True)
        return out


_WORKER_COMPOSER: Composer | None = None


def _render_index(i: int) -> bytes:
    comp = _WORKER_COMPOSER
    assert comp is not None
    return comp.frame(i / comp.fps).tobytes()


def category_label(cat: str) -> str:
    return CATEGORY_LABELS.get(cat, cat)
