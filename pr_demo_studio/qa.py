"""Delivery QA: ffprobe stream checks + FFmpeg loudnorm integrated-loudness measurement."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import FPS, HEIGHT, TARGET_LUFS, TRUE_PEAK, WIDTH
from .tts import measure_loudness
from .utils import StudioError, require_tool, run


@dataclass
class Check:
    name: str
    ok: bool
    actual: str
    expected: str


@dataclass
class QAReport:
    path: str
    checks: list[Check] = field(default_factory=list)
    probe: dict = field(default_factory=dict)
    loudness: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks)

    def summary(self) -> str:
        lines = [f"QA {'PASSED' if self.passed else 'FAILED'}: {self.path}"]
        for c in self.checks:
            lines.append(f"  [{'x' if c.ok else ' '}] {c.name:<18} {c.actual:<22} (expected {c.expected})")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"path": self.path, "passed": self.passed, "checks": [asdict(c) for c in self.checks],
                "loudness": self.loudness}


def probe(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise StudioError(f"No such file: {p}")
    proc = run([require_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_format",
                "-show_streams", str(p)])
    return json.loads(proc.stdout)


def _rate(s: str) -> float:
    num, _, den = s.partition("/")
    return float(num) / float(den or 1) if float(den or 1) else 0.0


def verify(path: str | Path, *, width: int = WIDTH, height: int = HEIGHT, fps: int = FPS,
           target_lufs: float = TARGET_LUFS, tolerance: float = 0.5, min_duration: float | None = None,
           max_duration: float | None = None, loudness: bool = True) -> QAReport:
    info = probe(path)
    rep = QAReport(str(path), probe=info)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    a = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration", 0.0))
    add = rep.checks.append
    if v:
        add(Check("video codec", v.get("codec_name") == "h264", str(v.get("codec_name")), "h264"))
        add(Check("resolution", (v.get("width"), v.get("height")) == (width, height),
                  f"{v.get('width')}x{v.get('height')}", f"{width}x{height}"))
        add(Check("pixel format", v.get("pix_fmt") == "yuv420p", str(v.get("pix_fmt")), "yuv420p"))
        r = _rate(v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1")
        add(Check("frame rate", abs(r - fps) < 0.01, f"{r:.3f}", str(fps)))
    else:
        add(Check("video stream", False, "missing", "h264"))
    if a:
        add(Check("audio codec", a.get("codec_name") == "aac", str(a.get("codec_name")), "aac"))
        add(Check("audio channels", int(a.get("channels", 0)) == 2, str(a.get("channels")), "2 (stereo)"))
        add(Check("sample rate", str(a.get("sample_rate")) == "48000", str(a.get("sample_rate")), "48000"))
    else:
        add(Check("audio stream", False, "missing", "aac stereo"))
    exp = f"{min_duration or 0:.0f}-{max_duration:.0f}s" if max_duration else ">0s"
    ok = dur > 0 and (min_duration is None or dur >= min_duration) and (max_duration is None or dur <= max_duration)
    add(Check("duration", ok, f"{dur:.2f}s", exp))
    if loudness and a:
        m = measure_loudness(path, target_lufs, TRUE_PEAK)
        rep.loudness = {k: float(m[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}
        i = rep.loudness["input_i"]
        add(Check("integrated LUFS", abs(i - target_lufs) <= tolerance, f"{i:.2f} LUFS",
                  f"{target_lufs:.1f} ±{tolerance}"))
        tp = rep.loudness["input_tp"]
        add(Check("true peak", tp <= TRUE_PEAK + 0.5, f"{tp:.2f} dBTP", f"<= {TRUE_PEAK + 0.5:.1f}"))
    return rep
