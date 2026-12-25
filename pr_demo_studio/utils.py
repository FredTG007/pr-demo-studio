"""Small shared helpers: errors, subprocess wrappers, hashing, time formatting."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable


class StudioError(RuntimeError):
    """User-facing error raised for invalid input or a failed external tool."""


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise StudioError(f"Required tool {name!r} was not found on PATH")
    return path


def run(cmd: list[str], *, input_bytes: bytes | None = None, check: bool = True,
        timeout: float | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout)
    if check and proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-2000:]
        raise StudioError(f"Command failed ({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def run_ffmpeg(args: list[str], **kw) -> subprocess.CompletedProcess:
    return run([require_tool("ffmpeg"), "-hide_banner", "-nostdin", *args], **kw)


def sha1_of(*parts: object) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\x00")
    return h.hexdigest()


def fmt_ts(seconds: float) -> str:
    """Format seconds as M:SS (GitHub-friendly chapter timestamps)."""
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def plural(n: int, word: str, suffix: str = "s") -> str:
    return f"{n} {word}{'' if n == 1 else suffix}"


def first(items: Iterable, default=None):
    for x in items:
        return x
    return default


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
