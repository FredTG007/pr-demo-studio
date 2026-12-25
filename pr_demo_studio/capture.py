"""Before/after UI capture via Playwright (Chromium, 1920x1080, deviceScaleFactor=1).

Playwright is used in-process when importable. Otherwise capture is transparently delegated to
another interpreter that has it (``$PR_DEMO_PLAYWRIGHT_PYTHON``, ``/usr/bin/python3``, ``python3``)
by running the dependency-free :mod:`pr_demo_studio._worker.capture_worker` script in a subprocess.
Local HTML files are served over a throwaway ``127.0.0.1`` HTTP server so relative assets, fetch()
and ES modules behave exactly as in a real dev server.
"""

from __future__ import annotations

import functools
import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .spec import DemoSpec, UIState
from .utils import StudioError

WORKER = Path(__file__).with_name("_worker") / "capture_worker.py"


@dataclass
class Shot:
    name: str
    path: Path
    boxes: dict[str, list[float]] = field(default_factory=dict)
    frames: list[dict] = field(default_factory=list)
    title: str = ""


# ------------------------------------------------------------------ backend discovery
def _inprocess_available() -> bool:
    return importlib.util.find_spec("playwright") is not None


@functools.lru_cache(maxsize=1)
def find_playwright_python() -> str | None:
    """Return an interpreter path that can ``import playwright`` (other than this one), or None."""
    cands = [os.environ.get("PR_DEMO_PLAYWRIGHT_PYTHON"), "/usr/bin/python3", shutil.which("python3"),
             shutil.which("python")]
    seen: set[str] = set()
    for c in cands:
        if not c or c in seen or not Path(c).exists():
            continue
        seen.add(c)
        try:
            proc = subprocess.run([c, "-c", "import playwright.sync_api"], capture_output=True, timeout=30,
                                  cwd=tempfile.gettempdir())
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0:
            return c
    return None


def backend() -> str:
    """Describe which capture backend will be used ("inprocess", "subprocess:<python>", or "none")."""
    if _inprocess_available() and not os.environ.get("PR_DEMO_FORCE_SUBPROCESS"):
        return "inprocess"
    py = find_playwright_python()
    return f"subprocess:{py}" if py else "none"


def playwright_available() -> bool:
    return backend() != "none"


# ------------------------------------------------------------------ local server
class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # noqa: D401 - silence access log
        pass


@contextmanager
def serve_directory(root: Path) -> Iterator[str]:
    """Serve *root* on an ephemeral localhost port for the duration of the context."""
    handler = functools.partial(_QuietHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


# ------------------------------------------------------------------ public API
def run_job(job: dict) -> dict:
    """Execute a capture job with the best available backend."""
    mode = backend()
    if mode == "inprocess":
        from ._worker import capture_worker
        return capture_worker.run_job(job)
    if mode == "none":
        raise StudioError("Playwright is not available: install it (pip install playwright) or set "
                          "PR_DEMO_PLAYWRIGHT_PYTHON to an interpreter that has it")
    py = mode.split(":", 1)[1]
    with tempfile.TemporaryDirectory(prefix="prdemo-cap-") as td:
        job_p, res_p = Path(td) / "job.json", Path(td) / "result.json"
        job_p.write_text(json.dumps(job), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        proc = subprocess.run([py, str(WORKER), str(job_p), str(res_p)], capture_output=True, text=True,
                              cwd=td, env=env, timeout=600)
        if not res_p.exists():
            raise StudioError(f"Capture worker crashed ({proc.returncode}):\n{proc.stderr[-2000:]}")
        result = json.loads(res_p.read_text(encoding="utf-8"))
    if not result.get("ok"):
        raise StudioError(f"Capture failed: {result.get('error')}")
    return result


def _target(name: str, state: UIState, out: Path, url: str, selectors: list[str]) -> dict:
    return {"name": name, "url": url, "out": str(out), "wait_for": state.wait_for,
            "actions": state.actions, "selectors": selectors, "full_page": state.full_page}


def capture_states(spec: DemoSpec, out_dir: str | Path, *, serve: bool = True) -> dict[str, Shot]:
    """Capture the spec's ``before``/``after`` states to ``<out_dir>/{before,after}.png``.

    Callout selectors are resolved to bounding boxes (CSS px), written back onto ``spec.callouts``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    states = [(n, s) for n, s in (("before", spec.before), ("after", spec.after)) if s.has_source]
    if not states:
        raise StudioError("Spec has no before/after url or html to capture")
    html_dirs = {str(Path(s.html).resolve().parent) for _, s in states if s.html and not s.url}
    for _, s in states:
        if s.html and not Path(s.html).exists():
            raise StudioError(f"HTML file not found: {s.html}")

    def build(base_urls: dict[str, str]) -> dict:
        targets = []
        for name, s in states:
            if s.url:
                url = s.url
            elif serve:
                p = Path(s.html).resolve()
                url = f"{base_urls[str(p.parent)]}/{p.name}"
            else:
                url = Path(s.html).resolve().as_uri()
            sels = [c.selector for c in spec.callouts if c.selector and (c.state == name)]
            targets.append(_target(name, s, out / f"{name}.png", url, sels))
        return {"viewport": list(spec.viewport), "device_scale_factor": 1, "targets": targets}

    if serve and html_dirs:
        with _serve_many(sorted(html_dirs)) as bases:
            result = run_job(build(bases))
    else:
        result = run_job(build({}))

    shots: dict[str, Shot] = {}
    for t in result["targets"]:
        shots[t["name"]] = Shot(t["name"], Path(t["out"]), t.get("boxes", {}), t.get("frames", []), t.get("title", ""))
    for c in spec.callouts:
        shot = shots.get(c.state)
        if shot and c.selector and c.selector in shot.boxes:
            c.box = tuple(shot.boxes[c.selector])
    return shots


@contextmanager
def _serve_many(dirs: list[str]) -> Iterator[dict[str, str]]:
    stack: list = []
    bases: dict[str, str] = {}
    try:
        for d in dirs:
            cm = serve_directory(Path(d))
            bases[d] = cm.__enter__()
            stack.append(cm)
        yield bases
    finally:
        for cm in reversed(stack):
            cm.__exit__(None, None, None)


def capture_url(url: str, out: str | Path, *, viewport=(1920, 1080), wait_for: str | None = None,
                actions: list[dict] | None = None) -> Shot:
    """Capture a single URL (``http(s)://`` or ``file://``) to a PNG."""
    job = {"viewport": list(viewport), "targets": [{"name": "shot", "url": url, "out": str(out),
                                                    "wait_for": wait_for, "actions": actions or []}]}
    t = run_job(job)["targets"][0]
    return Shot("shot", Path(t["out"]), t.get("boxes", {}), t.get("frames", []), t.get("title", ""))


if __name__ == "__main__":  # pragma: no cover - debugging aid
    print(backend(), sys.executable)
