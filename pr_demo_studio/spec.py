"""Demo spec: the declarative description of a before/after UI demo.

A spec is JSON. Every field is optional except that at least one of ``before``/``after`` needs a
``url`` or ``html`` source when screenshots are wanted. Relative paths resolve against the spec file.

.. code-block:: json

    {
      "title": "Observability dashboard redesign", "repo": "acme/observatory", "pr_number": 482,
      "diff": "sample.diff",
      "viewport": {"width": 1920, "height": 1080},
      "before": {"html": "before.html", "wait_for": "#app", "actions": [], "label": "Legacy table",
                 "banner": "Alert noise buries the signal"},
      "after":  {"html": "after.html", "wait_for": "[data-ready=true]",
                 "actions": [{"click": "#range-24h"}, {"wait": 250}],
                 "banner": "p95 latency 412 ms -> 158 ms"},
      "callouts": [{"selector": "#kpi-p95", "label": "p95 -62%", "state": "after"}],
      "checks": ["148 unit tests passed"], "mode": "both", "voice": "bm_george",
      "narration": {"title": "optional override line", "after": "..."}
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import StudioError


@dataclass
class Callout:
    label: str
    selector: str | None = None
    state: str = "after"          # before | after
    detail: str = ""
    box: tuple[float, float, float, float] | None = None  # x, y, w, h in CSS px (filled by capture)

    @classmethod
    def from_obj(cls, obj: Any) -> "Callout":
        if isinstance(obj, str):
            return cls(label=obj)
        box = obj.get("box")
        return cls(label=str(obj.get("label", "")), selector=obj.get("selector"),
                   state=str(obj.get("state", "after")), detail=str(obj.get("detail", "")),
                   box=tuple(box) if box else None)


@dataclass
class UIState:
    url: str | None = None
    html: str | None = None           # path to a local HTML file
    wait_for: str | None = None
    actions: list[dict] = field(default_factory=list)
    label: str = ""
    banner: str = ""
    detail: str = ""
    full_page: bool = False
    display_url: str = ""

    @property
    def has_source(self) -> bool:
        return bool(self.url or self.html)

    @classmethod
    def from_obj(cls, obj: Any, base: Path) -> "UIState":
        if obj is None:
            return cls()
        if isinstance(obj, str):
            obj = {"url": obj} if "://" in obj else {"html": obj}
        html = obj.get("html")
        if html and not Path(html).is_absolute():
            html = str((base / html).resolve())
        return cls(url=obj.get("url"), html=html, wait_for=obj.get("wait_for"),
                   actions=list(obj.get("actions", [])), label=str(obj.get("label", "")),
                   banner=str(obj.get("banner", "")), detail=str(obj.get("detail", "")),
                   full_page=bool(obj.get("full_page", False)),
                   display_url=str(obj.get("display_url", "")))


@dataclass
class DemoSpec:
    title: str = ""
    repo: str = ""
    pr_number: int | None = None
    author: str = ""
    diff: str | None = None
    viewport: tuple[int, int] = (1920, 1080)
    before: UIState = field(default_factory=UIState)
    after: UIState = field(default_factory=UIState)
    callouts: list[Callout] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)   # [{"label": "p95 latency", "before": "412 ms", "after": "158 ms", "delta": "-62%"}]
    headline: str = ""
    impact: str = ""
    mode: str | None = None
    voice: str | None = None
    narration: dict[str, str] = field(default_factory=dict)
    video_url: str = ""
    base_dir: Path = field(default_factory=Path.cwd)

    @property
    def has_ui(self) -> bool:
        return self.before.has_source or self.after.has_source

    @classmethod
    def from_dict(cls, data: dict, base_dir: Path | None = None) -> "DemoSpec":
        base = (base_dir or Path.cwd()).resolve()
        vp = data.get("viewport") or {}
        diff = data.get("diff")
        if diff and not Path(diff).is_absolute():
            diff = str((base / diff).resolve())
        pr = data.get("pr_number", data.get("pr"))
        return cls(
            title=str(data.get("title", "")), repo=str(data.get("repo", "")),
            pr_number=int(pr) if pr not in (None, "") else None, author=str(data.get("author", "")),
            diff=diff, viewport=(int(vp.get("width", 1920)), int(vp.get("height", 1080))),
            before=UIState.from_obj(data.get("before"), base), after=UIState.from_obj(data.get("after"), base),
            callouts=[Callout.from_obj(c) for c in data.get("callouts", [])],
            checks=[str(c) for c in data.get("checks", [])], metrics=list(data.get("metrics", [])),
            headline=str(data.get("headline", "")), impact=str(data.get("impact", "")),
            mode=data.get("mode"), voice=data.get("voice"),
            narration={str(k): str(v) for k, v in (data.get("narration") or {}).items()},
            video_url=str(data.get("video_url", "")), base_dir=base,
        )


def load_spec(path: str | Path) -> DemoSpec:
    p = Path(path)
    if not p.exists():
        raise StudioError(f"Spec file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StudioError(f"Spec {p} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise StudioError(f"Spec {p} must be a JSON object")
    return DemoSpec.from_dict(data, p.parent)
