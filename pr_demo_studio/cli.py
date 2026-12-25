"""Command-line interface.

    python -m pr_demo_studio demo --spec examples/sample_dashboard/demo_spec.json --output proof/pr_demo.mp4
    python -m pr_demo_studio demo --diff change.diff --title "Fix cache" --pr-number 12 --repo acme/api
    python -m pr_demo_studio demo --git-range main..feature --before-url http://localhost:3000 \\
        --after-url http://localhost:3001 --wait-for "#app"
    python -m pr_demo_studio parse-diff change.diff
    python -m pr_demo_studio qa proof/pr_demo.mp4
    python -m pr_demo_studio doctor
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__
from .diff_parser import PRMeta, load_diff
from .spec import Callout, DemoSpec, UIState, load_spec
from .utils import StudioError


def _add_demo(sub) -> None:
    p = sub.add_parser("demo", help="Render a narrated PR demo video", formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("PR / diff input")
    src.add_argument("--diff", help="unified diff file (git diff / gh pr diff output)")
    src.add_argument("--git-range", help="git revision range, e.g. main..feature (runs git diff)")
    src.add_argument("--repo-dir", default=".", help="repository for --git-range (default: .)")
    src.add_argument("--title", help="PR title")
    src.add_argument("--pr-number", type=int, help="PR number")
    src.add_argument("--repo", help="owner/name")
    src.add_argument("--author", help="PR author")
    ui = p.add_argument_group("before/after UI input")
    ui.add_argument("--spec", help="demo spec JSON (before/after states, actions, callouts, narration)")
    ui.add_argument("--before-url")
    ui.add_argument("--after-url")
    ui.add_argument("--before-html", help="local HTML file for the BEFORE state (served on localhost)")
    ui.add_argument("--after-html", help="local HTML file for the AFTER state")
    ui.add_argument("--wait-for", help="CSS selector to wait for before capturing (both states)")
    ui.add_argument("--viewport", default=None, help="WxH (default 1920x1080)")
    ui.add_argument("--callout", action="append", default=[], metavar="SELECTOR=LABEL",
                    help="highlight an AFTER element, e.g. '#kpi-p95=p95 latency -62%%' (repeatable)")
    ui.add_argument("--headline", help="one-line headline of the change")
    out = p.add_argument_group("output")
    out.add_argument("--output", "-o", default="pr_demo.mp4", help="output MP4 path")
    out.add_argument("--voice", default=None, help="Kokoro voice: bm_george (default) | am_michael | ...")
    out.add_argument("--speed", type=float, default=1.0, help="narration speed (default 1.0)")
    out.add_argument("--mode", choices=["split", "wipe", "both"], default=None, help="comparison style (default both)")
    out.add_argument("--comment-out", help="write the GitHub PR comment markdown here")
    out.add_argument("--keyframes-dir", help="write frame_01.png / frame_02.png keyframes here")
    out.add_argument("--storyboard-out", help="write the timed storyboard JSON here")
    out.add_argument("--no-tts", action="store_true", help="fast mode: synthetic tone narration (tests/CI)")
    out.add_argument("--min-duration", type=float, default=15.0)
    out.add_argument("--max-duration", type=float, default=30.0)
    out.add_argument("--workers", type=int, default=None, help="frame render processes (default: cpu count, max 8)")
    out.add_argument("--work-dir", help="keep intermediates in this directory (default: temp, auto-cleaned)")
    out.add_argument("--no-serve", action="store_true", help="load local HTML via file:// instead of localhost HTTP")
    out.add_argument("--no-qa", action="store_true", help="skip ffprobe/loudness verification")
    out.add_argument("--quiet", "-q", action="store_true")


def _spec_from_args(a) -> DemoSpec:
    spec = load_spec(a.spec) if a.spec else DemoSpec()
    if a.title:
        spec.title = a.title
    if a.repo:
        spec.repo = a.repo
    if a.pr_number:
        spec.pr_number = a.pr_number
    if a.author:
        spec.author = a.author
    if a.headline:
        spec.headline = a.headline
    base = Path.cwd()
    for name in ("before", "after"):
        url, html = getattr(a, f"{name}_url"), getattr(a, f"{name}_html")
        if url or html:
            st = UIState.from_obj({"url": url} if url else {"html": html}, base)
            old: UIState = getattr(spec, name)
            st.actions, st.label, st.banner, st.detail = old.actions, old.label, old.banner, old.detail
            st.wait_for = old.wait_for
            setattr(spec, name, st)
        if a.wait_for:
            getattr(spec, name).wait_for = a.wait_for
    if a.viewport:
        w, _, h = a.viewport.lower().partition("x")
        spec.viewport = (int(w), int(h))
    for c in a.callout:
        sel, _, label = c.partition("=")
        spec.callouts.append(Callout(label=label or sel, selector=sel, state="after"))
    return spec


def cmd_demo(a) -> int:
    from .pipeline import DemoOptions, load_summary, make_demo

    spec = _spec_from_args(a)
    meta = PRMeta(title=a.title or "", number=a.pr_number, repo=a.repo or "", author=a.author or "")
    summary = load_summary(spec, diff=a.diff, git_range=a.git_range, repo_dir=a.repo_dir, meta=meta)
    opts = DemoOptions(output=Path(a.output), voice=a.voice or spec.voice or "bm_george", mode=a.mode,
                       no_tts=a.no_tts, speed=a.speed,
                       comment_out=Path(a.comment_out) if a.comment_out else None,
                       keyframes_dir=Path(a.keyframes_dir) if a.keyframes_dir else None,
                       storyboard_out=Path(a.storyboard_out) if a.storyboard_out else None,
                       min_duration=a.min_duration, max_duration=a.max_duration, workers=a.workers,
                       work_dir=Path(a.work_dir) if a.work_dir else None, qa=not a.no_qa,
                       serve=not a.no_serve)
    log = (lambda *_: None) if a.quiet else (lambda m: print(m, flush=True))
    res = make_demo(spec, summary, opts, log)
    log(f"\n✔ {res.output}  ({res.storyboard.total:.1f}s, {len(res.storyboard.chapters)} chapters)")
    for kf in res.keyframes:
        log(f"  keyframe: {kf}")
    if res.qa is not None and not res.qa.passed:
        return 3
    return 0


def cmd_parse(a) -> int:
    s = load_diff(a.diff, PRMeta(title=a.title or "", number=a.pr_number, repo=a.repo or ""))
    if a.json:
        print(json.dumps(s.to_dict(), indent=2))
        return 0
    print(f"{s.file_count} files  +{s.additions} -{s.deletions}  primary={s.primary_category}  risk={s.risk_level}")
    for cat, v in s.by_category().items():
        print(f"  {v['label']:<14} {v['files']:>3} files  +{v['additions']:<5} -{v['deletions']}")
    for f in s.files:
        print(f"  [{f.status[:3]}] {f.path}  +{f.additions} -{f.deletions}  ({f.category})")
    for h in s.highlights:
        print(f"  ✨ {h.text}")
    for r in s.risks:
        print(f"  ⚠ [{r.level}] {r.text}")
    return 0


def cmd_qa(a) -> int:
    from .qa import verify

    rep = verify(a.video, min_duration=a.min_duration, max_duration=a.max_duration)
    print(json.dumps(rep.to_dict(), indent=2) if a.json else rep.summary())
    return 0 if rep.passed else 3


def cmd_doctor(_a) -> int:
    from . import capture, theme, tts

    ok = True
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        ok &= bool(path)
        print(f"{'✔' if path else '✘'} {tool:<10} {path or 'missing'}")
    be = capture.backend()
    ok &= be != "none"
    print(f"{'✔' if be != 'none' else '✘'} playwright {be}")
    try:
        import kokoro  # noqa: F401
        print(f"✔ kokoro     importable (weights cached: {tts._kokoro_cached()})")
    except ImportError:
        print("~ kokoro     not importable (use --no-tts)")
    for role in ("black", "bold", "regular", "mono"):
        print(f"  font {role:<8} {theme.font_path(role)}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pr_demo_studio", description="Turn a pull request into a narrated demo video.")
    ap.add_argument("--version", action="version", version=f"pr-demo-studio {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_demo(sub)
    pp = sub.add_parser("parse-diff", help="Summarize a unified diff")
    pp.add_argument("diff")
    pp.add_argument("--title")
    pp.add_argument("--pr-number", type=int)
    pp.add_argument("--repo")
    pp.add_argument("--json", action="store_true")
    q = sub.add_parser("qa", help="Verify an MP4 (codec, 1080p, AAC stereo, -16 LUFS)")
    q.add_argument("video")
    q.add_argument("--min-duration", type=float, default=None)
    q.add_argument("--max-duration", type=float, default=None)
    q.add_argument("--json", action="store_true")
    sub.add_parser("doctor", help="Check ffmpeg, Playwright, Kokoro and fonts")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"demo": cmd_demo, "parse-diff": cmd_parse, "qa": cmd_qa, "doctor": cmd_doctor}[args.cmd](args)
    except StudioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
