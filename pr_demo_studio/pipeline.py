"""End-to-end orchestration: inputs -> storyboard -> capture -> narration -> video -> comment -> QA."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import SAMPLE_RATE
from .capture import capture_states
from .composer import Composer
from .diff_parser import DiffSummary, PRMeta, diff_from_git, load_diff, parse_diff
from .markdown import render_pr_comment
from .qa import QAReport, verify
from .script_gen import LEAD_IN, Storyboard, assign_timings, build_storyboard
from .spec import DemoSpec
from .tts import build_narration_track, loudnorm_two_pass, make_voice, synthesize_chapters
from .utils import StudioError


@dataclass
class DemoOptions:
    output: Path = Path("pr_demo.mp4")
    voice: str = "bm_george"
    mode: str | None = None
    no_tts: bool = False
    speed: float = 1.0
    comment_out: Path | None = None
    keyframes_dir: Path | None = None
    storyboard_out: Path | None = None
    min_duration: float = 15.0
    max_duration: float = 30.0
    workers: int | None = None
    keep_work: bool = False
    work_dir: Path | None = None
    tts_cache: Path | None = None
    qa: bool = True
    serve: bool = True


@dataclass
class DemoResult:
    output: Path
    storyboard: Storyboard
    summary: DiffSummary
    comment_path: Path | None = None
    keyframes: list[Path] = field(default_factory=list)
    qa: QAReport | None = None
    loudness: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


def load_summary(spec: DemoSpec, *, diff: str | None = None, git_range: str | None = None,
                 repo_dir: str = ".", meta: PRMeta | None = None) -> DiffSummary:
    meta = meta or PRMeta()
    meta.title = meta.title or spec.title
    meta.repo = meta.repo or spec.repo
    meta.number = meta.number or spec.pr_number
    meta.author = meta.author or spec.author
    if git_range:
        return diff_from_git(git_range, repo_dir, meta)
    path = diff or spec.diff
    if path:
        return load_diff(path, meta)
    if not spec.has_ui:
        raise StudioError("Provide a diff (--diff / --git-range) or a before/after UI spec")
    return parse_diff("", meta)


def make_demo(spec: DemoSpec, summary: DiffSummary, opts: DemoOptions,
              log: Callable[[str], None] = print) -> DemoResult:
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    sb = build_storyboard(summary, spec, opts.mode)
    log(f"• storyboard: {len(sb.chapters)} chapters, mode={sb.mode}")
    own_work = opts.work_dir is None
    work = Path(opts.work_dir or tempfile.mkdtemp(prefix="prdemo-work-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        shots = {}
        if sb.mode != "diff":
            t0 = time.perf_counter()
            captured = capture_states(spec, work / "shots", serve=opts.serve)
            shots = {k: v.path for k, v in captured.items()}
            timings["capture"] = time.perf_counter() - t0
            log(f"• captured {', '.join(shots)} at {spec.viewport[0]}x{spec.viewport[1]} "
                f"({timings['capture']:.1f}s, {sum(len(v.boxes) for v in captured.values())} callout boxes)")

        t0 = time.perf_counter()
        voice = make_voice(opts.voice, no_tts=opts.no_tts, speed=opts.speed, cache_dir=opts.tts_cache)
        clips = synthesize_chapters(sb.chapters, voice)
        speech = sum(c.duration for c in clips)
        budget = opts.max_duration - len(clips) * (LEAD_IN + 0.35)
        faster = min(1.15, opts.speed * speech / max(1.0, budget))
        if not opts.no_tts and speech > budget and faster > opts.speed * 1.03:
            log(f"• narration {speech:.1f}s is long; re-voicing at speed {faster:.2f}")
            voice = make_voice(opts.voice, speed=faster, cache_dir=opts.tts_cache)
            clips = synthesize_chapters(sb.chapters, voice)
        assign_timings(sb, [c.duration for c in clips], min_total=opts.min_duration, max_total=opts.max_duration)
        timings["tts"] = time.perf_counter() - t0
        log(f"• narration ({voice.engine}{'' if opts.no_tts else ':' + opts.voice}): "
            f"{sum(c.duration for c in clips):.1f}s speech, video {sb.total:.2f}s")

        t0 = time.perf_counter()
        sfx = [("chime", 0.15)] + [("whoosh", c.start + 0.1 * c.duration - 0.2) for c in sb.chapters if c.kind == "wipe"]
        sfx += [("whoosh", c.start + 0.05) for c in sb.chapters if c.kind == "split"]
        raw = build_narration_track(clips, [c.start + LEAD_IN for c in sb.chapters], sb.total,
                                    work / "narration_raw.wav", sfx)
        loud = loudnorm_two_pass(raw, work / "narration.wav")
        timings["audio"] = time.perf_counter() - t0
        log(f"• audio mastered: {loud['output_i']:.2f} LUFS, {loud['output_tp']:.2f} dBTP "
            f"({loud['normalization_type'] or 'linear'}) @ {SAMPLE_RATE} Hz stereo")

        t0 = time.perf_counter()
        comp = Composer(sb, summary, spec, shots)
        kf: list[tuple[float, Path]] = []
        if opts.keyframes_dir:
            kf = [(t, Path(opts.keyframes_dir) / f"frame_{i + 1:02d}.png") for i, t in enumerate(comp.prepare().default_keyframes())]
        comp.render(opts.output, work / "narration.wav", workers=opts.workers, keyframes=kf)
        timings["render"] = time.perf_counter() - t0
        log(f"• rendered {opts.output} ({timings['render']:.1f}s)")

        report = None
        if opts.qa:
            report = verify(opts.output, max_duration=opts.max_duration + 0.5)
            log(report.summary())
        comment_path = None
        if opts.comment_out:
            comment_path = Path(opts.comment_out)
            comment_path.parent.mkdir(parents=True, exist_ok=True)
            comment_path.write_text(render_pr_comment(summary, sb, spec, video_name=Path(opts.output).name,
                                                      qa=report.to_dict() if report else None,
                                                      duration=sb.total), encoding="utf-8")
            log(f"• PR comment -> {comment_path}")
        if opts.storyboard_out:
            Path(opts.storyboard_out).write_text(json.dumps(sb.to_dict(), indent=2), encoding="utf-8")
        timings["total"] = time.perf_counter() - t_all
        return DemoResult(Path(opts.output), sb, summary, comment_path, [p for _, p in kf], report, loud, timings)
    finally:
        if own_work and not opts.keep_work:
            shutil.rmtree(work, ignore_errors=True)
