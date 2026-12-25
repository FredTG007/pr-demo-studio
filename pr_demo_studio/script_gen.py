"""Generate a tight engineering walkthrough script and a timed storyboard.

The storyboard is a list of chapters. Each chapter has a visual ``kind`` (rendered by the composer),
an on-screen title, a narrator line (spoken by TTS), and callout badges. Timings are first estimated
from word counts and later *locked* to the real narration durations via :func:`assign_timings`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .diff_parser import CATEGORY_LABELS, DiffSummary, PRMeta
from .spec import DemoSpec
from .utils import fmt_ts, plural

WORDS_PER_SECOND = 2.3          # Kokoro bm_george/am_michael at speed 1.0
LEAD_IN = 0.35                  # silence before the narrator starts in each chapter
TAIL = 0.5                      # breathing room after the line ends
MIN_DURATION = {"title": 3.4, "before": 3.6, "wipe": 4.6, "split": 4.2, "after": 4.0,
                "overview": 4.2, "highlights": 4.2, "outro": 3.8}
KIND_TITLES = {"title": "Intro", "before": "Before", "wipe": "Wipe compare", "split": "Side by side",
               "after": "After", "overview": "Change map", "highlights": "Key changes", "outro": "Summary"}


@dataclass
class Chapter:
    id: str
    kind: str
    title: str
    narration: str
    badges: list[str] = field(default_factory=list)
    banner: str = ""
    detail: str = ""
    min_duration: float = 3.5
    start: float = 0.0
    duration: float = 0.0
    speech_duration: float = 0.0

    @property
    def end(self) -> float:
        return self.start + self.duration

    @property
    def timestamp(self) -> str:
        return fmt_ts(self.start)


@dataclass
class Storyboard:
    meta: PRMeta
    chapters: list[Chapter]
    mode: str = "both"
    headline: str = ""
    impact: str = ""
    checks: list[str] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)

    @property
    def total(self) -> float:
        return self.chapters[-1].end if self.chapters else 0.0

    def chapter(self, cid: str) -> Chapter | None:
        return next((c for c in self.chapters if c.id == cid), None)

    @property
    def script_text(self) -> str:
        return "\n".join(f"[{c.timestamp}] {c.title}: {c.narration}" for c in self.chapters)

    def to_dict(self) -> dict:
        return {"meta": asdict(self.meta), "mode": self.mode, "headline": self.headline,
                "impact": self.impact, "checks": self.checks, "metrics": self.metrics,
                "total": round(self.total, 3),
                "chapters": [{**asdict(c), "timestamp": c.timestamp} for c in self.chapters]}


# ------------------------------------------------------------------ speech helpers
_SPOKEN = [
    (re.compile(r"\s*(?:->|→|⟶)\s*"), " to "),
    (re.compile(r"(?<![\w])[−–-](\d)"), r"minus \1"),
    (re.compile(r"(?<![\w])\+(\d)"), r"plus \1"),
    (re.compile(r"\bp(\d{2})\b", re.I), lambda m: f"P{m.group(1)}"),
    (re.compile(r"(\d)\s?ms\b"), r"\1 milliseconds"),
    (re.compile(r"(\d)\s?s\b"), r"\1 seconds"),
    (re.compile(r"(\d)\s?%"), r"\1 percent"),
    (re.compile(r"\bPR\s?#?(\d+)"), r"P R \1"),
    (re.compile(r"#(\d+)"), r"number \1"),
    (re.compile(r"\bUI\b"), "U I"),
    (re.compile(r"\bCSS\b"), "C S S"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"[`*_]"), ""),
    (re.compile(r"\s+/\s+"), " and "),
    (re.compile(r"\s{2,}"), " "),
]


def speakable(text: str) -> str:
    """Normalize on-screen text into something a TTS voice reads naturally."""
    out = text
    for pat, rep in _SPOKEN:
        out = pat.sub(rep, out)
    return out.strip()


def estimate_speech(text: str) -> float:
    words = len(re.findall(r"[\w']+", text))
    return words / WORDS_PER_SECOND


def _sentence(text: str) -> str:
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def _join_human(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------ generation
def resolve_mode(requested: str | None, has_ui: bool) -> str:
    if not has_ui:
        return "diff"
    mode = (requested or "both").lower()
    if mode not in ("split", "wipe", "both"):
        raise ValueError(f"mode must be split, wipe or both (got {requested!r})")
    return mode


def build_storyboard(summary: DiffSummary, spec: DemoSpec | None = None, mode: str | None = None) -> Storyboard:
    spec = spec or DemoSpec()
    meta = summary.meta
    meta.title = meta.title or spec.title or "Untitled change"
    meta.repo = meta.repo or spec.repo
    meta.number = meta.number or spec.pr_number
    mode = resolve_mode(mode or spec.mode, spec.has_ui)
    narr = spec.narration
    cats = summary.by_category()
    primary = CATEGORY_LABELS.get(summary.primary_category, "code")
    headline = spec.headline or (summary.highlights[0].text if summary.highlights else meta.title)
    impact = spec.impact or headline

    after_callouts = [c for c in spec.callouts if c.state != "before"]
    before_callouts = [c for c in spec.callouts if c.state == "before"]
    checks = spec.checks or _default_checks(summary)

    chapters: list[Chapter] = []
    pr_words = f"Pull request {meta.number}" if meta.number else "This change"
    stat_line = (f"{plural(summary.file_count, 'file')}, plus {summary.additions}, "
                 f"minus {summary.deletions}")
    chapters.append(Chapter(
        "title", "title", meta.title,
        narr.get("title") or f"{pr_words}: {_sentence(meta.title)} {stat_line}.",
        badges=[CATEGORY_LABELS[c] for c in cats][:4]))

    if mode == "diff":
        top = summary.top_files(3)
        chapters.append(Chapter(
            "overview", "overview", "Change map",
            narr.get("overview") or (f"Most of the work lands in {primary}: "
                                     f"{_join_human([f.name for f in top])}."),
            badges=[f"{v['label']} +{v['additions']} -{v['deletions']}" for v in cats.values()][:5]))
        hl = [h.text for h in summary.highlights[:4]]
        chapters.append(Chapter(
            "highlights", "highlights", "Key changes",
            narr.get("highlights") or ("Key changes: " + _join_human(hl[:3]) + "." if hl
                                       else "The change is focused and self-contained."),
            badges=hl))
    else:
        bstate, astate = spec.before, spec.after
        chapters.append(Chapter(
            "before", "before", bstate.label or "Before",
            narr.get("before") or _sentence(f"Before this change: {bstate.banner or bstate.detail or 'the legacy view'}"),
            badges=[c.label for c in before_callouts][:3], banner=bstate.banner or "Current behaviour",
            detail=bstate.detail))
        if mode in ("wipe", "both"):
            chapters.append(Chapter(
                "wipe", "wipe", "Before → After",
                narr.get("wipe") or _sentence(f"Sweeping across to the new build: {headline}"),
                banner=headline))
        if mode in ("split", "both"):
            labels = [c.label for c in after_callouts][:3]
            chapters.append(Chapter(
                "split", "split", "Side by side",
                narr.get("split") or _sentence("Side by side, " + (_join_human(labels) if labels else "the difference is clear")),
                badges=labels))
        chapters.append(Chapter(
            "after", "after", astate.label or "After",
            narr.get("after") or _sentence(f"After: {astate.banner or impact}"),
            badges=[c.label for c in after_callouts][:3], banner=astate.banner or impact,
            detail=astate.detail))

    risk = summary.risk_level
    chapters.append(Chapter(
        "outro", "outro", "Summary",
        narr.get("outro") or _sentence(f"{_join_human(checks[:2])}. Risk is {risk}, ready for review"),
        badges=checks[:4]))

    for ch in chapters:
        ch.min_duration = MIN_DURATION.get(ch.kind, 3.5)
    sb = Storyboard(meta=meta, chapters=chapters, mode=mode, headline=headline, impact=impact,
                    checks=checks, metrics=spec.metrics)
    assign_timings(sb, [estimate_speech(speakable(c.narration)) for c in chapters])
    return sb


def _default_checks(summary: DiffSummary) -> list[str]:
    checks = [f"{plural(summary.file_count, 'file')} reviewed"]
    tests = [f for f in summary.files if f.category == "tests"]
    if tests:
        checks.append(f"{plural(len(tests), 'test file')} updated")
    checks.append(f"Risk: {summary.risk_level}")
    return checks


def assign_timings(sb: Storyboard, speech_durations: list[float], *, min_total: float = 0.0,
                   max_total: float | None = None) -> Storyboard:
    """Lock chapter durations to real narration lengths (plus lead-in/tail), then lay them out.

    If ``min_total`` is set, extra time is spread over the visual chapters (wipe/split first).
    If ``max_total`` is set, padding beyond the narration is trimmed proportionally.
    """
    if len(speech_durations) != len(sb.chapters):
        raise ValueError("need one speech duration per chapter")
    for ch, sd in zip(sb.chapters, speech_durations):
        ch.speech_duration = float(sd)
        ch.duration = max(ch.min_duration, LEAD_IN + sd + TAIL)
    total = sum(c.duration for c in sb.chapters)
    if min_total and total < min_total:
        extra = min_total - total
        visual = [c for c in sb.chapters if c.kind in ("wipe", "split", "after", "before")] or sb.chapters
        for c in visual:
            c.duration += extra / len(visual)
    elif max_total and total > max_total:
        floor = [LEAD_IN + c.speech_duration + 0.2 for c in sb.chapters]
        slack = [c.duration - f for c, f in zip(sb.chapters, floor)]
        over, avail = total - max_total, sum(max(0.0, s) for s in slack)
        if avail > 0:
            k = min(1.0, over / avail)
            for c, s in zip(sb.chapters, slack):
                c.duration -= max(0.0, s) * k
    t = 0.0
    for c in sb.chapters:
        c.duration = round(c.duration * 30) / 30  # frame-align
        c.start = round(t, 4)
        t += c.duration
    return sb
