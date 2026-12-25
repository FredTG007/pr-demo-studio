import pytest

from pr_demo_studio.diff_parser import parse_diff, PRMeta
from pr_demo_studio.script_gen import (LEAD_IN, TAIL, assign_timings, build_storyboard, estimate_speech,
                                       resolve_mode, speakable)
from pr_demo_studio.spec import DemoSpec, load_spec


@pytest.fixture
def ui_spec(sample_dir):
    return load_spec(sample_dir / "demo_spec.json")


def test_storyboard_both_mode(multi_diff, ui_spec):
    sb = build_storyboard(parse_diff(multi_diff), ui_spec, "both")
    assert [c.kind for c in sb.chapters] == ["title", "before", "wipe", "split", "after", "outro"]
    assert sb.meta.number == 482 and sb.meta.repo == "acme/observatory"
    assert all(c.narration for c in sb.chapters)


@pytest.mark.parametrize("mode,kinds", [
    ("wipe", ["title", "before", "wipe", "after", "outro"]),
    ("split", ["title", "before", "split", "after", "outro"]),
])
def test_storyboard_modes(multi_diff, ui_spec, mode, kinds):
    assert [c.kind for c in build_storyboard(parse_diff(multi_diff), ui_spec, mode).chapters] == kinds


def test_diff_only_storyboard(multi_diff):
    s = parse_diff(multi_diff, PRMeta(title="Add users API", number=7, repo="acme/api"))
    sb = build_storyboard(s, DemoSpec())
    assert sb.mode == "diff"
    assert [c.kind for c in sb.chapters] == ["title", "overview", "highlights", "outro"]
    assert "Pull request 7" in sb.chapters[0].narration
    assert "plus 11" in sb.chapters[0].narration


def test_generated_narration_without_overrides(multi_diff, ui_spec):
    ui_spec.narration = {}
    sb = build_storyboard(parse_diff(multi_diff), ui_spec)
    before = sb.chapter("before").narration
    assert before.startswith("Before this change:") and before.endswith(".")
    assert "p95" in sb.chapter("split").narration.lower()


def test_invalid_mode():
    with pytest.raises(ValueError):
        resolve_mode("zoom", True)
    assert resolve_mode("split", False) == "diff"


def test_timings_lock_to_speech(multi_diff, ui_spec):
    sb = build_storyboard(parse_diff(multi_diff), ui_spec)
    speech = [1.0, 6.0, 2.0, 5.5, 3.0, 2.5]
    assign_timings(sb, speech)
    t = 0.0
    for ch, sd in zip(sb.chapters, speech):
        assert ch.duration >= LEAD_IN + sd + TAIL - 1 / 30
        assert ch.duration >= ch.min_duration - 1 / 30
        assert abs(ch.start - t) < 1e-3
        assert abs(ch.duration * 30 - round(ch.duration * 30)) < 1e-6  # frame aligned
        t += ch.duration
    assert abs(sb.total - t) < 1e-3
    assert sb.chapter("before").duration == pytest.approx(LEAD_IN + 6.0 + TAIL, abs=1 / 30)


def test_timings_min_and_max_total(multi_diff, ui_spec):
    sb = build_storyboard(parse_diff(multi_diff), ui_spec)
    assign_timings(sb, [0.5] * 6, min_total=40)
    assert sb.total == pytest.approx(40, abs=0.1)
    assign_timings(sb, [3.5] * 6, max_total=26)
    assert sb.total <= 26.1
    for ch in sb.chapters:
        assert ch.duration >= LEAD_IN + 3.5 + 0.2 - 1 / 30
    with pytest.raises(ValueError):
        assign_timings(sb, [1.0])


def test_speakable():
    assert speakable("p95 412 ms → 158 ms") == "P95 412 milliseconds to 158 milliseconds"
    assert speakable("latency -62% (PR #482)") == "latency minus 62 percent (P R 482)"
    assert speakable("`KpiCard` UI / API") == "KpiCard U I and A P I"
    assert estimate_speech("one two three four five six") == pytest.approx(6 / 2.3)


def test_script_text_and_dict(multi_diff, ui_spec):
    sb = build_storyboard(parse_diff(multi_diff), ui_spec)
    assert sb.script_text.splitlines()[0].startswith("[0:00] ")
    d = sb.to_dict()
    assert len(d["chapters"]) == 6 and d["chapters"][1]["timestamp"] == sb.chapters[1].timestamp
