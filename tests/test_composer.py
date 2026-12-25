import json

import pytest
from PIL import Image

from pr_demo_studio.composer import Composer, ease_in_out_cubic, ease_out_cubic, paste
from pr_demo_studio.diff_parser import PRMeta, load_diff, parse_diff
from pr_demo_studio.pipeline import DemoOptions, make_demo
from pr_demo_studio.qa import verify
from pr_demo_studio.script_gen import assign_timings, build_storyboard
from pr_demo_studio.spec import DemoSpec, load_spec

from conftest import requires_ffmpeg


@pytest.fixture
def board(sample_dir, fake_shots):
    spec = load_spec(sample_dir / "demo_spec.json")
    boxes = {"#alert-stack": (10, 62, 1900, 174), "#kpi-p95": (280, 107, 388, 140), "#alerts-panel": (1448, 266, 440, 520)}
    for c in spec.callouts:
        c.box = boxes[c.selector]
    summary = load_diff(sample_dir / "sample.diff")
    sb = build_storyboard(summary, spec, "both")
    assign_timings(sb, [1.5, 2.0, 2.0, 2.0, 2.0, 1.5])
    return Composer(sb, summary, spec, fake_shots)


def test_easing_bounds():
    for f in (ease_out_cubic, ease_in_out_cubic):
        assert f(-1) == 0 and f(0) == 0 and f(1) == 1 and f(2) == 1
        assert 0 < f(0.5) < 1


def test_paste_clips_offscreen():
    base = Image.new("RGBA", (100, 100))
    layer = Image.new("RGBA", (50, 50), (255, 0, 0, 255))
    paste(base, layer, -25, -25)
    paste(base, layer, 90, 90)
    paste(base, layer, 500, 500)
    assert base.getpixel((0, 0)) == (255, 0, 0, 255) and base.getpixel((95, 95)) == (255, 0, 0, 255)
    assert base.getpixel((50, 50))[3] == 0


def test_every_chapter_renders_1080p(board):
    for ch in board.sb.chapters:
        for frac in (0.0, 0.5, 0.99):
            im = board.frame(ch.start + frac * ch.duration)
            assert im.size == (1920, 1080) and im.mode == "RGB"


def test_wipe_reveals_after_progressively(board):
    wipe = board.sb.chapter("wipe")
    ps = [board.wipe_progress(t / 20 * wipe.duration, wipe.duration) for t in range(21)]
    assert ps[0] == 0 and ps[-1] == pytest.approx(1.0, abs=1e-6)
    assert all(b >= a - 1e-9 for a, b in zip(ps, ps[1:]))
    assert 0.5 in ps  # mid-point hold
    mid = board.frame(wipe.start + 0.5 * wipe.duration)
    # left half shows the dark AFTER shot, right half the light BEFORE shot
    assert sum(mid.getpixel((200, 600))) < sum(mid.getpixel((1700, 600)))


def test_default_keyframes_target_wipe_and_after(board):
    k1, k2 = board.default_keyframes()
    assert board.sb.chapters[board.chapter_at(k1)].kind == "wipe"
    assert board.sb.chapters[board.chapter_at(k2)].kind == "after"


def test_diff_only_mode_renders(multi_diff):
    s = parse_diff(multi_diff, PRMeta(title="Users API", number=9, repo="acme/api"))
    sb = build_storyboard(s, DemoSpec())
    comp = Composer(sb, s)
    for ch in sb.chapters:
        assert comp.frame(ch.start + ch.duration * 0.7).size == (1920, 1080)


@requires_ffmpeg
def test_render_mp4_and_verify(board, tmp_path):
    """FFmpeg composition with a -16 LUFS narration track, verified by ffprobe + loudnorm."""
    from pr_demo_studio.tts import ToneVoice, build_narration_track, loudnorm_two_pass, synthesize_chapters

    sb = board.sb
    clips = synthesize_chapters(sb.chapters, ToneVoice(words_per_second=8))
    raw = build_narration_track(clips, [c.start + 0.3 for c in sb.chapters], sb.total, tmp_path / "raw.wav")
    loudnorm_two_pass(raw, tmp_path / "n.wav")
    out = board.render(tmp_path / "out.mp4", tmp_path / "n.wav", workers=2, preset="ultrafast",
                       keyframes=[(1.0, tmp_path / "k.png")])
    rep = verify(out)
    assert rep.passed, rep.summary()
    assert abs(rep.loudness["input_i"] + 16) <= 0.5
    dur = float(rep.probe["format"]["duration"])
    assert abs(dur - sb.total) < 0.1
    with Image.open(tmp_path / "k.png") as im:
        assert im.size == (1920, 1080)


@requires_ffmpeg
def test_pipeline_no_tts_with_prebuilt_shots(sample_dir, fake_shots, tmp_path, monkeypatch):
    """make_demo end-to-end (fast tone narration), using fake screenshots instead of a browser."""
    from pr_demo_studio import capture, pipeline

    def fake_capture(spec, out_dir, serve=True):
        for c in spec.callouts:
            c.box = (300, 120, 400, 140)
        return {k: capture.Shot(k, v) for k, v in fake_shots.items()}

    monkeypatch.setattr(pipeline, "capture_states", fake_capture)
    spec = load_spec(sample_dir / "demo_spec.json")
    summary = pipeline.load_summary(spec)
    opts = DemoOptions(output=tmp_path / "demo.mp4", no_tts=True, mode="wipe", comment_out=tmp_path / "c.md",
                       keyframes_dir=tmp_path / "kf", storyboard_out=tmp_path / "sb.json", workers=4)
    res = make_demo(spec, summary, opts, log=lambda *_: None)
    assert res.qa.passed, res.qa.summary()
    assert 15.0 <= res.storyboard.total <= 30.0
    assert [p.name for p in res.keyframes] == ["frame_01.png", "frame_02.png"]
    assert all(p.exists() for p in res.keyframes)
    assert "## 🎬 PR Demo — #482" in (tmp_path / "c.md").read_text()
    sb = json.loads((tmp_path / "sb.json").read_text())
    assert [c["kind"] for c in sb["chapters"]] == ["title", "before", "wipe", "after", "outro"]
