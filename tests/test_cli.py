import json

import pytest

from pr_demo_studio.cli import build_parser, main

from conftest import requires_ffmpeg, requires_playwright


def test_parse_diff_text(sample_dir, capsys):
    assert main(["parse-diff", str(sample_dir / "sample.diff")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("12 files  +236 -47") and "GET /latency/summary" in out


def test_parse_diff_json(sample_dir, capsys):
    assert main(["parse-diff", str(sample_dir / "sample.diff"), "--json", "--pr-number", "5"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["stats"]["additions"] == 236 and data["meta"]["number"] == 5


def test_demo_args_parse():
    a = build_parser().parse_args(["demo", "--diff", "x.diff", "--before-url", "http://a", "--after-html", "b.html",
                                   "--mode", "split", "--voice", "am_michael", "--no-tts", "--callout", "#k=Faster"])
    assert a.mode == "split" and a.voice == "am_michael" and a.no_tts and a.callout == ["#k=Faster"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["demo", "--mode", "zoom"])


def test_errors_are_reported(tmp_path, capsys):
    assert main(["demo", "--diff", str(tmp_path / "missing.diff"), "--no-tts"]) == 2
    assert "Diff file not found" in capsys.readouterr().err


def test_doctor(capsys):
    main(["doctor"])
    assert "ffmpeg" in capsys.readouterr().out


@requires_ffmpeg
def test_cli_diff_only_demo(sample_dir, tmp_path, capsys):
    out = tmp_path / "d.mp4"
    rc = main(["demo", "--diff", str(sample_dir / "sample.diff"), "--title", "Dashboard v2", "--pr-number", "12",
               "--repo", "acme/obs", "--no-tts", "--output", str(out), "--comment-out", str(tmp_path / "c.md"),
               "--workers", "4", "-q"])
    assert rc == 0 and out.exists()
    assert "#12 Dashboard v2" in (tmp_path / "c.md").read_text()
    assert main(["qa", str(out), "--max-duration", "31"]) == 0


@requires_ffmpeg
@requires_playwright
def test_cli_html_before_after_end_to_end(sample_dir, tmp_path):
    """Real Playwright capture of the sample HTML + FFmpeg render, with tone narration for speed."""
    out = tmp_path / "e2e.mp4"
    rc = main(["demo", "--before-html", str(sample_dir / "before.html"), "--after-html", str(sample_dir / "after.html"),
               "--diff", str(sample_dir / "sample.diff"), "--title", "Dashboard redesign", "--pr-number", "482",
               "--callout", "#kpi-p95=p95 -62%", "--wait-for", "body[data-ready='true']", "--mode", "split",
               "--no-tts", "--output", str(out), "--keyframes-dir", str(tmp_path), "--workers", "4", "-q"])
    assert rc == 0
    assert (tmp_path / "frame_01.png").exists() and (tmp_path / "frame_02.png").exists()
