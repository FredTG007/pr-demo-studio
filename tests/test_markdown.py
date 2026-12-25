from pr_demo_studio.diff_parser import PRMeta, load_diff, parse_diff
from pr_demo_studio.markdown import render_pr_comment
from pr_demo_studio.script_gen import assign_timings, build_storyboard
from pr_demo_studio.spec import DemoSpec, load_spec


def _sample(sample_dir):
    spec = load_spec(sample_dir / "demo_spec.json")
    s = load_diff(sample_dir / "sample.diff", PRMeta())
    sb = build_storyboard(s, spec)
    assign_timings(sb, [2.0, 4.0, 3.0, 5.0, 4.0, 3.0])
    return spec, s, sb


def test_comment_structure(sample_dir):
    spec, s, sb = _sample(sample_dir)
    md = render_pr_comment(s, sb, spec, video_name="pr_demo_sample.mp4")
    assert md.startswith("## 🎬 PR Demo — #482 Redesign deployment observability dashboard")
    assert "**acme/observatory**" in md
    assert "`pr_demo_sample.mp4`" in md and "Drag & drop" in md
    assert "**12 files changed** · `+236` / `-47`" in md
    assert "| UI / CSS | 6 | 137 | 43 |" in md
    assert "| Metric | Before | After | Δ |" in md and "| p95 latency | 412 ms | **158 ms** | −62% |" in md
    for ch in sb.chapters:
        assert f"| `{ch.timestamp}` | **{ch.title}** |" in md
    assert "🎯 **p95 −62%**" in md
    assert "- [x] 148 unit tests passed" in md
    assert "### Review notes" in md
    assert "🔀 | `web/src/pages/Deployments.tsx` → `web/src/pages/Overview.tsx`" in md


def test_comment_video_url_and_qa(sample_dir):
    spec, s, sb = _sample(sample_dir)
    qa = {"checks": [{"name": "resolution", "ok": True, "actual": "1920x1080", "expected": "1920x1080"}]}
    md = render_pr_comment(s, sb, spec, video_url="https://example.com/v.mp4", qa=qa)
    assert "https://example.com/v.mp4" in md and "Drag & drop" not in md
    assert "| resolution | ✅ 1920x1080 |" in md


def test_comment_escapes_pipes_and_minimal_input():
    s = parse_diff("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n", PRMeta(title="Fix a | b"))
    sb = build_storyboard(s, DemoSpec())
    md = render_pr_comment(s, sb)
    assert "Fix a \\| b" in md
    assert md.startswith("## 🎬 PR Demo — Fix a")
    assert md.endswith("</sub>\n")
