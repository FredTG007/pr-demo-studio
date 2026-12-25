import pytest
from PIL import Image

from pr_demo_studio import capture
from pr_demo_studio.spec import load_spec
from pr_demo_studio.utils import StudioError

from conftest import requires_playwright


@requires_playwright
def test_capture_sample_before_after(sample_dir, tmp_path):
    spec = load_spec(sample_dir / "demo_spec.json")
    shots = capture.capture_states(spec, tmp_path)
    assert set(shots) == {"before", "after"}
    for shot in shots.values():
        with Image.open(shot.path) as im:
            assert im.size == (1920, 1080)
            # real content, not a blank page
            colors = im.convert("RGB").resize((64, 36)).getcolors(64 * 36)
            assert colors is None or len(colors) > 50
    # callout selectors resolved to bounding boxes in CSS px
    boxes = {c.selector: c.box for c in spec.callouts}
    assert all(b is not None for b in boxes.values())
    x, y, w, h = boxes["#kpi-p95"]
    assert 0 < x < 1920 and 0 < y < 1080 and w > 100 and h > 50
    # the after state is dark mode, the legacy before state is light
    def mean(p):
        with Image.open(p) as im:
            g = im.convert("L").resize((32, 18))
            return sum(g.getdata()) / (32 * 18)
    assert mean(shots["after"].path) < 60 < mean(shots["before"].path)
    # interaction frame from the {"screenshot": ...} action
    assert shots["after"].frames and shots["after"].frames[0]["name"] == "range-24h"


@requires_playwright
def test_capture_file_url_with_actions(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<html><body style='margin:0;background:#123'><button id=b onclick=\"document.body.style.background='#f00';"
                    "document.title='clicked'\">go</button><div id=box style='width:200px;height:100px'></div></body></html>")
    shot = capture.capture_url(page.as_uri(), tmp_path / "shot.png", viewport=(1920, 1080), wait_for="#b",
                               actions=[{"click": "#b"}, {"wait": 50}])
    assert shot.title == "clicked"
    with Image.open(shot.path) as im:
        assert im.size == (1920, 1080)
        assert im.convert("RGB").getpixel((1500, 900)) == (255, 0, 0)


def test_serve_directory(tmp_path):
    import urllib.request

    (tmp_path / "x.html").write_text("hello")
    with capture.serve_directory(tmp_path) as base:
        assert urllib.request.urlopen(f"{base}/x.html").read() == b"hello"


def test_capture_requires_source(tmp_path):
    from pr_demo_studio.spec import DemoSpec

    with pytest.raises(StudioError):
        capture.capture_states(DemoSpec(), tmp_path)


def test_backend_is_reported():
    assert capture.backend().split(":")[0] in {"inprocess", "subprocess", "none"}
