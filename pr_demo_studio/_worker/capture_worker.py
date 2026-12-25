"""Standalone Playwright capture worker.

Deliberately dependency-free (stdlib + playwright only) so it can be executed by *any* Python
interpreter that has Playwright installed, e.g.::

    /usr/bin/python3 capture_worker.py job.json result.json

Job schema::

    {"viewport": [1920, 1080], "device_scale_factor": 1, "timeout_ms": 30000,
     "executable_path": null,
     "targets": [{"name": "before", "url": "http://127.0.0.1:8000/before.html",
                  "out": "/tmp/x/before.png", "wait_for": "#app", "full_page": false,
                  "actions": [{"click": "#btn"}, {"wait": 300}, {"screenshot": "hover"}],
                  "selectors": ["#kpi-p95"]}]}

Result: ``{"ok": true, "targets": [{"name", "out", "frames": [{"name", "path"}], "boxes": {sel: [x,y,w,h]}}]}``
"""

from __future__ import annotations

import json
import os
import sys
import time

FREEZE_CSS = """
*, *::before, *::after { transition-duration: 0s !important; transition-delay: 0s !important;
  animation-duration: 0s !important; animation-delay: 0s !important; caret-color: transparent !important; }
html { scroll-behavior: auto !important; }
"""


def _apply_action(page, action: dict, target: dict, frames: list, timeout: int) -> None:
    if "click" in action:
        page.click(action["click"], timeout=timeout)
    elif "hover" in action:
        page.hover(action["hover"], timeout=timeout)
    elif "fill" in action:
        page.fill(action["fill"], str(action.get("value", "")), timeout=timeout)
    elif "type" in action:
        page.type(action["type"], str(action.get("value", "")), timeout=timeout)
    elif "press" in action:
        page.keyboard.press(action["press"])
    elif "select" in action:
        page.select_option(action["select"], str(action.get("value", "")), timeout=timeout)
    elif "wait_for" in action:
        page.wait_for_selector(action["wait_for"], timeout=timeout, state=action.get("state", "visible"))
    elif "wait" in action:
        page.wait_for_timeout(float(action["wait"]))
    elif "scroll" in action:
        page.evaluate("(y) => window.scrollTo(0, y)", int(action["scroll"]))
    elif "eval" in action or "js" in action:
        page.evaluate(action.get("eval") or action.get("js"))
    elif "screenshot" in action:
        name = str(action["screenshot"])
        base, ext = os.path.splitext(target["out"])
        path = f"{base}__{name}{ext or '.png'}"
        page.screenshot(path=path, full_page=False)
        frames.append({"name": name, "path": path})
    else:
        raise ValueError(f"Unknown action: {action}")


def _boxes(page, selectors: list) -> dict:
    out = {}
    for sel in selectors:
        try:
            el = page.query_selector(sel)
            box = el.bounding_box() if el else None
        except Exception:  # noqa: BLE001 - invalid selector etc.
            box = None
        if box:
            out[sel] = [round(box["x"], 2), round(box["y"], 2), round(box["width"], 2), round(box["height"], 2)]
    return out


def run_job(job: dict) -> dict:
    from playwright.sync_api import sync_playwright

    vw, vh = job.get("viewport", [1920, 1080])
    timeout = int(job.get("timeout_ms", 30000))
    results = []
    with sync_playwright() as p:
        launch_kw = {"args": ["--hide-scrollbars", "--force-color-profile=srgb", "--font-render-hinting=none"]}
        exe = job.get("executable_path")
        try:
            browser = p.chromium.launch(executable_path=exe, **launch_kw) if exe else p.chromium.launch(**launch_kw)
        except Exception as first_err:  # noqa: BLE001 - fall back to a system Chrome
            for cand in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
                if os.path.exists(cand):
                    browser = p.chromium.launch(executable_path=cand, **launch_kw)
                    break
            else:
                raise first_err
        try:
            for target in job["targets"]:
                t0 = time.time()
                ctx = browser.new_context(viewport={"width": vw, "height": vh},
                                          device_scale_factor=job.get("device_scale_factor", 1),
                                          color_scheme=target.get("color_scheme", "dark"),
                                          reduced_motion="reduce")
                page = ctx.new_page()
                page.set_default_timeout(timeout)
                page.goto(target["url"], wait_until="networkidle", timeout=timeout)
                if target.get("freeze", True):
                    page.add_style_tag(content=FREEZE_CSS)
                if target.get("wait_for"):
                    page.wait_for_selector(target["wait_for"], timeout=timeout)
                page.evaluate("document.fonts && document.fonts.ready")
                frames: list = []
                for action in target.get("actions", []):
                    _apply_action(page, action, target, frames, timeout)
                page.wait_for_timeout(int(target.get("settle_ms", 120)))
                if not any("hover" in a for a in target.get("actions", [])):
                    page.mouse.move(vw - 2, vh - 2)  # park the cursor away from hover states
                boxes = _boxes(page, target.get("selectors", []))
                page.screenshot(path=target["out"], full_page=bool(target.get("full_page")))
                results.append({"name": target["name"], "out": target["out"], "frames": frames,
                                "boxes": boxes, "title": page.title(), "seconds": round(time.time() - t0, 3)})
                ctx.close()
        finally:
            browser.close()
    return {"ok": True, "targets": results}


def main(argv: list) -> int:
    if len(argv) != 3:
        print("usage: capture_worker.py job.json result.json", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    try:
        result = run_job(job)
    except Exception as exc:  # noqa: BLE001 - report any failure as JSON
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    with open(argv[2], "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
