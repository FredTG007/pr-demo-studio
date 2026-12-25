from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample_dashboard"

MULTI_DIFF = """\
diff --git a/src/components/Header.tsx b/src/components/Header.tsx
index 1111111..2222222 100644
--- a/src/components/Header.tsx
+++ b/src/components/Header.tsx
@@ -1,5 +1,7 @@ import React from "react";
 import React from "react";
-export function Header() {
-  return <h1>Old</h1>;
+export function Header({ title }: { title: string }) {
+  return <h1 className="title">{title}</h1>;
 }
+
+export const Badge = (props: { n: number }) => <span>{props.n}</span>;
diff --git a/api/routes/users.py b/api/routes/users.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/api/routes/users.py
@@ -0,0 +1,6 @@
+from fastapi import APIRouter
+router = APIRouter()
+
+@router.get("/users/{user_id}")
+def get_user(user_id: int):
+    return {"id": user_id}
diff --git a/tests/test_users.py b/tests/test_users.py
deleted file mode 100644
index 4444444..0000000
--- a/tests/test_users.py
+++ /dev/null
@@ -1,3 +0,0 @@
-def test_old():
-    assert True
-
diff --git a/config/app.yaml b/config/settings.yaml
similarity index 90%
rename from config/app.yaml
rename to config/settings.yaml
index 5555555..6666666 100644
--- a/config/app.yaml
+++ b/config/settings.yaml
@@ -1,2 +1,2 @@
-timeout: 30
+timeout: 45
 retries: 3
\\ No newline at end of file
diff --git a/assets/logo.png b/assets/logo.png
index 7777777..8888888 100644
Binary files a/assets/logo.png and b/assets/logo.png differ
"""


@pytest.fixture
def multi_diff() -> str:
    return MULTI_DIFF


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    return SAMPLE


def make_fake_shot(path: Path, color: tuple, label: str) -> Path:
    img = Image.new("RGB", (1920, 1080), color)
    d = ImageDraw.Draw(img)
    for x in range(0, 1920, 120):
        d.rectangle((x + 10, 200, x + 100, 900), fill=tuple(min(255, c + 40) for c in color))
    d.rectangle((300, 120, 700, 260), outline=(255, 255, 255), width=4)
    d.text((40, 40), label, fill=(255, 255, 255))
    img.save(path)
    return path


@pytest.fixture
def fake_shots(tmp_path) -> dict[str, Path]:
    return {"before": make_fake_shot(tmp_path / "before.png", (200, 200, 205), "BEFORE"),
            "after": make_fake_shot(tmp_path / "after.png", (12, 18, 32), "AFTER")}


def _playwright_ok() -> bool:
    from pr_demo_studio import capture

    return capture.playwright_available()


requires_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                     reason="ffmpeg/ffprobe not on PATH")
requires_playwright = pytest.mark.skipif(not _playwright_ok(), reason="Playwright not available")
