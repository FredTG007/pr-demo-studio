import subprocess
import shutil

import pytest

from pr_demo_studio.diff_parser import PRMeta, categorize, diff_from_git, load_diff, parse_diff
from pr_demo_studio.utils import StudioError


def test_multi_file_stats(multi_diff):
    s = parse_diff(multi_diff)
    assert s.file_count == 5
    by = {f.path: f for f in s.files}
    assert by["src/components/Header.tsx"].additions == 4
    assert by["src/components/Header.tsx"].deletions == 2
    assert by["api/routes/users.py"].additions == 6
    assert by["tests/test_users.py"].deletions == 3
    assert s.additions == 4 + 6 + 1
    assert s.deletions == 2 + 3 + 1


def test_statuses(multi_diff):
    by = {f.path: f for f in parse_diff(multi_diff).files}
    assert by["api/routes/users.py"].status == "added"
    assert by["tests/test_users.py"].status == "deleted"
    renamed = by["config/settings.yaml"]
    assert renamed.status == "renamed" and renamed.old_path == "config/app.yaml"
    assert by["assets/logo.png"].binary and by["assets/logo.png"].status == "binary"


def test_categorization(multi_diff):
    by = {f.path: f.category for f in parse_diff(multi_diff).files}
    assert by["src/components/Header.tsx"] == "ui"
    assert by["api/routes/users.py"] == "api"
    assert by["tests/test_users.py"] == "tests"
    assert by["config/settings.yaml"] == "config"


@pytest.mark.parametrize("path,cat", [
    ("web/src/styles/app.css", "ui"), ("src/Button.test.tsx", "tests"), ("pkg/server_test.go", "tests"),
    ("package.json", "deps"), ("poetry.lock", "deps"), ("README.md", "docs"),
    (".github/workflows/ci.yml", "config"), ("Dockerfile", "config"), ("services/billing.py", "backend"),
    ("proto/user.proto", "api"), ("web/__tests__/x.js", "tests"), ("schema.graphql", "api"),
])
def test_categorize_table(path, cat):
    assert categorize(path) == cat


def test_symbols_and_highlights(multi_diff):
    s = parse_diff(multi_diff)
    header = next(f for f in s.files if f.path.endswith("Header.tsx"))
    assert "Badge" in header.symbols_added
    assert "Header" in header.symbols_modified
    texts = [h.text for h in s.highlights]
    assert "GET /users/{user_id}" in texts
    assert any("Badge" in t for t in texts)


def test_risks_flag_removed_tests_and_untested_code():
    diff = "diff --git a/db/migrations/001.sql b/db/migrations/001.sql\nnew file mode 100644\n--- /dev/null\n" \
           "+++ b/db/migrations/001.sql\n@@ -0,0 +1,2 @@\n+ALTER TABLE users ADD COLUMN x int;\n" \
           "+-- TODO: backfill\n"
    diff += "diff --git a/app/auth.py b/app/auth.py\n--- a/app/auth.py\n+++ b/app/auth.py\n@@ -1 +1,2 @@\n" \
            " x = 1\n+API_KEY = 'sk_live_abcdefghijkl'\n"
    s = parse_diff(diff)
    texts = [r.text for r in s.risks]
    assert "Database migration included" in texts
    assert "Possible hard-coded secret added" in texts
    assert "Touches auth/security-sensitive code" in texts
    assert s.risk_level == "high"
    assert s.risks[0].level == "high"  # sorted by severity


def test_plain_unified_diff_without_git_header():
    diff = "--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n-def a():\n+def b():\n     pass\n"
    s = parse_diff(diff)
    assert s.file_count == 1 and s.files[0].path == "foo.py"
    assert (s.additions, s.deletions) == (1, 1)
    assert s.files[0].symbols_added == ["b"] and s.files[0].symbols_removed == ["a"]


def test_empty_and_garbage_input():
    assert parse_diff("").file_count == 0
    s = parse_diff("hello\nworld\n")
    assert s.file_count == 0 and s.risk_level == "low"
    assert s.primary_category == "other"


def test_hunk_section_headings(multi_diff):
    header = next(f for f in parse_diff(multi_diff).files if f.path.endswith("Header.tsx"))
    assert header.hunks[0].section == 'import React from "react";'
    assert header.hunks[0].old_start == 1 and header.hunks[0].new_len == 7


def test_sample_diff_totals(sample_dir):
    s = load_diff(sample_dir / "sample.diff", PRMeta(title="t", number=482))
    assert s.file_count == 12
    assert (s.additions, s.deletions) == (236, 47)
    assert s.primary_category == "ui"
    cats = s.by_category()
    assert cats["ui"]["files"] == 6 and cats["tests"]["files"] == 2
    statuses = {f.status for f in s.files}
    assert statuses == {"added", "modified", "deleted", "renamed"}
    assert any(h.kind == "endpoint" for h in s.highlights)
    d = s.to_dict()
    assert d["stats"]["files"] == 12 and d["meta"]["number"] == 482


def test_load_missing_diff_raises(tmp_path):
    with pytest.raises(StudioError):
        load_diff(tmp_path / "nope.diff")


@pytest.mark.skipif(not shutil.which("git"), reason="git not installed")
def test_diff_from_git_range(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "dev@example.com")
    git("config", "user.name", "Dev")
    (tmp_path / "app.py").write_text("def a():\n    return 1\n")
    git("add", ".")
    git("commit", "-qm", "init")
    git("checkout", "-qb", "feature")
    (tmp_path / "app.py").write_text("def a():\n    return 2\n\n\ndef b():\n    return 3\n")
    (tmp_path / "test_app.py").write_text("def test_b():\n    assert True\n")
    git("add", ".")
    git("commit", "-qm", "Add b() helper")
    s = diff_from_git("main..feature", tmp_path)
    assert s.file_count == 2
    assert s.meta.title == "Add b() helper" and s.meta.base == "main" and s.meta.head == "feature"
    assert s.meta.author == "Dev"
    with pytest.raises(StudioError):
        diff_from_git("main", tmp_path)
