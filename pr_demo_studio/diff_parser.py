"""Parse unified git diffs and PR metadata into a structured, categorized change summary.

The parser is deliberately tolerant: it counts real ``+``/``-`` lines inside hunks rather than
trusting hunk header counts, handles new/deleted/renamed/binary files, ``diff --git`` and plain
``---/+++`` diffs, and ``\\ No newline at end of file`` markers.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

from .utils import StudioError

CATEGORIES = ("ui", "api", "backend", "tests", "config", "deps", "docs", "other")
CATEGORY_LABELS = {
    "ui": "UI / CSS", "api": "API", "backend": "Backend", "tests": "Tests", "config": "Config",
    "deps": "Dependencies", "docs": "Docs", "other": "Other",
}

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_GIT_HEADER_RE = re.compile(r'^diff --git "?a/(.+?)"? "?b/(.+?)"?$')

_UI_EXT = {".tsx", ".jsx", ".vue", ".svelte", ".html", ".htm", ".css", ".scss", ".sass", ".less",
           ".styl", ".astro", ".svg"}
_CODE_EXT = {".py", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs", ".c", ".cc", ".cpp", ".h",
             ".hpp", ".swift", ".scala", ".ex", ".exs", ".ts", ".js", ".mjs", ".cjs", ".sql"}
_DEPS_NAMES = {"package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "requirements.txt",
               "poetry.lock", "pipfile", "pipfile.lock", "go.mod", "go.sum", "cargo.toml", "cargo.lock",
               "gemfile", "gemfile.lock", "uv.lock", "composer.json", "composer.lock", "pyproject.toml"}
_CONFIG_EXT = {".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".properties", ".tf", ".hcl"}
_CONFIG_NAMES = {"dockerfile", "makefile", ".gitignore", ".editorconfig", "docker-compose.yml",
                 "tsconfig.json", ".eslintrc", ".eslintrc.json", ".prettierrc", "vite.config.ts",
                 "webpack.config.js", "babel.config.js", "jest.config.js", "setup.cfg", "tox.ini"}

_SYMBOL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_][\w]*)")),
    ("function", re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][\w$]*)")),
    ("component", re.compile(r"^\s*(?:export\s+)?(?:const|let)\s+([A-Z][\w$]*)\s*(?::[^=]+)?=\s*(?:React\.)?(?:memo\(|forwardRef\(|\(|async\s*\()")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let)\s+([a-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?\([^)]*\)\s*(?::[^=]+)?=>")),
    ("type", re.compile(r"^\s*(?:export\s+)?(?:interface|type)\s+([A-Z][\w]*)")),
    ("function", re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(")),
    ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")),
    ("selector", re.compile(r"^\s*([.#][A-Za-z_-][\w-]*(?:[\s>+~,.#:-][\w\s>+~,.#:()-]*)?)\s*\{\s*$")),
    ("variable", re.compile(r"^\s*(--[\w-]+)\s*:")),
]
_ROUTE_PATTERNS = [
    re.compile(r"@(?:\w+\.)?(get|post|put|patch|delete|route)\(\s*['\"]([^'\"]+)['\"]", re.I),
    re.compile(r"\b(?:app|router|server)\.(get|post|put|patch|delete)\(\s*['\"`]([^'\"`]+)['\"`]", re.I),
    re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\s+(/[\w/{}:.-]+)"),
]
_FEATURE_FLAG_RE = re.compile(r"(?:feature[_-]?flag|isEnabled|flags?\.)\(?\s*['\"]([\w.-]+)['\"]", re.I)
_SECRET_RE = re.compile(r"(api[_-]?key|secret|password|token|private[_-]?key)\s*[:=]\s*['\"][^'\"]{8,}", re.I)


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    section: str = ""
    additions: int = 0
    deletions: int = 0


@dataclass
class FileChange:
    path: str
    old_path: str | None = None
    status: str = "modified"  # added | deleted | modified | renamed | binary
    additions: int = 0
    deletions: int = 0
    binary: bool = False
    category: str = "other"
    language: str = ""
    hunks: list[Hunk] = field(default_factory=list)
    added_lines: list[str] = field(default_factory=list)
    removed_lines: list[str] = field(default_factory=list)
    symbols_added: list[str] = field(default_factory=list)
    symbols_removed: list[str] = field(default_factory=list)
    symbols_modified: list[str] = field(default_factory=list)
    symbol_kinds: dict[str, str] = field(default_factory=dict)

    @property
    def changes(self) -> int:
        return self.additions + self.deletions

    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name


@dataclass
class PRMeta:
    title: str = ""
    number: int | None = None
    repo: str = ""
    author: str = ""
    base: str = ""
    head: str = ""
    body: str = ""
    url: str = ""

    @property
    def ref(self) -> str:
        return f"#{self.number}" if self.number else ""


@dataclass
class Highlight:
    kind: str     # component | endpoint | symbol | style | test | config | flag
    text: str
    path: str = ""


@dataclass
class Risk:
    level: str    # low | medium | high
    text: str
    path: str = ""


@dataclass
class DiffSummary:
    files: list[FileChange]
    meta: PRMeta = field(default_factory=PRMeta)
    highlights: list[Highlight] = field(default_factory=list)
    risks: list[Risk] = field(default_factory=list)

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    @property
    def file_count(self) -> int:
        return len(self.files)

    def by_category(self) -> "OrderedDict[str, dict]":
        out: OrderedDict[str, dict] = OrderedDict()
        for cat in CATEGORIES:
            fs = [f for f in self.files if f.category == cat]
            if fs:
                out[cat] = {"label": CATEGORY_LABELS[cat], "files": len(fs),
                            "additions": sum(f.additions for f in fs),
                            "deletions": sum(f.deletions for f in fs)}
        return out

    @property
    def primary_category(self) -> str:
        cats = self.by_category()
        if not cats:
            return "other"
        ranked = sorted(cats.items(), key=lambda kv: (kv[0] in ("tests", "docs"),
                                                      -(kv[1]["additions"] + kv[1]["deletions"])))
        return ranked[0][0]

    @property
    def risk_level(self) -> str:
        levels = [r.level for r in self.risks]
        for lvl in ("high", "medium"):
            if lvl in levels:
                return lvl
        return "low"

    def top_files(self, n: int = 6) -> list[FileChange]:
        return sorted(self.files, key=lambda f: -f.changes)[:n]

    def to_dict(self) -> dict:
        return {
            "meta": asdict(self.meta),
            "stats": {"files": self.file_count, "additions": self.additions, "deletions": self.deletions,
                      "primary_category": self.primary_category, "risk_level": self.risk_level},
            "categories": self.by_category(),
            "files": [{"path": f.path, "old_path": f.old_path, "status": f.status, "category": f.category,
                       "additions": f.additions, "deletions": f.deletions, "language": f.language,
                       "symbols_added": f.symbols_added, "symbols_removed": f.symbols_removed,
                       "symbols_modified": f.symbols_modified} for f in self.files],
            "highlights": [asdict(h) for h in self.highlights],
            "risks": [asdict(r) for r in self.risks],
        }


# ------------------------------------------------------------------ categorization
def categorize(path: str) -> str:
    p = PurePosixPath(path.lower())
    name, suffix, parts = p.name, p.suffix, set(p.parts[:-1])
    stem = name.split(".")[0]
    if (parts & {"tests", "test", "__tests__", "spec", "e2e", "cypress"} or name.startswith("test_")
            or stem.endswith("_test") or ".test." in name or ".spec." in name or name == "conftest.py"):
        return "tests"
    if name in _DEPS_NAMES:
        return "deps"
    if suffix in {".md", ".rst", ".adoc", ".txt"} or parts & {"docs", "doc"}:
        return "docs"
    if (name in _CONFIG_NAMES or suffix in _CONFIG_EXT or ".github" in parts or parts & {"config", "configs", "deploy", "infra", "k8s", "helm"}
            and suffix not in _CODE_EXT):
        return "config"
    if suffix in _UI_EXT or parts & {"components", "pages", "views", "styles", "ui", "frontend", "web", "app"} and suffix in {".ts", ".js"}:
        return "ui"
    if (parts & {"api", "routes", "handlers", "controllers", "endpoints", "graphql", "rpc"}
            or suffix in {".proto", ".graphql", ".gql"} or "openapi" in name or "swagger" in name):
        return "api"
    if suffix in _CODE_EXT:
        return "backend"
    if suffix == ".json":
        return "config"
    return "other"


_LANG = {".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript/React", ".js": "JavaScript",
         ".jsx": "JavaScript/React", ".css": "CSS", ".scss": "SCSS", ".html": "HTML", ".go": "Go",
         ".rs": "Rust", ".java": "Java", ".rb": "Ruby", ".yaml": "YAML", ".yml": "YAML", ".json": "JSON",
         ".md": "Markdown", ".sql": "SQL", ".vue": "Vue", ".svelte": "Svelte", ".toml": "TOML"}


def language_of(path: str) -> str:
    return _LANG.get(PurePosixPath(path).suffix.lower(), "")


# ------------------------------------------------------------------ parsing
def _clean_path(raw: str) -> str | None:
    raw = raw.strip().split("\t")[0].strip('"')
    if raw == "/dev/null":
        return None
    if raw[:2] in ("a/", "b/"):
        raw = raw[2:]
    return raw


def _extract_symbols(lines: list[str], kinds: dict[str, str] | None = None) -> list[str]:
    found: list[str] = []
    for line in lines:
        for kind, pat in _SYMBOL_PATTERNS:
            m = pat.match(line)
            if m:
                sym = m.group(1).strip()
                if sym and sym not in found and len(sym) <= 60:
                    found.append(sym)
                    if kinds is not None:
                        kinds.setdefault(sym, kind)
                break
    return found


def parse_diff(text: str, meta: PRMeta | None = None) -> DiffSummary:
    """Parse unified diff text into a :class:`DiffSummary`."""
    files: list[FileChange] = []
    cur: FileChange | None = None
    hunk: Hunk | None = None
    lines = text.splitlines()
    i = 0

    def start(path: str, old: str | None = None) -> FileChange:
        fc = FileChange(path=path, old_path=old)
        files.append(fc)
        return fc

    while i < len(lines):
        line = lines[i]
        m = _GIT_HEADER_RE.match(line)
        if m:
            cur = start(m.group(2), m.group(1))
            hunk = None
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old_p, new_p = _clean_path(line[4:]), _clean_path(lines[i + 1][4:])
            if cur is None or hunk is not None:
                # plain unified diff without a ``diff --git`` header
                cur = start(new_p or old_p or "unknown", old_p)
            if old_p is None and new_p:
                cur.status, cur.path = "added", new_p
            elif new_p is None and old_p:
                cur.status, cur.path = "deleted", old_p
            elif new_p:
                cur.path = new_p
            hunk = None
            i += 2
            continue
        if cur is not None and hunk is None:
            if line.startswith("new file mode"):
                cur.status = "added"
            elif line.startswith("deleted file mode"):
                cur.status = "deleted"
            elif line.startswith("rename from "):
                cur.old_path, cur.status = line[len("rename from "):].strip(), "renamed"
            elif line.startswith("rename to "):
                cur.path, cur.status = line[len("rename to "):].strip(), "renamed"
            elif line.startswith("Binary files") or line.startswith("GIT binary patch"):
                cur.binary = True
                if cur.status == "modified":
                    cur.status = "binary"
        hm = _HUNK_RE.match(line)
        if hm and cur is not None:
            hunk = Hunk(int(hm.group(1)), int(hm.group(2) or 1), int(hm.group(3)), int(hm.group(4) or 1),
                        hm.group(5).strip())
            cur.hunks.append(hunk)
            i += 1
            continue
        if hunk is not None and cur is not None:
            if line.startswith("+"):
                cur.additions += 1
                hunk.additions += 1
                cur.added_lines.append(line[1:])
            elif line.startswith("-"):
                cur.deletions += 1
                hunk.deletions += 1
                cur.removed_lines.append(line[1:])
            elif line.startswith(" ") or line == "" or line.startswith("\\"):
                pass
            else:
                hunk = None  # garbage between files
                continue
        i += 1

    for fc in files:
        if fc.status == "modified" and fc.old_path and fc.old_path != fc.path:
            fc.status = "renamed"
        if fc.status != "renamed" and fc.old_path == fc.path:
            fc.old_path = None if fc.status != "renamed" else fc.old_path
        fc.category = categorize(fc.path)
        fc.language = language_of(fc.path)
        added = _extract_symbols(fc.added_lines, fc.symbol_kinds)
        removed = _extract_symbols(fc.removed_lines, fc.symbol_kinds)
        fc.symbols_modified = [s for s in added if s in removed]
        fc.symbols_added = [s for s in added if s not in removed]
        fc.symbols_removed = [s for s in removed if s not in added]
        if not fc.symbols_modified:
            sections = [h.section for h in fc.hunks if h.section]
            fc.symbols_modified = [s for s in _extract_symbols(sections) if s not in fc.symbols_added][:4]

    summary = DiffSummary(files=files, meta=meta or PRMeta())
    summary.highlights = extract_highlights(summary)
    summary.risks = extract_risks(summary)
    return summary


# ------------------------------------------------------------------ insight extraction
def extract_highlights(s: DiffSummary) -> list[Highlight]:
    out: list[Highlight] = []
    seen: set[str] = set()

    def add(kind: str, text: str, path: str = "") -> None:
        if text not in seen:
            seen.add(text)
            out.append(Highlight(kind, text, path))

    for f in s.files:
        if f.category == "ui":
            comps = [x for x in f.symbols_added if x[:1].isupper()
                     and f.symbol_kinds.get(x) in ("component", "function", "class")]
            for c in comps[:2]:
                add("component", f"New component {c}", f.path)
            if f.status == "deleted":
                add("component", f"Removed legacy {f.name}", f.path)
            styles = [x for x in f.symbols_added if x.startswith((".", "#", "--"))]
            if styles and f.language in ("CSS", "SCSS"):
                add("style", f"{len(styles)} new style rules in {f.name}", f.path)
        for line in f.added_lines:
            for pat in _ROUTE_PATTERNS:
                m = pat.search(line)
                if m:
                    method = m.group(1).upper()
                    method = "GET" if method == "ROUTE" else method
                    add("endpoint", f"{method} {m.group(2)}", f.path)
                    break
            fm = _FEATURE_FLAG_RE.search(line)
            if fm:
                add("flag", f"Feature flag `{fm.group(1)}`", f.path)
        if f.category in ("api", "backend"):
            public = [x for x in f.symbols_added + f.symbols_modified if not x.startswith("_")]
            for sym in public[:2]:
                add("symbol", f"{'Updated' if sym in f.symbols_modified else 'Added'} `{sym}`", f.path)
    tests = [f for f in s.files if f.category == "tests"]
    if tests:
        n_cases = sum(1 for f in tests for ln in f.added_lines
                      if re.match(r"\s*(def test_|it\(|test\(|describe\(|func Test)", ln))
        label = f"{n_cases} new test cases" if n_cases else f"{len(tests)} test files updated"
        add("test", f"{label} across {len(tests)} file{'s' if len(tests) != 1 else ''}")
    for f in s.files:
        if f.category == "config" and f.changes:
            add("config", f"Config tuned in {f.name}", f.path)
    return out


def extract_risks(s: DiffSummary) -> list[Risk]:
    risks: list[Risk] = []
    total = s.additions + s.deletions
    if total > 1000:
        risks.append(Risk("high", f"Very large change ({total} lines) - consider splitting"))
    elif total > 400:
        risks.append(Risk("medium", f"Large change ({total} lines)"))
    for f in s.files:
        low = f.path.lower()
        if "migration" in low or low.endswith(".sql"):
            risks.append(Risk("high", "Database migration included", f.path))
        if any(k in low for k in ("auth", "security", "permission", "crypto", "session")):
            risks.append(Risk("medium", "Touches auth/security-sensitive code", f.path))
        if f.category == "tests" and f.deletions > f.additions and f.deletions > 5:
            risks.append(Risk("medium", "Net removal of test code", f.path))
        if f.category == "deps":
            risks.append(Risk("low", "Dependency manifest changed", f.path))
        if f.status == "deleted" and f.category not in ("tests", "docs"):
            risks.append(Risk("low", f"Deletes {f.name}", f.path))
        if f.category == "config" and any(k in low for k in ("alert", "deploy", "ci", ".github", "k8s", "helm")):
            risks.append(Risk("low", f"Operational config change in {f.name}", f.path))
        for ln in f.added_lines:
            if _SECRET_RE.search(ln):
                risks.append(Risk("high", "Possible hard-coded secret added", f.path))
                break
        todo = sum(1 for ln in f.added_lines if re.search(r"\b(TODO|FIXME|HACK|XXX)\b", ln))
        if todo:
            risks.append(Risk("low", f"{todo} TODO/FIXME marker{'s' if todo > 1 else ''} added", f.path))
        dbg = sum(1 for ln in f.added_lines if re.search(r"\bconsole\.log\(|\bdebugger\b|\bpdb\.set_trace\(", ln))
        if dbg:
            risks.append(Risk("medium", "Debug statement left in code", f.path))
    code = [f for f in s.files if f.category in ("ui", "api", "backend") and f.additions > 20]
    if code and not any(f.category == "tests" for f in s.files):
        risks.append(Risk("medium", "Code changes without accompanying tests"))
    # de-duplicate by (level, text)
    uniq: dict[tuple[str, str], Risk] = {}
    for r in risks:
        uniq.setdefault((r.level, r.text), r)
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(uniq.values(), key=lambda r: order[r.level])


# ------------------------------------------------------------------ sources
def load_diff(path: str | Path, meta: PRMeta | None = None) -> DiffSummary:
    p = Path(path)
    if not p.exists():
        raise StudioError(f"Diff file not found: {p}")
    return parse_diff(p.read_text(encoding="utf-8", errors="replace"), meta)


def diff_from_git(rng: str, repo_dir: str | Path = ".", meta: PRMeta | None = None) -> DiffSummary:
    """Run ``git diff <base..head>`` in *repo_dir* and parse it; fills meta gaps from git."""
    if ".." not in rng:
        raise StudioError(f"--git-range must look like base..head (got {rng!r})")

    def git(*args: str) -> str:
        proc = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True)
        if proc.returncode != 0:
            raise StudioError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout

    text = git("diff", "--no-color", "-M", rng)
    meta = meta or PRMeta()
    base, _, head = rng.partition("...") if "..." in rng else rng.partition("..")
    meta.base, meta.head = meta.base or base, meta.head or head
    if not meta.title:
        meta.title = git("log", "-1", "--format=%s", head or "HEAD").strip()
    if not meta.author:
        meta.author = git("log", "-1", "--format=%an", head or "HEAD").strip()
    if not meta.repo:
        try:
            url = git("config", "--get", "remote.origin.url").strip()
            m = re.search(r"[:/]([\w.-]+/[\w.-]+?)(?:\.git)?$", url)
            meta.repo = m.group(1) if m else Path(repo_dir).resolve().name
        except StudioError:
            meta.repo = Path(repo_dir).resolve().name
    return parse_diff(text, meta)


def language_mix(s: DiffSummary) -> list[tuple[str, int]]:
    c: Counter[str] = Counter()
    for f in s.files:
        if f.language:
            c[f.language] += f.changes
    return c.most_common()
