# pr-demo-studio 🎬

**Turn a pull request into a narrated, 1080p motion-graphics demo video, plus a ready-to-paste PR comment.**

Point it at a diff (or a `git` range) and, optionally, the before/after states of a web UI. It will:

1. parse the diff: stats, impact categories, key symbols and endpoints, risk notes
2. write a short engineering walkthrough script and a timed storyboard
3. capture 1920×1080 Playwright screenshots of the before and after states (with interaction steps and callout selectors)
4. narrate each chapter with local **Kokoro** TTS, trim the silence, and fit each chapter's length to the real speech
5. render a polished H.264 video with Pillow + FFmpeg: title card, BEFORE, an animated **wipe**, a **split-screen** with annotations, AFTER, and an outro, with a progress bar and chapter chips throughout
6. master the audio to **−16 LUFS / −1.5 dBTP** (two-pass `loudnorm`), then check the result with `ffprobe` and a loudness measurement
7. write `pr_comment.md`: summary, metrics, diff-stats table, chapter timestamps, callouts, review notes and checks

```
out/pr_demo_sample.mp4     1920x1080 · h264 yuv420p · 30 fps · AAC stereo 48 kHz · -16.0 LUFS · 28 s
```

| Wipe comparison (`docs/frame_01.png`) | Annotated AFTER state (`docs/frame_02.png`) |
|---|---|
| ![wipe](docs/frame_01.png) | ![after](docs/frame_02.png) |

---

## Install & quick start

### Prerequisites

Install the system dependencies (`ffmpeg` / `ffprobe` and `espeak-ng`, used by Kokoro TTS):

```bash
# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y ffmpeg espeak-ng

# macOS (Homebrew)
brew install ffmpeg espeak-ng
```

### Install

```bash
git clone https://github.com/FredTG007/pr-demo-studio.git
cd pr-demo-studio
pip install -e ".[tts,capture,dev]"
python -m playwright install chromium
```

### Run the sample demo

```bash
# Check the environment (ffmpeg/ffprobe, Playwright Chromium, Kokoro weights, fonts)
python -m pr_demo_studio doctor

# Render the sample dashboard demo: real Playwright capture + Kokoro narration
python -m pr_demo_studio demo \
    --spec examples/sample_dashboard/demo_spec.json \
    --voice bm_george \
    --output out/pr_demo_sample.mp4 \
    --comment-out out/pr_comment.md \
    --keyframes-dir out
```

If `playwright` is installed in a different Python environment than the current interpreter,
capture can automatically delegate to it (`$PR_DEMO_PLAYWRIGHT_PYTHON`, `/usr/bin/python3`, then `python3`)
via the dependency-free worker script `pr_demo_studio/_worker/capture_worker.py`. Both the `pr-demo-studio`
console script and `python -m pr_demo_studio` work identically.

## CLI

```bash
# (a) Diff / PR metadata only → a "change map" video (overview + key-changes chapters)
python -m pr_demo_studio demo --diff change.diff --title "Cache p95 aggregation" --pr-number 482 --repo acme/observatory
python -m pr_demo_studio demo --git-range main..feature --repo-dir ~/src/app -o demo.mp4

# (b) Before/after UI: local HTML (served on an ephemeral 127.0.0.1 port) or live URLs
python -m pr_demo_studio demo --diff change.diff \
    --before-html old/index.html --after-html new/index.html \
    --wait-for "#app" --callout "#kpi-p95=p95 -62%" --mode split

python -m pr_demo_studio demo --git-range main..HEAD \
    --before-url http://localhost:3000/dash --after-url http://localhost:3001/dash --mode wipe

# Full control with a JSON spec (actions, callouts, metrics, checks, narration overrides)
python -m pr_demo_studio demo --spec demo_spec.json --voice am_michael --mode both \
    --comment-out pr_comment.md --keyframes-dir frames/ --storyboard-out storyboard.json

# Utilities
python -m pr_demo_studio parse-diff change.diff [--json]
python -m pr_demo_studio qa pr_demo.mp4 --min-duration 15 --max-duration 30
```

| Option | Meaning |
|---|---|
| `--mode split\|wipe\|both` | comparison style (default `both`) |
| `--voice bm_george\|am_michael\|…` | Kokoro voice (language inferred from the prefix) |
| `--no-tts` | fast mode: a deterministic, speech-shaped tone track. The timing, mixing and loudness pipeline is the same; used by tests and CI |
| `--min-duration / --max-duration` | target length window (default 15–30 s). Padding is trimmed first; if needed, narration is re-voiced up to 1.15× |
| `--workers N` | parallel frame-render processes (default: CPU count, max 8) |
| `--work-dir DIR` | keep intermediates (screenshots, WAVs) for debugging. By default they go in a temp dir that is deleted afterwards |
| `--no-serve` | load local HTML through `file://` instead of the localhost server |

Exit codes: `0` success, `2` input/tool error, `3` the rendered file failed QA.

## Demo spec

```jsonc
{
  "title": "Redesign deployment observability dashboard", "repo": "acme/observatory", "pr_number": 482,
  "diff": "sample.diff",                       // relative to the spec file
  "viewport": {"width": 1920, "height": 1080},
  "before": {"html": "before.html", "wait_for": "body[data-ready='true']",
             "label": "Legacy deployments table", "display_url": "observatory.acme.dev/deployments",
             "banner": "Fourteen duplicate alerts bury the signal", "detail": "…"},
  "after":  {"url": "http://localhost:5173/overview",          // or "html"
             "actions": [{"click": "#range-24h"}, {"wait": 150}, {"screenshot": "range-24h"}],
             "banner": "p95 latency 412 ms → 158 ms"},
  "callouts": [{"selector": "#kpi-p95", "label": "p95 −62%", "state": "after"}],
  "metrics":  [{"label": "p95 latency", "before": "412 ms", "after": "158 ms", "delta": "−62%"}],
  "checks":   ["148 unit tests passed"],
  "narration": {"title": "…", "before": "…", "wipe": "…", "split": "…", "after": "…", "outro": "…"}
}
```

Supported actions: `click`, `hover`, `fill`+`value`, `type`+`value`, `press`, `select`+`value`,
`wait` (ms), `wait_for` (selector), `scroll` (y), `eval` (JS), and `screenshot` (saves an extra interaction frame).
Callout selectors are converted to bounding boxes during capture. The composer then draws glowing outlines and label tags around those elements in the wipe, split and AFTER chapters.
Any `narration` key you leave out is generated from the diff and spec.

## Architecture

```
                 ┌──────────────┐
 diff / git ───► │ diff_parser  │──► DiffSummary (files, +/-, categories, symbols, endpoints, risks)
                 └──────┬───────┘
 spec / flags ───► spec │
                 ┌──────▼───────┐
                 │  script_gen  │──► Storyboard (chapters, narrator lines, badges, est. timings)
                 └──┬────────┬──┘
        ┌───────────▼─┐   ┌──▼──────────┐
        │   capture   │   │     tts     │  Kokoro per chapter → trim → 48 kHz clips
        │ Playwright  │   │ (or --no-tts│  assign_timings(): chapter = lead + speech + tail
        │ in-proc/sub │   │  tone voice)│  mix + SFX → loudnorm 2-pass (−16 LUFS, −1.5 dBTP)
        └──────┬──────┘   └──────┬──────┘
               └───────┬─────────┘
                ┌──────▼───────┐
                │   composer   │  Pillow frames (fork pool) ─raw RGB─► ffmpeg libx264 + AAC
                └──────┬───────┘
          ┌────────────┼────────────┐
     ┌────▼────┐  ┌────▼─────┐ ┌────▼─────┐
     │   qa    │  │ markdown │ │keyframes │
     │ ffprobe │  │pr_comment│ │ PNGs     │
     │loudnorm │  └──────────┘ └──────────┘
     └─────────┘
```

| Module | Responsibility |
|---|---|
| `diff_parser.py` | Tolerant unified-diff parser (git headers, plain `---/+++`, new/deleted/renamed/binary files, `\ No newline`). Categorizes each file as UI/API/backend/tests/config/deps/docs, extracts symbols (Python/TS/Go/Rust/CSS), routes and feature flags, and flags risks (migrations, secrets, auth, debug statements, untested code). |
| `script_gen.py` | Chapter plan per mode, narrator lines, TTS normalization (`p95 → P95`, `412 ms → milliseconds`, `−62% → minus 62 percent`), frame-aligned timings that follow the real narration length. |
| `capture.py` | Playwright backend discovery, a throwaway localhost server, interaction actions, callout bounding boxes, and frozen CSS animations so screenshots are deterministic. |
| `tts.py` | Cached Kokoro synthesis, silence trimming, voice chain, timeline mix and SFX, two-pass `loudnorm` with verification and a corrective gain if needed. |
| `composer.py` | 2× supersampled vector art, easing, crossfades, a camera push toward the callouts, the wipe with a glowing divider and handle, a split screen with metric cards, a progress bar and chapter chips. Encodes H.264 High at CRF 18, BT.709, faststart. |
| `markdown.py` | GitHub PR comment. |
| `qa.py` | Delivery checks: h264 · 1920×1080 · yuv420p · 30 fps · AAC · stereo · 48 kHz · duration · −16 ±0.5 LUFS · true peak. |
| `pipeline.py` | Runs the whole flow and cleans up the temp work dir. |

## GitHub Actions

```yaml
name: PR demo video
on:
  pull_request:
    types: [opened, synchronize]
jobs:
  demo:
    runs-on: ubuntu-latest
    permissions: { contents: read, pull-requests: write }
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: sudo apt-get update && sudo apt-get install -y ffmpeg espeak-ng
      - run: pip install -e ".[tts,capture]" && python -m playwright install --with-deps chromium
      - name: Start before/after previews
        run: ./scripts/start-previews.sh   # e.g. base branch on :3000, PR head on :3001
      - name: Render demo
        run: |
          python -m pr_demo_studio demo \
            --git-range origin/${{ github.base_ref }}..HEAD \
            --title "${{ github.event.pull_request.title }}" \
            --pr-number ${{ github.event.pull_request.number }} --repo ${{ github.repository }} \
            --before-url http://localhost:3000 --after-url http://localhost:3001 --wait-for "#app" \
            --output out/pr_demo.mp4 --comment-out out/pr_comment.md --keyframes-dir out
      - uses: actions/upload-artifact@v4
        with: { name: pr-demo, path: out/ }
      - name: Comment on PR
        run: gh pr comment ${{ github.event.pull_request.number }} --body-file out/pr_comment.md
        env: { GH_TOKEN: "${{ github.token }}" }
```

GitHub only plays a video inline after it is uploaded as an asset. Drag the MP4 into the comment (the
placeholder marks where it goes), or pass a hosted URL with `"video_url"` in the spec.

## Sample PR comment output

Excerpt of a generated `pr_comment.md`:

> ## 🎬 PR Demo — #482 Redesign deployment observability dashboard
> **acme/observatory** · ⏱ 28s walkthrough · 🟢 risk: **low**
>
> | Metric | Before | After | Δ |
> |---|---:|---:|---:|
> | p95 latency | 412 ms | **158 ms** | −62% |
> | Active alerts | 14 | **2** | −86% |
>
> **12 files changed** · `+236` / `-47`
>
> | ⏱ | Chapter | Narration |
> |---|---|---|
> | `0:00` | **Redesign deployment observability dashboard** | Meet the redesigned deployment dashboard. |
> | `0:04` | **Legacy deployments table** | Before: fourteen duplicate alerts bury the real signal. |
> | `0:08` | **Before → After** | Now, sweep across to the new command view. |

## Tests

```bash
python -m pytest -v                       # 62 tests, about 2 min
PR_DEMO_SKIP_KOKORO=1 python -m pytest    # skip the real Kokoro model-load test
```

The suite covers diff parsing (multi-file, statuses, categorization, symbols, risks, `git` ranges, edge cases),
storyboard and timing generation, the PR comment, real Playwright capture of the sample HTML into 1920×1080 PNGs
(including bounding boxes and interaction frames), every chapter renderer, and FFmpeg composition followed by
`ffprobe` and loudness verification of rendered MP4s. It also runs end-to-end CLI renders and real Kokoro synthesis.

## Notes

- Fonts: Fira Sans (Black/Bold/…) and IBM Plex Mono, falling back to DejaVu, then Pillow's default. Override with
  `PR_DEMO_FONT_<ROLE>=/path.ttf` (roles: `black bold semibold medium regular mono mono_bold`).
- The Kokoro cache lives in `~/.cache/pr-demo-studio/tts`, so re-renders only synthesize lines that changed. Offline
  mode (`HF_HUB_OFFLINE=1`) turns on automatically when the weights are already cached.
- Rendering takes about 25 s on 8 cores for a 30 s video. Kokoro takes about 1–3 min the first time on CPU, and is instant once cached.

## License

MIT — see [LICENSE](LICENSE).
