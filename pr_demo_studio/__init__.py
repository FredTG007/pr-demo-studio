"""pr-demo-studio: turn a pull request into a narrated, motion-graphics demo video.

Pipeline::

    diff / PR metadata ─┐                      ┌─> tts (Kokoro, -16 LUFS) ─┐
                        ├─> script_gen ────────┤                           ├─> composer (Pillow+FFmpeg) ─> MP4
    before/after UI ────┴─> capture (Playwright)┘                           │
                                                 markdown (PR comment) <────┘  qa (ffprobe + loudnorm)
"""

__version__ = "1.0.0"

WIDTH = 1920
HEIGHT = 1080
FPS = 30
SAMPLE_RATE = 48_000
TARGET_LUFS = -16.0
TRUE_PEAK = -1.5

__all__ = ["__version__", "WIDTH", "HEIGHT", "FPS", "SAMPLE_RATE", "TARGET_LUFS", "TRUE_PEAK"]
