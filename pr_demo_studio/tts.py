"""Narration: local Kokoro TTS per chapter, silence trimming, exact durations, -16 LUFS mastering.

* :class:`KokoroVoice` synthesizes with ``kokoro.KPipeline`` (24 kHz), fully offline once the
  ``hexgrad/Kokoro-82M`` weights are cached, with a per-utterance WAV cache so re-renders are instant.
* :class:`ToneVoice` is a deterministic, speech-shaped synthetic stand-in for fast tests (``--no-tts``).
* :func:`build_narration_track` lays clips onto a 48 kHz stereo timeline (plus subtle transition SFX).
* :func:`loudnorm_two_pass` masters the track to -16 LUFS integrated / -1.5 dBTP with FFmpeg's
  two-pass ``loudnorm`` (linear mode), then verifies and applies a tiny corrective gain if needed.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from . import SAMPLE_RATE, TARGET_LUFS, TRUE_PEAK
from .utils import StudioError, run_ffmpeg, sha1_of

KOKORO_SR = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"
VOICES = {"bm_george": "British male (warm)", "am_michael": "American male (clear)",
          "bf_emma": "British female", "af_heart": "American female", "am_fenrir": "American male (deep)"}
# Gentle broadcast chain applied to each clip: rumble cut, light compression for an even level.
VOICE_CHAIN = ("highpass=f=70:poles=2,equalizer=f=3200:t=q:w=1.0:g=1.5,"
               "acompressor=threshold=-24dB:ratio=2.5:attack=8:release=180:knee=4:makeup=2")


@dataclass
class Clip:
    chapter_id: str
    text: str
    samples: np.ndarray          # mono float32 @ 48 kHz, trimmed
    sample_rate: int = SAMPLE_RATE

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


# ------------------------------------------------------------------ DSP helpers
def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -42.0, pad: float = 0.04) -> np.ndarray:
    """Trim leading/trailing silence relative to the clip's peak envelope, keeping a short pad."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = max(1, int(0.015 * sr))
    if x.size <= win:
        return x
    env = np.sqrt(np.convolve(x * x, np.ones(win, dtype=np.float32) / win, mode="same"))
    peak = float(env.max())
    if peak <= 1e-7:
        return x[:0]
    idx = np.nonzero(env > peak * 10 ** (threshold_db / 20))[0]
    p = int(pad * sr)
    y = x[max(0, idx[0] - p): min(x.size, idx[-1] + p)].copy()
    fade = min(int(0.012 * sr), y.size // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


def to_48k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return x.astype(np.float32)
    g = np.gcd(sr, SAMPLE_RATE)
    return resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)


def _master_clip(x: np.ndarray, sr: int, work: Path) -> np.ndarray:
    """Run the voice chain through FFmpeg and level the clip to a consistent speech RMS."""
    src, dst = work.with_suffix(".src.wav"), work.with_suffix(".dst.wav")
    sf.write(src, x, sr, subtype="FLOAT")
    try:
        run_ffmpeg(["-y", "-i", str(src), "-af", VOICE_CHAIN, "-c:a", "pcm_f32le", str(dst)])
        y, _ = sf.read(dst, dtype="float32")
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
    frame = int(0.05 * sr)
    if y.size >= frame:
        rms = np.sqrt(np.mean(y[: y.size // frame * frame].reshape(-1, frame) ** 2, axis=1))
        active = rms[rms > rms.max() * 0.12]
        level = float(np.sqrt(np.mean(active ** 2))) if active.size else 0.0
        if level > 0:
            y = y * np.float32(10 ** (-20 / 20) / level)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.9:
        y = y * np.float32(0.9 / peak)
    return y.astype(np.float32)


# ------------------------------------------------------------------ voices
def lang_code_for(voice: str) -> str:
    code = voice[:1].lower()
    if code not in "abefhijpz":
        raise StudioError(f"Cannot infer Kokoro language code for voice {voice!r}")
    return code


def _kokoro_cached() -> bool:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return any(root.glob("models--hexgrad--Kokoro-82M/snapshots/*/kokoro-v1_0.pth")) or \
        any(root.glob("models--hexgrad--Kokoro-82M/snapshots/*/voices/*.pt"))


class KokoroVoice:
    """Kokoro-82M narrator with an on-disk cache of trimmed, mastered 48 kHz clips."""

    engine = "kokoro"

    def __init__(self, voice: str = "bm_george", speed: float = 1.0, cache_dir: str | Path | None = None):
        self.voice = voice
        self.speed = speed
        self.cache_dir = Path(cache_dir or Path.home() / ".cache" / "pr-demo-studio" / "tts")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            if _kokoro_cached():
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            warnings.filterwarnings("ignore")
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise StudioError("kokoro is not installed in this interpreter; use --no-tts for a "
                                  "synthetic narration track") from exc
            self._pipe = KPipeline(lang_code=lang_code_for(self.voice), repo_id=KOKORO_REPO)
        return self._pipe

    def synthesize(self, text: str) -> np.ndarray:
        key = sha1_of("v2", KOKORO_REPO, self.voice, round(self.speed, 3), text, VOICE_CHAIN)
        cached = self.cache_dir / f"{key}.wav"
        if cached.exists():
            y, _ = sf.read(cached, dtype="float32")
            return y
        chunks = []
        for _, _, audio in self._pipeline()(text, voice=self.voice, speed=self.speed):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(arr.astype(np.float32))
            chunks.append(np.zeros(int(0.12 * KOKORO_SR), np.float32))
        if not chunks:
            raise StudioError(f"Kokoro returned no audio for {text[:60]!r}")
        raw = trim_silence(np.concatenate(chunks[:-1]), KOKORO_SR)
        y = _master_clip(to_48k(raw, KOKORO_SR), SAMPLE_RATE, cached)
        y = trim_silence(y, SAMPLE_RATE, threshold_db=-45, pad=0.03)
        tmp = cached.with_suffix(".tmp.wav")
        sf.write(tmp, y, SAMPLE_RATE, subtype="FLOAT")
        tmp.replace(cached)
        return y


class ToneVoice:
    """Deterministic speech-shaped synthetic 'voice' (harmonic buzz with syllable envelopes).

    Used by ``--no-tts`` and the test-suite: it exercises the exact same timing, mixing and
    loudness pipeline as real narration, in milliseconds, with no model download.
    """

    engine = "tone"

    def __init__(self, words_per_second: float = 2.7, **_):
        self.wps = words_per_second

    def synthesize(self, text: str) -> np.ndarray:
        words = max(1, len(re.findall(r"[\w']+", text)))
        dur = words / self.wps
        sr = SAMPLE_RATE
        n = int(dur * sr)
        t = np.arange(n) / sr
        seed = int(sha1_of(text)[:8], 16)
        rng = np.random.default_rng(seed)
        f0 = 118 + 14 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        voice = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 9))
        syll = 0.5 - 0.5 * np.cos(2 * np.pi * 4.2 * t)                       # ~4 syllables/sec
        word_gate = (np.sin(2 * np.pi * (self.wps / 2) * t + 0.3) > -0.85).astype(np.float32)
        y = (voice * syll * word_gate).astype(np.float32)
        y *= np.float32(0.1 / max(1e-6, float(np.sqrt(np.mean(y ** 2)))))
        fade = min(int(0.02 * sr), n // 2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            y[:fade] *= ramp
            y[-fade:] *= ramp[::-1]
        return y


def make_voice(voice: str = "bm_george", *, no_tts: bool = False, speed: float = 1.0,
               cache_dir: str | Path | None = None):
    if no_tts:
        return ToneVoice()
    return KokoroVoice(voice=voice, speed=speed, cache_dir=cache_dir)


def synthesize_chapters(chapters, voice_engine) -> list[Clip]:
    """Synthesize one trimmed clip per chapter. ``chapters`` items need ``id`` and ``narration``."""
    from .script_gen import speakable

    clips = []
    for ch in chapters:
        text = speakable(ch.narration)
        clips.append(Clip(ch.id, text, voice_engine.synthesize(text)))
    return clips


# ------------------------------------------------------------------ SFX + mixing
def whoosh(duration: float = 0.7, seed: int = 7) -> np.ndarray:
    sr = SAMPLE_RATE
    n = int(duration * sr)
    noise = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)
    # sweep the band upward by crossfading two band-passed copies
    lo = sosfilt(butter(2, [300, 1400], btype="band", fs=sr, output="sos"), noise)
    hi = sosfilt(butter(2, [1400, 5000], btype="band", fs=sr, output="sos"), noise)
    y = (1 - t) * lo + t * hi
    env = np.sin(np.pi * t) ** 2
    y = (y * env).astype(np.float32)
    return y * np.float32(0.05 / max(1e-6, float(np.abs(y).max())))


def chime(duration: float = 0.9) -> np.ndarray:
    sr = SAMPLE_RATE
    t = np.arange(int(duration * sr)) / sr
    y = (np.sin(2 * np.pi * 660 * t) + 0.5 * np.sin(2 * np.pi * 990 * t) + 0.25 * np.sin(2 * np.pi * 1320 * t))
    y *= np.exp(-t * 5.5) * np.minimum(1, t / 0.01)
    return (y * 0.035 / np.abs(y).max()).astype(np.float32)


def build_narration_track(clips: list[Clip], starts: list[float], total: float, out_wav: str | Path,
                          sfx: list[tuple[str, float]] | None = None) -> Path:
    """Mix clips at absolute ``starts`` (seconds) into a stereo 48 kHz float WAV of exactly ``total`` s."""
    n = int(round(total * SAMPLE_RATE))
    mono = np.zeros(n, dtype=np.float32)
    for clip, st in zip(clips, starts):
        i = int(round(st * SAMPLE_RATE))
        seg = clip.samples[: max(0, n - i)]
        mono[i: i + seg.size] += seg
    for kind, at in sfx or []:
        s = whoosh() if kind == "whoosh" else chime()
        i = max(0, int(round(at * SAMPLE_RATE)))
        seg = s[: max(0, n - i)]
        mono[i: i + seg.size] += seg
    stereo = np.stack([mono, mono], axis=1)
    out = Path(out_wav)
    sf.write(out, stereo, SAMPLE_RATE, subtype="FLOAT")
    return out


# ------------------------------------------------------------------ loudness
def _parse_loudnorm_json(stderr: str) -> dict:
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.S)
    if not m:
        raise StudioError("Could not parse loudnorm measurement output")
    return json.loads(m.group(0))


def measure_loudness(path: str | Path, target: float = TARGET_LUFS, tp: float = TRUE_PEAK) -> dict:
    """Return FFmpeg loudnorm measurement (input_i, input_tp, input_lra, input_thresh, ...)."""
    proc = run_ffmpeg(["-i", str(path), "-vn", "-af", f"loudnorm=I={target}:TP={tp}:LRA=11:print_format=json",
                       "-f", "null", "-"])
    return _parse_loudnorm_json(proc.stderr.decode("utf-8", "replace"))


def loudnorm_two_pass(src: str | Path, dst: str | Path, target: float = TARGET_LUFS, tp: float = TRUE_PEAK,
                      lra: float = 11.0) -> dict:
    """Two-pass EBU R128 normalization to ``target`` LUFS with a ``tp`` dBTP ceiling (48 kHz stereo)."""
    m = measure_loudness(src, target, tp)
    if float(m["input_i"]) == float("-inf") or m["input_i"] in ("-inf", "inf"):
        raise StudioError("Narration track is silent; cannot normalize loudness")
    af = (f"loudnorm=I={target}:TP={tp}:LRA={lra}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
          f"linear=true:print_format=json,aresample={SAMPLE_RATE}")
    dst = Path(dst)
    stage = dst.with_suffix(".stage.wav")
    proc = run_ffmpeg(["-y", "-i", str(src), "-af", af, "-ac", "2", "-ar", str(SAMPLE_RATE),
                       "-c:a", "pcm_f32le", str(stage)])
    second = _parse_loudnorm_json(proc.stderr.decode("utf-8", "replace"))
    check = measure_loudness(stage, target, tp)
    err = target - float(check["input_i"])
    if abs(err) > 0.2:
        # loudnorm fell back to dynamic mode or landed slightly off: nudge with a clean gain + limiter.
        limit = 10 ** ((tp - 0.3) / 20)
        run_ffmpeg(["-y", "-i", str(stage), "-af",
                    f"volume={err:.3f}dB,alimiter=limit={limit:.4f}:level=disabled:attack=5:release=50,"
                    f"aresample={SAMPLE_RATE}", "-c:a", "pcm_f32le", str(dst)])
        stage.unlink(missing_ok=True)
    else:
        stage.replace(dst)
    final = measure_loudness(dst, target, tp)
    return {"first_pass": m, "second_pass": second, "output_i": float(final["input_i"]),
            "output_tp": float(final["input_tp"]), "output_lra": float(final["input_lra"]),
            "normalization_type": second.get("normalization_type", "")}
