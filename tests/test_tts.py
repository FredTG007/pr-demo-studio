import os

import numpy as np
import pytest
import soundfile as sf

from pr_demo_studio import SAMPLE_RATE
from pr_demo_studio.tts import (Clip, ToneVoice, build_narration_track, lang_code_for, loudnorm_two_pass,
                                measure_loudness, trim_silence)
from pr_demo_studio.utils import StudioError

from conftest import requires_ffmpeg


def test_trim_silence_removes_padding():
    sr = 24000
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)
    x = np.concatenate([np.zeros(sr), tone, np.zeros(2 * sr)]).astype(np.float32)
    y = trim_silence(x, sr, pad=0.04)
    assert abs(len(y) / sr - 1.08) < 0.03
    assert trim_silence(np.zeros(1000, np.float32), sr).size == 0


def test_tone_voice_deterministic_and_scaled_by_words():
    v = ToneVoice()
    a, b = v.synthesize("one two three"), v.synthesize("one two three")
    assert np.array_equal(a, b)
    assert len(v.synthesize("one two three four five six")) > 1.9 * len(a)


def test_lang_codes():
    assert lang_code_for("bm_george") == "b" and lang_code_for("am_michael") == "a"
    with pytest.raises(StudioError):
        lang_code_for("xx_unknown")


def test_track_exact_length(tmp_path):
    clip = Clip("a", "x", np.ones(SAMPLE_RATE, np.float32) * 0.1)
    out = build_narration_track([clip, clip], [0.5, 9.5], 10.0, tmp_path / "t.wav", [("whoosh", 2.0)])
    data, sr = sf.read(out)
    assert sr == SAMPLE_RATE and data.shape == (10 * SAMPLE_RATE, 2)
    assert np.allclose(data[:, 0], data[:, 1])
    assert data[int(0.2 * sr), 0] == 0 and abs(data[int(1.0 * sr), 0] - 0.1) < 1e-6


@requires_ffmpeg
def test_loudnorm_hits_target(tmp_path):
    v = ToneVoice()
    clips = [Clip(str(i), t, v.synthesize(t)) for i, t in enumerate(["hello there world", "a second line of speech"])]
    raw = build_narration_track(clips, [0.3, 3.0], 6.0, tmp_path / "raw.wav")
    stats = loudnorm_two_pass(raw, tmp_path / "norm.wav")
    assert abs(stats["output_i"] + 16.0) <= 0.5
    assert stats["output_tp"] <= -1.0
    m = measure_loudness(tmp_path / "norm.wav")
    assert abs(float(m["input_i"]) + 16.0) <= 0.5
    info = sf.info(tmp_path / "norm.wav")
    assert info.samplerate == 48000 and info.channels == 2


def _kokoro_ready() -> bool:
    try:
        import kokoro  # noqa: F401
        from pr_demo_studio.tts import _kokoro_cached
        return _kokoro_cached()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _kokoro_ready() or os.environ.get("PR_DEMO_SKIP_KOKORO") == "1",
                    reason="Kokoro or cached weights unavailable")
@requires_ffmpeg
def test_kokoro_real_synthesis(tmp_path):
    from pr_demo_studio.tts import KokoroVoice

    v = KokoroVoice("am_michael", cache_dir=tmp_path)
    y = v.synthesize("Latency is down.")
    dur = len(y) / SAMPLE_RATE
    assert 0.5 < dur < 3.0
    # trimmed: speech energy right at both ends
    assert np.abs(y[: int(0.15 * SAMPLE_RATE)]).max() > 0.01
    assert list(tmp_path.glob("*.wav"))  # cached for the next render
    assert np.array_equal(v.synthesize("Latency is down."), y)
