"""Shared 24 kHz mono audio normalization policy for Yuzusoft 3-char TTS training & replay."""
from __future__ import annotations

import numpy as np

SR = 24000
LEAD_PAD = 0.12
TAIL_PAD = 0.25
TARGET_LUFS = -23.0
GAIN_MIN = -6.0
GAIN_MAX = 9.0
PEAK_MAX = 10.0 ** (-1.0 / 20.0)


def speech_bounds(wav: np.ndarray, hop: int = 240) -> tuple[int, int] | None:
    """First/last sample of audible speech: frames within 40 dB of active loud frames."""
    n = len(wav) // hop
    if n < 3:
        return None
    frames = wav[: n * hop].reshape(n, hop)
    db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    ref = np.percentile(db, 95)
    active = np.where(db > max(ref - 40.0, -75.0))[0]
    if active.size == 0:
        return None
    start = max(0, int(active[0]) * hop - hop)
    end = min(len(wav), (int(active[-1]) + 2) * hop)
    return start, end


def normalise_audio(wav: np.ndarray, meter) -> tuple[np.ndarray | None, float]:
    b = speech_bounds(wav)
    if b is None:
        return None, 0.0
    core = wav[b[0]:b[1]].astype(np.float32).copy()
    fade = int(0.005 * SR)
    if len(core) <= 2 * fade:
        return None, 0.0
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    core[:fade] *= ramp
    core[-fade:] *= ramp[::-1]
    try:
        loud = meter.integrated_loudness(
            core if len(core) >= int(0.4 * SR)
            else np.tile(core, int(0.4 * SR) // len(core) + 1)
        )
    except Exception:
        loud = float("-inf")
    if not np.isfinite(loud):
        loud = 20.0 * np.log10(float(np.sqrt(np.mean(core ** 2))) + 1e-9) - 3.0
    gain_db = float(np.clip(TARGET_LUFS - loud, GAIN_MIN, GAIN_MAX))
    gain = 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(core))) * gain
    if peak > PEAK_MAX:
        gain *= PEAK_MAX / peak
        gain_db = 20.0 * np.log10(gain)
    core = core * gain
    out = np.concatenate([
        np.zeros(int(LEAD_PAD * SR), np.float32),
        core,
        np.zeros(int(TAIL_PAD * SR), np.float32),
    ])
    return out, gain_db
