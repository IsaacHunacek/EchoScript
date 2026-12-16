"""
Clean-up for generated TTS clips before they are played or stitched together.

    clean = process_clip(pcm_bytes, rate)      # int16 mono in, int16 mono out

1. high-pass at ~70 Hz       removes DC offset / rumble (causes thumps at joins)
2. edge blip removal         drops tiny isolated noises before/after the speech
                             (e.g. a 10-20 ms click 0.2 s after the last word)
3. silence trim              keeps a short, consistent margin at both ends;
                             the pause between chunks is added by the stitcher
4. loudness normalisation    every clip's speech sits at the same level, so
                             voices don't jump louder/quieter between chunks
5. peak limiting + fades     no clipping, no clicks where clips are joined

    final = render_clip(pcm_bytes, rate, tempo, ffmpeg)   # for playback / export

adds on top: time-stretch to the target speaking rate (Rubber Band R3, pitch kept),
a light 2:1 compressor, long pauses inside the clip evened out, and
normalisation with ~3.5 dB of peak headroom.

Everything is idempotent: running it twice gives (almost) the same result,
so already-processed clips can safely go through it again at export.
"""

from __future__ import annotations

import numpy as np

TARGET_DBFS = -20.0      # speech RMS target
MAX_GAIN_DB = 9.0
PEAK_LIMIT = 0.89        # ~ -1 dBFS
LEAD_MS, TAIL_MS = 25, 60
FADE_IN_MS, FADE_OUT_MS = 6, 20
FRAME_MS = 10
ACTIVE_DB = -42.0        # frame level that counts as sound
BLIP_MAX_MS = 70         # isolated sound shorter than this at an edge = artifact
BLIP_GAP_MS = 120        # ...if separated from the speech by at least this much silence


def _highpass(x: np.ndarray, rate: int, cutoff: float = 70.0) -> np.ndarray:
    rc = 1.0 / (2 * np.pi * cutoff)
    a = rc / (rc + 1.0 / rate)
    y = np.empty_like(x)
    prev_x = prev_y = 0.0
    # vectorised first-order IIR via cumulative trick is unstable for long clips; a plain loop over
    # numpy scalars is too slow, so filter in blocks with scipy-free recursion using lfilter-like math
    try:
        from scipy.signal import lfilter  # type: ignore
        return lfilter([a, -a], [1, -a], x).astype(np.float32)
    except Exception:
        pass
    for i in range(len(x)):
        prev_y = a * (prev_y + x[i] - prev_x)
        prev_x = x[i]
        y[i] = prev_y
    return y


def _frames_db(x: np.ndarray, win: int) -> np.ndarray:
    n = len(x) // win
    if n == 0:
        return np.array([-120.0])
    fr = x[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)


def _regions(active: np.ndarray) -> list[list[int]]:
    regs, i, n = [], 0, len(active)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            regs.append([i, j])
            i = j
        else:
            i += 1
    return regs


def process_clip(pcm: bytes, rate: int, normalize: bool = True) -> bytes:
    """Clean-up. With normalize=False the clip keeps its own loudness (only peaks are limited)."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < rate // 20:
        return pcm
    x = _highpass(x, rate)

    win = max(1, rate * FRAME_MS // 1000)
    db = _frames_db(x, win)
    active = db > ACTIVE_DB
    regs = _regions(active)
    if not regs:
        return pcm

    # drop isolated blips at either edge (repeat: there can be more than one)
    blip, gap = BLIP_MAX_MS // FRAME_MS, BLIP_GAP_MS // FRAME_MS
    while len(regs) > 1 and regs[0][1] - regs[0][0] <= blip and regs[1][0] - regs[0][1] >= gap:
        regs.pop(0)
    while len(regs) > 1 and regs[-1][1] - regs[-1][0] <= blip and regs[-1][0] - regs[-2][1] >= gap:
        regs.pop()

    start = max(0, regs[0][0] * win - rate * LEAD_MS // 1000)
    end = min(len(x), regs[-1][1] * win + rate * TAIL_MS // 1000)
    x = x[start:end].copy()

    return _to_pcm(_finish(x, rate, TARGET_DBFS, PEAK_LIMIT, 1.0 if normalize else 0.0))


def _to_pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _finish(x: np.ndarray, rate: int, target_db: float, peak_limit: float, strength: float = 1.0) -> np.ndarray:
    """Speech-RMS normalisation (strength 0 = keep the clip's own level, 1 = exactly target_db),
    soft peak limit, short fades."""
    win = max(1, rate * FRAME_MS // 1000)
    db = _frames_db(x, win)
    act = db > ACTIVE_DB
    if act.any():
        speech_rms = np.sqrt(np.mean((10 ** (db[act] / 20)) ** 2))
        gain_db = np.clip(target_db - 20 * np.log10(speech_rms + 1e-9), -MAX_GAIN_DB, MAX_GAIN_DB) * strength
        x = x * np.float32(10 ** (gain_db / 20))

    # soft peak limit: tanh knee for anything above 90% of the limit
    knee = peak_limit * 0.9
    over = np.abs(x) > knee
    if over.any():
        x[over] = np.sign(x[over]) * (knee + (peak_limit - knee) * np.tanh((np.abs(x[over]) - knee) / (peak_limit - knee)))

    fi, fo = rate * FADE_IN_MS // 1000, rate * FADE_OUT_MS // 1000
    if len(x) > fi + fo:
        x[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        x[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return x


# =============================================================================
# Speaking rate
# =============================================================================

GAP_MS = 180             # silence at least this long inside a clip counts as a pause, not speech


def _gaps(x: np.ndarray, rate: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Frame activity between the first and last sound, and the internal pauses as (start, end) frames."""
    win = max(1, rate * FRAME_MS // 1000)
    act = _frames_db(x, win) > ACTIVE_DB
    idx = np.flatnonzero(act)
    if not len(idx):
        return act[:0], []
    a = act[idx[0]: idx[-1] + 1]
    gaps, i, n, need = [], 0, len(a), GAP_MS // FRAME_MS
    while i < n:
        if not a[i]:
            j = i
            while j < n and not a[j]:
                j += 1
            if j - i >= need:
                gaps.append((idx[0] + i, idx[0] + j))
            i = j
        else:
            i += 1
    return a, gaps


def speech_seconds(pcm: bytes, rate: int) -> float:
    """Time spent actually talking: first to last sound, minus pauses of GAP_MS or more."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    a, gaps = _gaps(x, rate)
    return max(0.0, (len(a) - sum(e - s for s, e in gaps)) * FRAME_MS / 1000)


# pauses inside a clip: short ones kept, long ones pulled towards a consistent length
PAUSE_KEEP_MS = 300      # pauses up to this stay as they are
PAUSE_SQUEEZE = 0.35     # the part above it is shortened to this fraction ...
PAUSE_MAX_MS = 600       # ... and capped here


def even_pauses(x: np.ndarray, rate: int, strength: float = 1.0) -> np.ndarray:
    """strength 0 = pauses untouched, 1 = long pauses fully pulled to the KEEP..MAX band."""
    win = max(1, rate * FRAME_MS // 1000)
    _, gaps = _gaps(x, rate)
    if not gaps:
        return x
    xf = 8 * rate // 1000                 # 8 ms crossfade at each cut
    out, pos = [], 0
    for s, e in gaps:
        g_ms = (e - s) * FRAME_MS
        if g_ms <= PAUSE_KEEP_MS:
            continue
        want = min(PAUSE_MAX_MS, PAUSE_KEEP_MS + (g_ms - PAUSE_KEEP_MS) * PAUSE_SQUEEZE)
        cut = int((g_ms - want) * strength * rate / 1000)
        if cut < 2 * xf:
            continue
        mid = (s + e) * win // 2
        a, b = mid - cut // 2, mid - cut // 2 + cut
        if a - xf <= pos or b + xf >= len(x):
            continue
        out.append(x[pos:a])
        fade = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        out.append(x[a:a + xf] * fade + x[b:b + xf] * fade[::-1])
        pos = b + xf
    out.append(x[pos:])
    return np.concatenate(out)


# =============================================================================
# Final render: pace -> light compression -> even pauses -> loudness
# =============================================================================

RENDER_TARGET_DBFS = -20.0   # speech RMS of every rendered clip
RENDER_PEAK = 0.67           # ~ -3.5 dBFS, leaves headroom for the -3 dB true-peak export target
COMP_THRESHOLD_DB, COMP_RATIO, COMP_ATTACK_MS, COMP_RELEASE_MS = -25.0, 2.0, 8.0, 140.0

try:                         # Rubber Band R3 engine: far less phasey/smeared on speech than ffmpeg's R2 filter
    import pedalboard as _pb
except Exception:            # pragma: no cover
    _pb = None


def _ffmpeg_f32(x: np.ndarray, rate: int, af: str, ffmpeg: str) -> np.ndarray | None:
    import subprocess
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", *fmt, "-i", "pipe:0", "-af", af, *fmt, "pipe:1"],
                       input=x.astype(np.float32).tobytes(), capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy() if r.returncode == 0 and r.stdout else None


def stretch(x: np.ndarray, rate: int, tempo: float, ffmpeg: str | None = None) -> np.ndarray:
    """Change speed without changing pitch; tempo > 1 is faster."""
    if abs(tempo - 1.0) < 0.01 or len(x) < rate // 10:
        return x
    if _pb is not None:
        y = _pb.time_stretch(x.astype(np.float32)[None, :], float(rate), stretch_factor=float(tempo),
                             high_quality=True, transient_mode="mixed")[0]
        return np.ascontiguousarray(y, dtype=np.float32)
    if ffmpeg:                                   # WSOLA: second best on speech
        y = _ffmpeg_f32(x, rate, f"atempo={tempo:.3f}", ffmpeg)
        if y is not None:
            return y
    return x


def _compress_raw(x: np.ndarray, rate: int, ffmpeg: str | None = None, strength: float = 1.0) -> np.ndarray:
    ratio = 1.0 + (COMP_RATIO - 1.0) * strength
    if ratio < 1.05:
        return x
    if _pb is not None:
        comp = _pb.Pedalboard([_pb.Compressor(threshold_db=COMP_THRESHOLD_DB, ratio=ratio,
                                              attack_ms=COMP_ATTACK_MS, release_ms=COMP_RELEASE_MS)])
        return np.ascontiguousarray(comp(x.astype(np.float32)[None, :], float(rate))[0], dtype=np.float32)
    if ffmpeg:
        y = _ffmpeg_f32(x, rate, f"acompressor=threshold={COMP_THRESHOLD_DB}dB:ratio={ratio:.2f}"
                                 f":attack={COMP_ATTACK_MS}:release={COMP_RELEASE_MS}:knee=6", ffmpeg)
        if y is not None:
            return y
    return x


def _speech_db(x: np.ndarray, rate: int) -> float | None:
    db = _frames_db(x, max(1, rate * FRAME_MS // 1000))
    act = db > ACTIVE_DB
    return float(20 * np.log10(np.sqrt(np.mean((10 ** (db[act] / 20)) ** 2)) + 1e-9)) if act.any() else None


def compress(x: np.ndarray, rate: int, ffmpeg: str | None = None, strength: float = 1.0) -> np.ndarray:
    """Light compression above -25 dBFS (2:1 at strength 1, 1.5:1 at 0.5, off at 0), with make-up
    gain so it only changes the dynamics, not the clip's overall level."""
    before = _speech_db(x, rate)
    y = _compress_raw(x, rate, ffmpeg, strength)
    after = _speech_db(y, rate)
    if before is not None and after is not None and y is not x:
        y = y * np.float32(10 ** ((before - after) / 20))
    return y


def render_clip(pcm: bytes, rate: int, tempo: float = 1.0, ffmpeg: str | None = None,
                strength: float = 1.0) -> bytes:
    """Clean-up -> speed (pitch kept) -> compression -> even pauses -> loudness + peak limit.

    `strength` (0..1) scales everything that makes clips alike - compression, pause evening and
    loudness matching. 0 keeps the line's own dynamics, pauses and level; clean-up, speed and the
    peak limiter always apply. (The pace evening is scaled by the caller, it is part of `tempo`.)"""
    y = np.frombuffer(process_clip(pcm, rate, normalize=False), dtype="<i2").astype(np.float32) / 32768.0
    y = stretch(y, rate, tempo, ffmpeg)
    y = compress(y, rate, ffmpeg, strength)
    y = even_pauses(y, rate, strength)
    return _to_pcm(_finish(y, rate, RENDER_TARGET_DBFS, RENDER_PEAK, strength))


# ---- bandwidth grade: how high the audio reaches ----------------------------------------
# Breeze clones copy the reference's recording quality, so a reference cut at ~8 kHz makes every
# line sound muffled, phone-like. 24 kHz audio can reach 12 kHz.
BW_FULL_KHZ = 10.5        # reaches (nearly) the top: crisp
BW_LIMITED_KHZ = 7.0      # the common ~8 kHz cut: dull; below this it sounds like a phone


def bandwidth(pcm: bytes, rate: int) -> dict | None:
    """Highest frequency (kHz) the speech reaches within 50 dB of its loudest band, and a grade."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    n = 2048
    if len(x) < n * 2:
        return None
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::512] * np.hanning(n)
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    e = S.sum(1)
    S = S[e > np.percentile(e, 50)].mean(0)            # louder half of the frames = speech
    f = np.fft.rfftfreq(n, 1 / rate)
    k = max(1, int(150 / f[1]))
    db = 10 * np.log10(np.convolve(S, np.ones(k) / k, mode="same") + 1e-20)
    top = db[(f > 200) & (f < 4000)].max()
    above = np.where((db > top - 50) & (f < rate / 2 - 300))[0]
    khz = round(float(f[above[-1]]) / 1000, 1) if len(above) else 0.0
    grade = "full" if khz >= BW_FULL_KHZ else "limited" if khz >= BW_LIMITED_KHZ else "narrow"
    return {"khz": khz, "max_khz": round(rate / 2000, 1), "grade": grade}
