from typing import List
import numpy as np

XTTS_SR = 24000

# Crossfade parameters
CROSSFADE_MS = 30          # 20–40 ms is ideal
MAX_SILENCE_MS = 120       # trim long pauses before stitching
SILENCE_THRESHOLD = 1e-4   # amplitude threshold


# -----------------------------
# UTILS
# -----------------------------

def _ms_to_samples(ms: int, sr: int) -> int:
    return int((ms / 1000.0) * sr)


def _trim_silence(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Trim excessive leading & trailing silence but keep natural pauses.
    """
    max_silence = _ms_to_samples(MAX_SILENCE_MS, sr)

    # Leading
    idx = 0
    while idx < len(audio) and abs(audio[idx]) < SILENCE_THRESHOLD:
        idx += 1
    start = max(0, idx - max_silence)

    # Trailing
    idx = len(audio) - 1
    while idx > 0 and abs(audio[idx]) < SILENCE_THRESHOLD:
        idx -= 1
    end = min(len(audio), idx + max_silence)

    return audio[start:end]


def _equal_power_crossfade(a: np.ndarray, b: np.ndarray, sr: int) -> np.ndarray:
    """
    Equal-power crossfade between a and b.
    """
    fade_len = _ms_to_samples(CROSSFADE_MS, sr)

    if len(a) < fade_len or len(b) < fade_len:
        # Too short → concatenate safely
        return np.concatenate([a, b])

    fade_out = np.cos(np.linspace(0, np.pi / 2, fade_len)) ** 2
    fade_in = np.sin(np.linspace(0, np.pi / 2, fade_len)) ** 2

    cross = a[-fade_len:] * fade_out + b[:fade_len] * fade_in

    return np.concatenate([
        a[:-fade_len],
        cross,
        b[fade_len:]
    ])


# -----------------------------
# MAIN API
# -----------------------------

def stitch_audio_chunks(
    audio_chunks: List[np.ndarray],
    sr: int = XTTS_SR
) -> np.ndarray:
    """
    Stitch XTTS audio chunks into a single seamless waveform.

    Input:
        audio_chunks: list of numpy arrays (float32, 24kHz)

    Output:
        stitched_audio: numpy array (float32, 24kHz)
    """

    assert len(audio_chunks) > 0, "No audio chunks provided"

    # Clean chunks (silence-aware)
    cleaned = [
        _trim_silence(chunk, sr)
        for chunk in audio_chunks
        if len(chunk) > 0
    ]

    output = cleaned[0]

    for next_chunk in cleaned[1:]:
        output = _equal_power_crossfade(output, next_chunk, sr)

    return output.astype(np.float32)


# -----------------------------
# CLI TEST (OPTIONAL)
# -----------------------------

if __name__ == "__main__":
    import argparse
    import soundfile as sf

    parser = argparse.ArgumentParser("XTTS audio stitching test")
    parser.add_argument("--inputs", nargs="+", required=True, help="List of wav chunks")
    parser.add_argument("--out", default="stitched.wav")
    args = parser.parse_args()

    chunks = []
    for p in args.inputs:
        audio, sr = sf.read(p)
        assert sr == XTTS_SR, f"Expected {XTTS_SR} Hz"
        chunks.append(audio.astype(np.float32))

    stitched = stitch_audio_chunks(chunks, sr=XTTS_SR)
    sf.write(args.out, stitched, XTTS_SR)

    print(f"[OK] Stitched audio saved to {args.out}")
