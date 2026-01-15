import subprocess
import tempfile
from pathlib import Path
import static_ffmpeg
static_ffmpeg.add_paths()

import numpy as np
import librosa
import soundfile as sf


TARGET_SR = 16000
TARGET_LUFS = -18.0
SILENCE_TOP_DB = 30


# -----------------------------
# INTERNAL UTIL
# -----------------------------

def _run_ffmpeg(cmd):
    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )


# -----------------------------
# CORE PREPROCESS FUNCTION
# -----------------------------

def preprocess_reference_audio(input_audio_path: str) -> tuple[np.ndarray, int]:
    """
    Preprocess reference audio for XTTS.
    
    Input:
        input_audio_path: path to user-provided audio (any format)

    Returns:
        audio: np.ndarray (float32, mono)
        sr: int (16000)
    """

    input_audio_path = Path(input_audio_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        converted = tmp / "converted.wav"
        normalized = tmp / "normalized.wav"

        # 1. Decode + resample + mono
        _run_ffmpeg([
            "ffmpeg",
            "-y",
            "-i", str(input_audio_path),
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-sample_fmt", "s16",
            str(converted)
        ])

        # 2. Gentle silence trimming (no breath killing)
        audio, _ = librosa.load(converted, sr=TARGET_SR)
        intervals = librosa.effects.split(audio, top_db=SILENCE_TOP_DB)

        if len(intervals) > 0:
            audio = np.concatenate([audio[s:e] for s, e in intervals])

        sf.write(converted, audio, TARGET_SR)

        # 3. Loudness normalization (EBU R128)
        _run_ffmpeg([
            "ffmpeg",
            "-y",
            "-i", str(converted),
            "-af", f"loudnorm=I={TARGET_LUFS}:TP=-1.0:LRA=11",
            str(normalized)
        ])

        # 4. Final load (in memory)
        final_audio, sr = librosa.load(normalized, sr=TARGET_SR)

    return final_audio.astype(np.float32), sr


# -----------------------------
# CLI TEST (OPTIONAL)
# -----------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("XTTS in-memory audio preprocessing")
    parser.add_argument("--input", required=True, help="Path to raw reference audio")
    args = parser.parse_args()

    audio, sr = preprocess_reference_audio(args.input)

    print(f"[OK] Audio ready | duration: {len(audio)/sr:.2f}s | sr: {sr}")
