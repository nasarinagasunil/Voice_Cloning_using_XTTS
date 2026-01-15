import sys
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from datetime import datetime

import soundfile as sf
import tkinter as tk
from tkinter import filedialog

from Audio_Preprocess import preprocess_reference_audio
from Text_Preprocess import preprocess_text
from XTTS_Inference import XTTSInferenceEngine, XTTS_OUTPUT_SR
from Audio_Stitch import stitch_audio_chunks


# -----------------------------
# CONFIG
# -----------------------------

OUTPUT_DIR = Path("artifacts/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# UI HELPERS
# -----------------------------

def select_audio_file():
    """Open a file dialog to select reference audio."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Select reference audio file",
        filetypes=[
            ("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return file_path


def read_multiline_text():
    print("\nEnter the text to synthesize (press Enter twice to finish):")
    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)
    return " ".join(lines).strip()


# -----------------------------
# MAIN PIPELINE
# -----------------------------

def main():
    print("\n=== XTTS Voice Cloning Pipeline ===\n")

    # ---- Select reference audio ----
    print("Select reference audio file...")
    ref_audio_path = select_audio_file()

    if not ref_audio_path:
        print("[ERROR] No reference audio selected.")
        sys.exit(1)

    print(f"✔ Selected: {ref_audio_path}")

    # ---- Read text ----
    raw_text = read_multiline_text()
    if not raw_text:
        print("[ERROR] No text provided.")
        sys.exit(1)

    # ---- Generate unique output filename ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    text_hash = hashlib.md5(raw_text.encode("utf-8")).hexdigest()[:8]
    final_output_path = OUTPUT_DIR / f"xtts_{timestamp}_{text_hash}.wav"

    # ---- Audio preprocessing ----
    print("\n[1/5] Preprocessing reference audio...")
    ref_audio, ref_sr = preprocess_reference_audio(ref_audio_path)
    print(f"    ✔ Reference audio ready ({len(ref_audio)/ref_sr:.1f}s @ {ref_sr}Hz)")

    # ---- Save preprocessed reference audio to temp WAV ----
    with NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, ref_audio, ref_sr)
        reference_wav_path = tmp.name

    # ---- Text preprocessing ----
    print("\n[2/5] Preprocessing and chunking text...")
    text_chunks = preprocess_text(raw_text)
    print(f"    ✔ Generated {len(text_chunks)} text chunks")

    # ---- XTTS inference ----
    print("\n[3/5] Running XTTS inference (CPU)...")
    engine = XTTSInferenceEngine(device="cpu")

    audio_chunks = []
    for i, chunk in enumerate(text_chunks):
        print(f"    → Synthesizing chunk {i + 1}/{len(text_chunks)}")
        audio = engine.synthesize_chunk(
            text=chunk,
            reference_wav_path=reference_wav_path,
            language="en",
        )
        audio_chunks.append(audio)

    # ---- Stitching ----
    print("\n[4/5] Stitching audio chunks...")
    final_audio = stitch_audio_chunks(
        audio_chunks,
        sr=XTTS_OUTPUT_SR,
    )

    # ---- Save final output ----
    print("\n[5/5] Saving final output...")
    sf.write(final_output_path, final_audio, XTTS_OUTPUT_SR)

    print("\n=== DONE ===")
    print(f"Final output saved to: {final_output_path.resolve()}")
    print(f"Duration: {len(final_audio)/XTTS_OUTPUT_SR:.1f} seconds\n")


# -----------------------------
# ENTRY POINT
# -----------------------------

if __name__ == "__main__":
    main()
