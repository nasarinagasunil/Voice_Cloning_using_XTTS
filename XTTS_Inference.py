from TTS.api import TTS
import numpy as np

# XTTS native output sample rate
XTTS_OUTPUT_SR = 24000


class XTTSInferenceEngine:
    def __init__(self, device: str = "cpu"):
        """
        XTTS inference wrapper.

        Args:
            device: "cpu" or "cuda"
        """
        self.tts = TTS(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2",
            gpu=(device == "cuda"),
        )

    def synthesize_chunk(
        self,
        text: str,
        reference_wav_path: str,
        language: str = "en",
    ) -> np.ndarray:
        """
        Synthesize a single chunk of text using XTTS.

        Args:
            text: text chunk to synthesize
            reference_wav_path: path to preprocessed reference WAV file
            language: language code (e.g. "en")

        Returns:
            audio waveform as float32 numpy array (mono, 24 kHz)
        """

        wav = self.tts.tts(
            text=text,
            speaker_wav=reference_wav_path,
            language=language,
        )

        # Ensure consistent numpy float32 output
        return np.asarray(wav, dtype=np.float32)
