"""Speech-to-text using Vosk for real-time streaming recognition."""

import json
from dataclasses import dataclass

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

from config import SAMPLE_RATE, MODELS_DIR


@dataclass
class WordInfo:
    """Word-level data extracted from Vosk recognition results."""
    word: str
    conf: float
    start: float
    end: float

# Suppress Vosk debug logging
SetLogLevel(-1)

# Local model path (pre-downloaded)
VOSK_MODEL_PATH = str(MODELS_DIR / "vosk-model-small-en-us-0.15")


class Transcriber:
    """Real-time streaming speech recognizer using Vosk.

    Unlike Whisper which needs buffered chunks, Vosk processes audio
    frame-by-frame and returns words as they are spoken. This gives
    near-instant word-level feedback for teleprompter tracking.
    """

    def __init__(self):
        self._model = None
        self._recognizer = None
        self._final_parts: list[str] = []
        self._partial_text: str = ""
        self._prev_partial: str = ""
        self._final_word_data: list[WordInfo] = []
        self._partial_word_data: list[WordInfo] = []

    def _ensure_model(self):
        if self._model is None:
            self._model = Model(model_path=VOSK_MODEL_PATH)
            self._recognizer = KaldiRecognizer(self._model, SAMPLE_RATE)
            self._recognizer.SetWords(True)
            self._recognizer.SetPartialWords(True)

    def add_audio(self, chunks: list[np.ndarray]):
        """Feed audio chunks to Vosk — recognition happens immediately."""
        self._ensure_model()
        for chunk in chunks:
            # Vosk expects int16 PCM bytes
            audio_bytes = (chunk * 32767).astype(np.int16).tobytes()
            if self._recognizer.AcceptWaveform(audio_bytes):
                # Final result for this utterance
                result = json.loads(self._recognizer.Result())
                text = result.get("text", "").strip()
                if text:
                    self._final_parts.append(text)
                    self._partial_text = ""
                # Extract word-level data from final result
                for w in result.get("result", []):
                    self._final_word_data.append(WordInfo(
                        word=w.get("word", ""),
                        conf=w.get("conf", 0.0),
                        start=w.get("start", 0.0),
                        end=w.get("end", 0.0),
                    ))
                self._partial_word_data.clear()
            else:
                # Partial result — words recognized so far in current utterance
                partial = json.loads(self._recognizer.PartialResult())
                self._partial_text = partial.get("partial", "")
                # Extract word-level data from partial result
                self._partial_word_data = [
                    WordInfo(
                        word=w.get("word", ""),
                        conf=w.get("conf", 0.0),
                        start=w.get("start", 0.0),
                        end=w.get("end", 0.0),
                    )
                    for w in partial.get("partial_result", [])
                ]

    def try_transcribe(self) -> str | None:
        """Check if new words are available.

        Returns new text if the partial/final transcript changed, else None.
        """
        current = self.full_transcript
        if current != self._prev_partial:
            self._prev_partial = current
            return current
        return None

    @property
    def full_transcript(self) -> str:
        """Full transcript including finalized + current partial words."""
        final = " ".join(self._final_parts)
        if self._partial_text:
            return f"{final} {self._partial_text}".strip()
        return final

    @property
    def word_data(self) -> list[WordInfo]:
        """Combined word-level data from finalized + current partial results."""
        return self._final_word_data + self._partial_word_data

    @property
    def is_transcribing(self) -> bool:
        return False  # Vosk is synchronous, no async pending

    def reset(self):
        self._final_parts.clear()
        self._partial_text = ""
        self._prev_partial = ""
        self._final_word_data.clear()
        self._partial_word_data.clear()
        if self._model is not None:
            self._recognizer = KaldiRecognizer(self._model, SAMPLE_RATE)
            self._recognizer.SetWords(True)
            self._recognizer.SetPartialWords(True)
