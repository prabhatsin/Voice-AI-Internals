"""Read a WAV file into float samples, refusing anything that isn't 16 kHz mono."""

import wave

import numpy as np

SAMPLE_RATE = 16000
FFMPEG_HINT = "ffmpeg -i in.wav -ar 16000 -ac 1 out.wav"


class WavFormatError(ValueError):
    pass


def read_wav(path):
    """Return the samples of a 16 kHz mono 16-bit WAV as float32 in [-1, 1)."""
    try:
        with wave.open(str(path), "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise WavFormatError(f"{path}: not a readable PCM WAV ({e}). Convert it with: {FFMPEG_HINT}") from e

    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        raise WavFormatError(
            f"{path}: got {rate} Hz, {channels} channel(s), {8 * width}-bit; "
            f"need 16000 Hz mono 16-bit. Convert it with: {FFMPEG_HINT}"
        )
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
