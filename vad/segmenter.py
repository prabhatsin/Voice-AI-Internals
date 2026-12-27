"""Turn Speech Probabilities, one Frame at a time, into Speech Segments.

Follows the same rules as Silero's get_speech_timestamps, but one score at a
time so it works the same on a file and on a live mic.
"""

from typing import NamedTuple

from vad.framing import FRAME_SIZE
from vad.wav import SAMPLE_RATE

START_THRESHOLD = 0.5
END_THRESHOLD = START_THRESHOLD - 0.15
MIN_SILENCE_MS = 500
MIN_SPEECH_MS = 250
PAD_MS = 100


class Segment(NamedTuple):
    """A Speech Segment, in seconds from the start of the stream, padding included."""

    start: float
    end: float


def _samples(ms):
    return SAMPLE_RATE * ms // 1000


class Segmenter:
    """One per stream. push() each Frame's score in order."""

    def __init__(self):
        self._frame = 0  # index of the next Frame pushed
        self._start = None  # sample where the open Speech Segment began
        self._silence_start = None  # sample where silence began inside it

    def push(self, prob):
        """Take the next Frame's score; return a Segment if one just ended, else None."""
        now = self._frame * FRAME_SIZE
        self._frame += 1

        if self._start is None:
            if prob >= START_THRESHOLD:
                self._start = now
            return None

        if prob >= START_THRESHOLD:
            self._silence_start = None
        elif prob < END_THRESHOLD and self._silence_start is None:
            self._silence_start = now

        if self._silence_start is None or now - self._silence_start < _samples(MIN_SILENCE_MS):
            return None
        start, end = self._start, self._silence_start
        self._start = self._silence_start = None
        return self._kept(start, end)

    def finish(self, total_samples):
        """End of stream after total_samples real samples: close a Segment still open."""
        start = self._start
        self._start = self._silence_start = None
        if start is None:
            return None
        return self._kept(start, total_samples, stream_end=total_samples)

    def _kept(self, start, end, stream_end=float("inf")):
        """The padded Segment, or None if it is too short to count as speech."""
        if end - start <= _samples(MIN_SPEECH_MS):
            return None
        pad = _samples(PAD_MS)
        return Segment(max(0, start - pad) / SAMPLE_RATE, min(stream_end, end + pad) / SAMPLE_RATE)
