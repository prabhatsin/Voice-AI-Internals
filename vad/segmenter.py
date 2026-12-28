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


class Started(NamedTuple):
    """An open Speech Segment has become long enough to count: its padded start, in seconds."""

    start: float


def _ms_to_samples(ms):
    return SAMPLE_RATE * ms // 1000


class Segmenter:
    """One per stream. push() each Frame's score in order."""

    def __init__(self):
        self._next_frame = 0
        self._start = None  # sample where the open Speech Segment began
        self._silence_start = None  # sample where silence began inside it
        self._announced = False  # whether Started was returned for the open Segment

    def push(self, prob):
        """Take the next Frame's score.

        Returns a Segment if one just ended, Started if a Frame scoring at least
        the start threshold just took the open Segment past the minimum speech,
        else None.
        """
        now = self._next_frame * FRAME_SIZE
        self._next_frame += 1

        if self._start is None:
            if prob >= START_THRESHOLD:
                self._start = now
            return None

        if prob >= START_THRESHOLD:
            self._silence_start = None
            if not self._announced and now + FRAME_SIZE - self._start > _ms_to_samples(MIN_SPEECH_MS):
                self._announced = True
                return Started(self._padded_start(self._start))
        # As in Silero, only a silent Frame can close the Segment; one between
        # the thresholds neither resets the silence nor ends it.
        if prob >= END_THRESHOLD:
            return None
        if self._silence_start is None:
            self._silence_start = now
        if now - self._silence_start < _ms_to_samples(MIN_SILENCE_MS):
            return None
        end = self._silence_start
        return self._padded_or_dropped(self._close(), end)

    def finish(self, total_samples):
        """End of stream after total_samples real samples: close a Segment still open."""
        if self._start is None:
            return None
        return self._padded_or_dropped(self._close(), total_samples, stream_end=total_samples)

    def _close(self):
        """Forget the open Segment; return the sample it started at."""
        start = self._start
        self._start = self._silence_start = None
        self._announced = False
        return start

    def _padded_or_dropped(self, start, end, stream_end=float("inf")):
        """The padded Segment, or None if it is too short to count as speech."""
        if end - start <= _ms_to_samples(MIN_SPEECH_MS):
            return None
        end = min(stream_end, end + _ms_to_samples(PAD_MS))
        return Segment(self._padded_start(start), end / SAMPLE_RATE)

    @staticmethod
    def _padded_start(start):
        return max(0, start - _ms_to_samples(PAD_MS)) / SAMPLE_RATE
