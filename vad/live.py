"""Live mic: print "speech started" and "speech ended" as they happen."""

import queue
import signal
import sys
import threading

from vad.framing import Framer
from vad.model import Scorer
from vad.segmenter import Segment, Segmenter, Started
from vad.wav import SAMPLE_RATE


class LiveSession:
    """One per mic session. push() each block of audio as it arrives, then stop().

    Both return the lines to print. Times count samples from the first push.
    """

    def __init__(self, scorer=None):
        self._scorer = scorer or Scorer()
        self._framer = Framer()
        self._segmenter = Segmenter()
        self._total = 0
        self._announced = False  # "speech started" printed for the open Segment

    def push(self, samples):
        self._total += len(samples)
        return [line for f in self._framer.push(samples) for line in self._lines(self._score(f))]

    def stop(self):
        """End of session: close any open Segment at the current time, as at the end of a file."""
        lines = []
        for f in self._framer.flush():
            event = self._score(f)
            # This Frame is partly zero padding, so finish() may still drop the
            # Segment as too short: let finish() decide whether to announce it.
            if not isinstance(event, Started):
                lines += self._lines(event)
        return lines + self._lines(self._segmenter.finish(self._total))

    def _score(self, frame):
        return self._segmenter.push(self._scorer.score(frame))

    def _lines(self, event):
        if isinstance(event, Started):
            self._announced = True
            return [f"speech started {event.start:.3f}"]
        if isinstance(event, Segment):
            # A Segment can end without a Started before it; print both so the
            # live output always matches the WAV output.
            lines = [] if self._announced else [f"speech started {event.start:.3f}"]
            self._announced = False
            return lines + [f"speech ended {event.end:.3f}"]
        return []


def run_mic():
    """python -m vad --mic: read the default mic until Ctrl+C. Returns the exit code."""
    try:
        import sounddevice as sd
    except OSError as e:  # PortAudio itself is missing
        print(f"Can't open the mic: {e}", file=sys.stderr)
        return 2

    blocks = queue.Queue()

    def on_audio(indata, frames, time, status):
        # Runs on PortAudio's thread: only hand the audio over, never score it here.
        blocks.put((indata[:, 0].copy(), status.input_overflow))

    try:
        sd.check_input_settings(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio)
    except (sd.PortAudioError, ValueError) as e:
        print(f"The default mic can't give 16 kHz mono audio: {e}", file=sys.stderr)
        return 2

    session = LiveSession()
    stopping = threading.Event()
    # Ctrl+C only sets a flag, so it can't land halfway through scoring a Frame.
    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: stopping.set())
    try:
        with stream:
            while not stopping.is_set():
                try:
                    _take(session, *blocks.get(timeout=0.1))
                except queue.Empty:
                    pass
        while not blocks.empty():  # recorded before the stream closed
            _take(session, *blocks.get_nowait())
        _print(session.stop())
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    return 0


def _take(session, block, dropped):
    if dropped:
        print("warning: the mic dropped some audio; later times may be early", file=sys.stderr, flush=True)
    _print(session.push(block))


def _print(lines):
    for line in lines:
        print(line, flush=True)
