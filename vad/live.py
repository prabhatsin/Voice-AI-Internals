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
        self._total_samples = 0
        self._printed_started = False  # for the open Segment

    def push(self, samples):
        self._total_samples += len(samples)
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
        return lines + self._lines(self._segmenter.finish(self._total_samples))

    def _score(self, frame):
        return self._segmenter.push(self._scorer.score(frame))

    def _lines(self, event):
        lines = []
        # A Segment can end without a Started before it; print both so the
        # live output always matches the WAV output.
        if event is not None and not self._printed_started:
            lines.append(f"speech started {event.start:.3f}")
            self._printed_started = True
        if isinstance(event, Segment):
            lines.append(f"speech ended {event.end:.3f}")
            self._printed_started = False
        return lines


def run_mic():
    """python -m vad --mic: read the default mic until Ctrl+C. Returns the exit code."""
    stopping = threading.Event()
    # Ctrl+C only sets a flag, so it can't land halfway through scoring a Frame
    # (or while the model loads) and never shows a traceback.
    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: stopping.set())
    try:
        return _listen(stopping)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def _listen(stopping):
    try:
        import sounddevice as sd
    except OSError as e:  # PortAudio itself is missing
        print(f"Can't open the mic: {e}", file=sys.stderr)
        return 2

    blocks = queue.Queue()

    def on_audio(indata, frames, time, status):
        # Runs on PortAudio's thread: only hand the audio over, never score it
        # here. Nothing recorded after Ctrl+C is kept.
        if not stopping.is_set():
            blocks.put((indata[:, 0].copy(), status.input_overflow))

    session = LiveSession()
    try:
        sd.check_input_settings(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio)
        stream.start()
    except (sd.PortAudioError, ValueError) as e:
        print(f"The default mic can't give 16 kHz mono audio: {e}", file=sys.stderr)
        return 2

    with stream:
        while not stopping.is_set():
            try:
                _score_and_print(session, *blocks.get(timeout=0.1))
            except queue.Empty:
                pass
    while not blocks.empty():  # recorded before Ctrl+C
        _score_and_print(session, *blocks.get_nowait())
    _print(session.stop())
    return 0


def _score_and_print(session, block, dropped):
    if dropped:
        print("warning: the mic dropped some audio; later times may be early", file=sys.stderr, flush=True)
    _print(session.push(block))


def _print(lines):
    for line in lines:
        print(line, flush=True)
