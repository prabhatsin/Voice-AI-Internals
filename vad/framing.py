"""Cut a stream of samples into Frames, each with the context Silero v5 needs."""

import numpy as np

FRAME_SIZE = 512  # 32 ms at 16 kHz
CONTEXT_SIZE = 64


class Framer:
    """Takes audio of any length; hands back each complete Frame as soon as it has one.

    Each returned array is CONTEXT_SIZE + FRAME_SIZE samples: the 64 samples
    before the Frame, then the Frame itself. Use a new Framer per stream.
    """

    def __init__(self):
        self._buffer = np.zeros(CONTEXT_SIZE, dtype=np.float32)

    def push(self, samples):
        self._buffer = np.concatenate([self._buffer, np.asarray(samples, dtype=np.float32)])
        frames = []
        while len(self._buffer) >= CONTEXT_SIZE + FRAME_SIZE:
            frames.append(self._buffer[: CONTEXT_SIZE + FRAME_SIZE].copy())
            self._buffer = self._buffer[FRAME_SIZE:]
        return frames

    def flush(self):
        """At end of stream: the leftover samples as one last Frame, padded with zeros.

        Same as Silero's get_speech_timestamps does with a file's last, partial Frame.
        """
        if len(self._buffer) == CONTEXT_SIZE:
            return []
        frame = np.zeros(CONTEXT_SIZE + FRAME_SIZE, dtype=np.float32)
        frame[: len(self._buffer)] = self._buffer
        self._buffer = self._buffer[-CONTEXT_SIZE:]
        return [frame]
