"""The live mic's lines, from audio pushed in blocks, without a real mic.

The made-up scorer hands out one Speech Probability per Frame (32 ms), in order.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from vad.detect import detect
from vad.framing import FRAME_SIZE
from vad.live import LiveSession
from vad.wav import read_wav

SPEECH, SILENCE = 0.9, 0.0


class ScriptedScorer:
    def __init__(self, scores):
        self._scores = iter(scores)

    def score(self, frame_with_context):
        return next(self._scores)


def run(scores, total_samples, block=480):
    """Push total_samples of audio in mic-sized blocks, then stop; return every line."""
    session = LiveSession(ScriptedScorer(scores))
    audio = np.zeros(total_samples, dtype=np.float32)
    lines = [line for i in range(0, total_samples, block) for line in session.push(audio[i : i + block])]
    return lines, session.stop()


def test_a_segment_still_open_at_stop_prints_ended_at_the_stop_time():
    lines, at_stop = run([SPEECH] * 20, 20 * FRAME_SIZE)

    assert lines == ["speech started 0.000"]
    assert at_stop == ["speech ended 0.640"]


def test_a_segment_never_announced_before_stop_prints_both_lines_at_stop():
    # 0.4 keeps the segment open without announcing it; at stop it is 416 ms long, so it counts.
    lines, at_stop = run([SPEECH] * 3 + [0.4] * 10, 13 * FRAME_SIZE)

    assert lines == []
    assert at_stop == ["speech started 0.000", "speech ended 0.416"]


def test_a_100_ms_burst_followed_by_silence_prints_nothing():
    lines, at_stop = run([SILENCE] * 10 + [SPEECH] * 3 + [SILENCE] * 30, 43 * FRAME_SIZE)

    assert lines + at_stop == []


def test_the_zero_padded_last_frame_cannot_announce_a_segment_that_stop_then_drops():
    # 7 speech Frames (224 ms) plus 100 samples: the padded 8th Frame scores as
    # speech, but only 230 ms of real audio is there, so the segment is too short.
    lines, at_stop = run([SPEECH] * 8, 7 * FRAME_SIZE + 100)

    assert lines + at_stop == []


def test_a_segment_ending_unannounced_during_the_session_prints_both_lines():
    scores = [SPEECH] * 3 + [0.4] * 20 + [SILENCE] * 20

    lines, at_stop = run(scores, 43 * FRAME_SIZE)

    assert lines == ["speech started 0.000", "speech ended 0.836"]
    assert at_stop == []


# Every built clip (scripts/build_clips.py) and samples/test.wav, through the real model.
SAMPLES = Path(__file__).resolve().parent.parent / "samples"
WAVS = sorted((SAMPLES / "clips").glob("*.wav")) + [SAMPLES / "test.wav"]


def test_the_clips_are_built():
    if not WAVS[:-1]:
        pytest.skip("no clips in samples/clips: run scripts/check_vad.py to build them")


def mic_blocks(audio):
    """Uneven blocks of the sizes a mic callback might hand over (10 ms to 64 ms)."""
    sizes = itertools.cycle([160, 480, 1024, 333, 512, 800])
    i = 0
    while i < len(audio):
        size = next(sizes)
        yield audio[i : i + size]
        i += size


@pytest.mark.parametrize("path", WAVS, ids=lambda p: p.name)
def test_a_wav_fed_in_mic_sized_blocks_gives_the_same_segments_as_the_file(path):
    assert path.exists(), f"{path} is missing (as for Check B)"
    audio = read_wav(path)

    session = LiveSession()
    lines = [line for block in mic_blocks(audio) for line in session.push(block)] + session.stop()

    words = [line.rsplit(" ", 1)[0] for line in lines]
    assert words == ["speech started", "speech ended"] * (len(lines) // 2)
    times = [float(line.rsplit(" ", 1)[1]) for line in lines]
    from_file = [t for s in detect(audio) for t in (round(s.start, 3), round(s.end, 3))]
    assert times == from_file
