import numpy as np

from vad.framing import Framer
from vad.model import Scorer


def frames_of(audio):
    return Framer().push(audio)


def test_silence_scores_as_not_speech():
    scorer = Scorer()

    probs = [scorer.score(f) for f in frames_of(np.zeros(16000, dtype=np.float32))]

    assert len(probs) == 16000 // 512
    assert all(0.0 <= p < 0.1 for p in probs)


def test_reset_makes_scoring_repeatable_and_state_carries_between_frames():
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 16000).astype(np.float32)
    frames = frames_of(noise)
    scorer = Scorer()

    first = [scorer.score(f) for f in frames]
    carried_on = [scorer.score(f) for f in frames]
    scorer.reset()
    after_reset = [scorer.score(f) for f in frames]

    assert after_reset == first
    assert carried_on != first  # the model remembers earlier Frames until reset
