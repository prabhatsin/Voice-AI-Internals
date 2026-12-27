import numpy as np

from vad.framing import CONTEXT_SIZE, FRAME_SIZE, Framer


def ramp(n, start=0):
    return np.arange(start, start + n, dtype=np.float32)


def test_frame_and_context_sizes_match_silero_v5_at_16k():
    assert (FRAME_SIZE, CONTEXT_SIZE) == (512, 64)


def test_each_frame_comes_with_the_64_samples_before_it():
    frames = Framer().push(ramp(1024))

    assert len(frames) == 2
    # First Frame of a stream has nothing before it: zeros.
    np.testing.assert_array_equal(frames[0], np.concatenate([np.zeros(64), ramp(512)]))
    np.testing.assert_array_equal(frames[1], ramp(576, start=448))


def test_leftover_samples_carry_over_to_the_next_push():
    framer = Framer()

    counts = [len(framer.push(piece)) for piece in (ramp(100), ramp(700, 100), ramp(300, 800))]
    later = framer.push(ramp(1, 1100))  # nothing new: 1101 samples is still 2 Frames

    assert counts == [0, 1, 1]
    assert later == []


def test_pushing_in_pieces_gives_the_same_frames_as_one_push():
    audio = ramp(5000)
    pieces = np.split(audio, [1, 333, 334, 2000, 4097])

    framer = Framer()
    in_pieces = [f for piece in pieces for f in framer.push(piece)]

    np.testing.assert_array_equal(in_pieces, Framer().push(audio))
    assert len(in_pieces) == 5000 // 512


def test_flush_pads_the_leftover_samples_into_one_last_frame_with_zeros():
    framer = Framer()
    framer.push(ramp(1100))  # 2 full Frames, 76 samples left over

    last = framer.flush()

    assert len(last) == 1
    np.testing.assert_array_equal(last[0], np.concatenate([ramp(64, 960), ramp(76, 1024), np.zeros(436)]))


def test_flush_gives_nothing_when_no_samples_are_left_over():
    framer = Framer()
    framer.push(ramp(1024))

    assert framer.flush() == []
    assert Framer().flush() == []
