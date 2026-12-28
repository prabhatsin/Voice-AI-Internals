"""Speech Segments from made-up Speech Probabilities, one Frame (32 ms) per score.

Frame i starts at i * 0.032 s. Expected times are worked out by hand from SPEC.md.
"""

import pytest

from vad.segmenter import Segment, Segmenter, Started

SPEECH, SILENCE = 0.9, 0.0


def segments_of(scores, total_samples=None):
    segmenter = Segmenter()
    found = [s for s in map(segmenter.push, scores) if isinstance(s, Segment)]
    if total_samples is not None:
        found += [s for s in [segmenter.finish(total_samples)] if s is not None]
    return found


def approx(start, end):
    return Segment(pytest.approx(start), pytest.approx(end))


def test_speech_then_long_silence_gives_one_padded_segment():
    # Speech in Frames 10-29 (0.32 s to 0.96 s), then silence.
    scores = [SILENCE] * 10 + [SPEECH] * 20 + [SILENCE] * 20

    assert segments_of(scores) == [approx(0.32 - 0.1, 0.96 + 0.1)]


def test_speech_end_is_known_after_500_ms_of_silence_but_reported_when_silence_began():
    # Silence starts at Frame 30. 500 ms is 15.6 Frames, so the 17th silent
    # Frame (Frame 46) is the first one that is 500 ms or more past it.
    segmenter = Segmenter()
    results = [segmenter.push(p) for p in [SPEECH] * 30 + [SILENCE] * 30]

    assert [i for i, s in enumerate(results) if isinstance(s, Segment)] == [46]
    assert results[46] == approx(0.0, 0.96 + 0.1)  # start clamped to 0


def test_a_300_ms_pause_does_not_split_a_segment():
    # Speech, a 9-Frame (288 ms) pause, speech again from Frame 29 to 48.
    scores = [SPEECH] * 20 + [SILENCE] * 9 + [SPEECH] * 20 + [SILENCE] * 20

    assert segments_of(scores) == [approx(0.0, 49 * 0.032 + 0.1)]


def test_two_sentences_one_second_apart_give_two_segments():
    # Speech in Frames 0-19 and 52-71, 32 silent Frames (1.024 s) between them.
    scores = [SPEECH] * 20 + [SILENCE] * 32 + [SPEECH] * 20 + [SILENCE] * 20

    assert segments_of(scores) == [
        approx(0.0, 20 * 0.032 + 0.1),
        approx(52 * 0.032 - 0.1, 72 * 0.032 + 0.1),
    ]


def test_scores_between_the_thresholds_neither_start_speech_nor_start_silence():
    # 0.4 is below the start threshold (0.5) but not below the end threshold (0.35).
    scores = [0.4] * 10 + [SPEECH] * 20 + [0.4] * 30 + [SILENCE] * 20

    assert segments_of(scores) == [approx(10 * 0.032 - 0.1, 60 * 0.032 + 0.1)]


def test_scores_exactly_at_the_thresholds():
    # 0.5 is speech (start is ">= 0.5"); 0.35 is not silence (silence is "below 0.35").
    assert segments_of([SILENCE] * 5 + [0.5] * 20 + [SILENCE] * 20) == [approx(5 * 0.032 - 0.1, 25 * 0.032 + 0.1)]
    assert segments_of([SPEECH] * 20 + [0.35] * 30, total_samples=50 * 512) == [approx(0.0, 50 * 0.032)]


def test_only_a_score_below_the_end_threshold_can_close_a_segment():
    # Silence begins at Frame 20. The 0.4 Frames after it don't reset it, but
    # (as in Silero) they can't close the segment either: only a Frame below 0.35 can.
    scores = [SPEECH] * 20 + [SILENCE] + [0.4] * 20
    assert segments_of(scores, total_samples=41 * 512) == [approx(0.0, 41 * 0.032)]

    # Speech comes back at Frame 41, so this is still one segment.
    scores = [SPEECH] * 20 + [SILENCE] + [0.4] * 20 + [SPEECH] * 20 + [SILENCE] * 20
    assert segments_of(scores) == [approx(0.0, 61 * 0.032 + 0.1)]


def test_a_score_at_the_start_threshold_resets_the_silence():
    scores = [SPEECH] * 20 + [SILENCE] * 10 + [0.5] + [0.4] * 10 + [SILENCE] * 20

    assert segments_of(scores) == [approx(0.0, 41 * 0.032 + 0.1)]


def test_segments_of_250_ms_or_less_are_dropped_longer_ones_kept():
    # 250 ms is 7.8 Frames: 7 Frames (224 ms) is dropped, 8 Frames (256 ms) is kept.
    too_short = [SILENCE] * 10 + [SPEECH] * 7 + [SILENCE] * 20
    just_long_enough = [SILENCE] * 10 + [SPEECH] * 8 + [SILENCE] * 20

    assert segments_of(too_short) == []
    assert segments_of(just_long_enough) == [approx(10 * 0.032 - 0.1, 18 * 0.032 + 0.1)]


def test_speech_still_going_at_end_of_file_ends_exactly_at_end_of_file():
    # 30 Frames, the last one only partly real audio: the file is 15260 samples.
    scores = [SILENCE] * 10 + [SPEECH] * 20

    assert segments_of(scores, total_samples=15260) == [approx(10 * 0.032 - 0.1, 15260 / 16000)]


def test_a_pause_shorter_than_500_ms_at_end_of_file_still_ends_at_end_of_file():
    scores = [SPEECH] * 20 + [SILENCE] * 5

    assert segments_of(scores, total_samples=25 * 512) == [approx(0.0, 25 * 0.032)]


def test_minimum_speech_also_applies_to_a_segment_closed_at_end_of_file():
    scores = [SILENCE] * 10 + [SPEECH] * 7  # 7 Frames (224 ms) to the end

    assert segments_of(scores, total_samples=17 * 512) == []


def test_finish_with_nothing_open_returns_nothing():
    scores = [SPEECH] * 20 + [SILENCE] * 20  # segment already ended at Frame 36

    assert segments_of(scores, total_samples=40 * 512) == [approx(0.0, 20 * 0.032 + 0.1)]


# "speech started" (Version 2): reported once, when a Frame scoring 0.5 or more
# takes the open segment past 250 ms, measured to the end of that Frame.


def started_frames(scores):
    segmenter = Segmenter()
    return [(i, e) for i, e in enumerate(map(segmenter.push, scores)) if isinstance(e, Started)]


def test_started_is_reported_on_the_speech_frame_that_passes_250_ms():
    # Speech from Frame 10. Frame 17 ends 8 Frames (256 ms) after the start; Frame 16 ends at 224 ms.
    scores = [SILENCE] * 10 + [SPEECH] * 20 + [SILENCE] * 20

    assert started_frames(scores) == [(17, Started(pytest.approx(10 * 0.032 - 0.1)))]


def test_a_100_ms_burst_followed_by_silence_reports_no_start():
    scores = [SILENCE] * 10 + [SPEECH] * 3 + [SILENCE] * 30

    assert started_frames(scores) == []


def test_silence_inside_a_segment_never_reports_a_start():
    # 5 speech Frames (160 ms), then a 6-Frame pause that would carry it past
    # 250 ms: no start until speech comes back at Frame 11.
    scores = [SPEECH] * 5 + [SILENCE] * 6 + [SPEECH] * 3 + [SILENCE] * 20

    assert [i for i, _ in started_frames(scores)] == [11]


def test_scores_between_the_thresholds_never_report_a_start():
    # 0.4 keeps the segment open, and it is kept in the end, but nothing announced it.
    scores = [SPEECH] * 3 + [0.4] * 20 + [SILENCE] * 20

    assert started_frames(scores) == []
    assert segments_of(scores) == [approx(0.0, 23 * 0.032 + 0.1)]


def test_start_is_reported_once_per_segment():
    scores = ([SPEECH] * 20 + [SILENCE] * 20) * 2

    assert [i for i, _ in started_frames(scores)] == [7, 47]
