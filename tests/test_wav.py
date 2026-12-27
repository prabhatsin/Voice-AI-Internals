import wave

import numpy as np
import pytest

from vad.wav import WavFormatError, read_wav

FFMPEG_HINT = "ffmpeg -i in.wav -ar 16000 -ac 1 out.wav"


def write_wav(path, samples, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


def test_reads_16k_mono_wav_as_floats_between_minus_one_and_one(tmp_path):
    path = tmp_path / "ok.wav"
    write_wav(path, np.array([0, 16384, -32768, 32767], dtype=np.int16))

    audio = read_wav(path)

    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, [0.0, 0.5, -1.0, 32767 / 32768])


@pytest.mark.parametrize(
    "rate, channels, width",
    [(48000, 2, 2), (48000, 1, 2), (16000, 2, 2), (16000, 1, 4)],
    ids=["48k-stereo", "48k-mono", "16k-stereo", "16k-mono-32bit"],
)
def test_refuses_other_formats_with_ffmpeg_hint(tmp_path, rate, channels, width):
    path = tmp_path / "bad.wav"
    dtype = np.int16 if width == 2 else np.int32
    write_wav(path, np.zeros(1600 * channels, dtype=dtype), rate, channels, width)

    with pytest.raises(WavFormatError, match=FFMPEG_HINT):
        read_wav(path)


def test_refuses_a_file_that_is_not_a_wav_with_ffmpeg_hint(tmp_path):
    path = tmp_path / "song.wav"
    path.write_bytes(b"ID3 this is really an mp3")

    with pytest.raises(WavFormatError, match=FFMPEG_HINT):
        read_wav(path)
