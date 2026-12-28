import json
import wave

import numpy as np

from vad.__main__ import main


def write_wav(path, samples, rate=16000, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())


def test_a_file_with_no_speech_prints_an_empty_json_list(tmp_path, capsys):
    path = tmp_path / "silence.wav"
    write_wav(path, np.zeros(3 * 16000))

    code = main([str(path)])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == []


def test_a_48k_stereo_file_is_refused_with_the_ffmpeg_hint(tmp_path, capsys):
    path = tmp_path / "stereo.wav"
    write_wav(path, np.zeros(2 * 48000), rate=48000, channels=2)

    code = main([str(path)])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "ffmpeg -i in.wav -ar 16000 -ac 1 out.wav" in err
