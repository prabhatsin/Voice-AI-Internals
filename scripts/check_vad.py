"""Build the test clips, then run SPEC.md's Check A and Check B and print the differences.

    uv run --group test python scripts/check_vad.py

Check A: our Speech Segments against the clips' true times (padded by 100 ms, clamped
         to the file). Same count, every boundary within 200 ms. Cough and keyboard
         clips are reported but never fail the run.
Check B: our Speech Segments against Silero's get_speech_timestamps on the same clips
         and samples/test.wav, both with the pinned ONNX model and the same settings.
         Same count, every boundary within 32 ms, compared in samples.

Exits 1 if anything fails. Differences are printed as ours minus theirs, in ms.
"""

import json
import sys
import tempfile
import wave
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_clips  # noqa: E402
from vad import segmenter  # noqa: E402
from vad.__main__ import main as vad_cli  # noqa: E402
from vad.detect import detect  # noqa: E402
from vad.model import MODEL_PATH  # noqa: E402
from vad.wav import FFMPEG_HINT, SAMPLE_RATE, read_wav  # noqa: E402

TEST_WAV = build_clips.ROOT / "samples" / "test.wav"
CHECK_A_LIMIT_SAMPLES = 3200  # 200 ms
CHECK_B_LIMIT_SAMPLES = 512  # 32 ms, one Frame


def ms(samples):
    return 1000 * samples / SAMPLE_RATE


def pad_and_clamp(speech, total):
    pad = SAMPLE_RATE * segmenter.PAD_MS // 1000
    return [(max(0, s - pad), min(total, e + pad)) for s, e in speech]


def compare(ours, theirs, limit):
    """A table row's last three cells, and whether the segments agree within limit samples."""
    counts = f"{len(ours)} / {len(theirs)}"
    if len(ours) != len(theirs):
        return False, (counts, "count differs", "FAIL")
    diffs = [(a[0] - b[0], a[1] - b[1]) for a, b in zip(ours, theirs)]
    ok = all(abs(d) <= limit for pair in diffs for d in pair)
    text = "  ".join(f"{ms(ds):+.0f}/{ms(de):+.0f}" for ds, de in diffs) or "-"
    return ok, (counts, text, "ok" if ok else "FAIL")


def silero_segments(audio):
    import torch
    from silero_vad.utils_vad import OnnxWrapper, get_speech_timestamps

    model = OnnxWrapper(str(MODEL_PATH), force_onnx_cpu=True)
    found = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        threshold=segmenter.START_THRESHOLD,
        neg_threshold=segmenter.END_THRESHOLD,
        min_silence_duration_ms=segmenter.MIN_SILENCE_MS,
        min_speech_duration_ms=segmenter.MIN_SPEECH_MS,
        speech_pad_ms=segmenter.PAD_MS,
        sampling_rate=SAMPLE_RATE,
        return_seconds=False,
    )
    return [(t["start"], t["end"]) for t in found]


def stereo_48k_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stereo_48k.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(np.zeros(2 * 48000, dtype=np.int16).tobytes())
        err = StringIO()
        with redirect_stderr(err):
            code = vad_cli([str(path)])
    return code == 2 and FFMPEG_HINT in err.getvalue()


def main():
    build_clips.main()
    rows = []
    failed = False

    if not TEST_WAV.exists():
        rows.append((TEST_WAV.name, "B silero", "-", "file missing", "FAIL"))
        failed = True
    clips = sorted(build_clips.CLIPS.glob("*.wav"))
    for wav in clips + ([TEST_WAV] if TEST_WAV.exists() else []):
        audio = read_wav(wav)
        ours = [(round(s.start * SAMPLE_RATE), round(s.end * SAMPLE_RATE)) for s in detect(audio)]

        truth_file = wav.with_suffix(".json")
        if truth_file.exists():
            truth = json.loads(truth_file.read_text())
            speech = [(round(t["start"] * SAMPLE_RATE), round(t["end"] * SAMPLE_RATE)) for t in truth["speech"]]
            ok, cells = compare(ours, pad_and_clamp(speech, len(audio)), CHECK_A_LIMIT_SAMPLES)
            if truth["known_limit"] and not ok:
                cells = (*cells[:2], "REPORTED (known limit)")
            else:
                failed |= not ok
            rows.append((wav.stem, "A truth", *cells))

        ok, cells = compare(ours, silero_segments(audio), CHECK_B_LIMIT_SAMPLES)
        rows.append((wav.stem, "B silero", *cells))
        failed |= not ok

    ok = stereo_48k_is_refused()
    rows.append(("48k stereo wav", "refused", "-", "exit 2 + ffmpeg hint" if ok else "not refused", "ok" if ok else "FAIL"))
    failed |= not ok

    print_table(("clip", "check", "segments ours / theirs", "start/end diff per segment (ms)", "result"), rows)
    print(f"\nCheck A limit {ms(CHECK_A_LIMIT_SAMPLES):.0f} ms, Check B limit {ms(CHECK_B_LIMIT_SAMPLES):.0f} ms. "
          "Diffs are ours minus theirs.")
    print("FAILED" if failed else "ALL PASSED")
    return 1 if failed else 0


def print_table(header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(row):
        return "  ".join(str(c).ljust(w) for c, w in zip(row, widths))

    print(line(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(line(r))


if __name__ == "__main__":
    sys.exit(main())
