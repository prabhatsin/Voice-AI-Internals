"""Build the SPEC.md test clips from downloaded speech and noise. Nothing is recorded by hand.

    uv run python scripts/build_clips.py

Downloads are cached in downloads/ and clips are written to samples/clips/ (both
git-ignored). Each clip.wav gets a clip.json next to it holding the true start and
end of the speech in it, in seconds. Sources and licences: samples/README.md.

Speech pieces are trimmed at their edges by energy (not with Silero), scaled to one
loudness, and joined with exact silences. Faint noise is added over the whole clip.
"""

import json
import subprocess
import sys
import tarfile
import urllib.request
import wave
import zipfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "downloads"
CLIPS = ROOT / "samples" / "clips"
SAMPLE_RATE = 16000

SPEECH_COMMANDS_URL = "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
LIBRISPEECH_URL = "https://www.openslr.org/resources/31/dev-clean-2.tar.gz"
PIPER_VERSION = "1.9.2"
PIPER_VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/6992629d6fdfcf57cbf19cae34e747a532a390f6/"
    "hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx"
)
ESC50_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/"
ESC50_CLIPS = {"cough": "1-19111-A-24.wav", "keyboard": "1-137-A-32.wav"}

NOISE_DBFS = -60  # faint background noise, RMS
SPEECH_DBFS = -20  # every speech piece is scaled to this RMS
TRIM_DB = 35  # 10 ms blocks this far below the loudest block count as silence
MAX_INNER_PAUSE_S = 0.15  # a sentence with a longer quiet gap inside is not used
LEAD_IN_DB = 20  # clip 9: speech this close to its loudest block must come within...
LEAD_IN_S = 0.05  # ...this long of its start, so the true start is clear
BLOCK = SAMPLE_RATE // 100  # 10 ms


def download(url, dest):
    if not dest.exists():
        print(f"downloading {url}", file=sys.stderr)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(dest)
    return dest


def extracted(archive, marker):
    """Unpack archive into downloads/ once; return the path of the folder named marker."""
    folder = DOWNLOADS / marker
    if not folder.exists():
        print(f"unpacking {archive.name}", file=sys.stderr)
        if archive.suffix == ".zip":
            zipfile.ZipFile(archive).extractall(DOWNLOADS)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(DOWNLOADS, filter="data")
    return folder


def decode(path):
    """Any audio file as 16 kHz mono float samples, converted with ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def loud_blocks(audio, within_db=TRIM_DB):
    """True for each 10 ms block within within_db of the loudest block."""
    blocks = audio[: len(audio) // BLOCK * BLOCK].reshape(-1, BLOCK)
    db = 10 * np.log10(np.mean(blocks**2, axis=1) + 1e-12)
    return db > db.max() - within_db


def trim(audio):
    """The audio between its first and last loud 10 ms block, or None if it touches an edge.

    Speech running into the file's edge may have been cut off, so it isn't used.
    """
    loud = np.flatnonzero(loud_blocks(audio))
    first, last = loud[0], loud[-1]
    if first == 0 or last == len(audio) // BLOCK - 1:
        return None
    return audio[first * BLOCK : (last + 1) * BLOCK]


def longest_quiet_gap_s(piece):
    quiet = ~loud_blocks(piece)
    longest = run = 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    return longest * BLOCK / SAMPLE_RATE


def starts_loud(piece):
    """True if the piece has no quiet lead-in (a breath or lip noise before the first word).

    Judged by energy alone: a 10 ms block within LEAD_IN_DB of the loudest comes
    within the first LEAD_IN_S.
    """
    return bool(np.any(loud_blocks(piece, LEAD_IN_DB)[: round(LEAD_IN_S * SAMPLE_RATE / BLOCK)]))


def at_level(piece):
    return piece * (10 ** (SPEECH_DBFS / 20) / np.sqrt(np.mean(piece**2)))


def word_pieces(word, count):
    """count trimmed recordings of word from mini_speech_commands, each 0.3-0.9 s long."""
    folder = extracted(download(SPEECH_COMMANDS_URL, DOWNLOADS / "mini_speech_commands.zip"), "mini_speech_commands")
    found = []
    for path in sorted((folder / word).glob("*.wav")):
        piece = trim(decode(path))
        if piece is not None and 0.3 <= len(piece) / SAMPLE_RATE <= 0.9:
            found.append((at_level(piece), f"mini_speech_commands/{word}/{path.name}"))
            if len(found) == count:
                return found
    raise RuntimeError(f"not enough clean '{word}' recordings")


def sentence_pieces():
    """Trimmed short LibriSpeech sentences with no long pause inside, grouped by speaker."""
    folder = extracted(download(LIBRISPEECH_URL, DOWNLOADS / "dev-clean-2.tar.gz"), "LibriSpeech")
    by_speaker = {}
    for path in sorted((folder / "dev-clean-2").rglob("*.flac")):
        piece = trim(decode(path))
        if piece is None or not 1.5 <= len(piece) / SAMPLE_RATE <= 4.0:
            continue
        if longest_quiet_gap_s(piece) > MAX_INNER_PAUSE_S:
            continue
        name = f"LibriSpeech/{path.relative_to(folder).as_posix()}"
        by_speaker.setdefault(path.parts[-3], []).append((at_level(piece), name))
    return by_speaker


def haan_piece():
    """'haan' from Piper Hindi TTS. Generated once and cached, as Piper output varies run to run."""
    wav = DOWNLOADS / "piper" / "haan.wav"
    if not wav.exists():
        voice = download(PIPER_VOICE_URL, DOWNLOADS / "piper" / "hi_IN-pratham-medium.onnx")
        download(PIPER_VOICE_URL + ".json", DOWNLOADS / "piper" / "hi_IN-pratham-medium.onnx.json")
        subprocess.run(
            ["uvx", "--from", f"piper-tts=={PIPER_VERSION}", "piper", "-m", str(voice), "-f", str(wav)],
            input="हाँ".encode(), check=True, capture_output=True,
        )
    # Piper leaves a little silence at both ends, so its speech never touches an edge.
    return at_level(trim(decode(wav))), "piper/hi_IN-pratham-medium: हाँ"


class Pause(float):
    """Seconds of silence inside one stretch of speech: the pieces either side are one."""


def build(name, parts):
    """Join parts into one clip plus faint noise.

    parts is a list of seconds of silence (float or Pause) and speech pieces (arrays).
    Returns the audio and the true (start, end) of each stretch of speech, in samples.
    """
    audio, speech = [], []
    at = 0
    joins = False
    for part in parts:
        if isinstance(part, float):
            joins = isinstance(part, Pause)
            part = np.zeros(round(part * SAMPLE_RATE), dtype=np.float32)
        elif joins and speech:
            speech[-1] = (speech[-1][0], at + len(part))
        else:
            speech.append((at, at + len(part)))
        audio.append(part)
        at += len(part)
    audio = np.concatenate(audio)
    rng = np.random.default_rng(zlib.crc32(name.encode()))  # own seed: clips don't affect each other
    audio = audio + rng.normal(0, 10 ** (NOISE_DBFS / 20), len(audio)).astype(np.float32)
    return audio, speech


def save(name, audio, speech, sources, known_limit=False):
    CLIPS.mkdir(parents=True, exist_ok=True)
    samples = np.clip(np.round(audio * 32768), -32768, 32767).astype(np.int16)
    with wave.open(str(CLIPS / f"{name}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    truth = {
        "speech": [{"start": s / SAMPLE_RATE, "end": e / SAMPLE_RATE} for s, e in speech],
        "duration": len(samples) / SAMPLE_RATE,
        "known_limit": known_limit,
        "sources": sources,
    }
    (CLIPS / f"{name}.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False) + "\n")


def main():
    (yes, yes_src), = word_pieces("yes", 1)
    (no, no_src), = word_pieces("no", 1)
    haan, haan_src = haan_piece()

    # Two sentences from one speaker for the clips that join sentences, so they sound
    # like one person; the other clips take one sentence each from other speakers.
    by_speaker = sentence_pieces()
    speakers = sorted(by_speaker, key=lambda s: (-len(by_speaker[s]), s))
    pair_a, pair_b, *rest = speakers
    (s7a, s7a_src), (s7b, s7b_src) = by_speaker[pair_a][:2]
    (s8a, s8a_src), (s8b, s8b_src) = by_speaker[pair_b][:2]
    (s6, s6_src), (s10, s10_src) = by_speaker[rest[0]][0], by_speaker[rest[2]][0]
    # Clip 9 needs a sentence whose true start is clear, picked by energy.
    s9, s9_src = next(p for s in [rest[1], *rest[3:]] for p in by_speaker[s] if starts_loud(p[0]))

    # Clip 9 is cut off mid-speech: at a loud block 60% of the way through the sentence.
    loud = np.flatnonzero(loud_blocks(s9))
    cut = loud[np.searchsorted(loud, int(0.6 * len(loud_blocks(s9))))] * BLOCK + BLOCK // 2

    clips = {
        "01_silence": ([3.0], []),
        "02_yes": ([1.0, yes, 1.0], [yes_src]),
        "03_no": ([1.0, no, 1.0], [no_src]),
        "04_haan": ([1.0, haan, 1.0], [haan_src]),
        "06_sentence": ([1.0, s6, 1.0], [s6_src]),
        # Two sentences 300 ms apart stand in for one sentence with a 300 ms pause.
        "07_sentence_300ms_pause": ([1.0, s7a, Pause(0.3), s7b, 1.0], [s7a_src, s7b_src]),
        "08_two_sentences_1s_apart": ([1.0, s8a, 1.0, s8b, 1.0], [s8a_src, s8b_src]),
        "09_cut_off_at_end": ([1.0, s9[:cut]], [s9_src]),
        "10_starts_in_first_50ms": ([0.03, s10, 1.0], [s10_src]),
    }
    for name, (parts, sources) in clips.items():
        audio, speech = build(name, parts)
        save(name, audio, speech, sources)

    for name, file in ESC50_CLIPS.items():
        audio = decode(download(ESC50_URL + file, DOWNLOADS / "ESC-50" / file))
        save(f"05_{name}", audio, [], [f"ESC-50/audio/{file}"], known_limit=True)

    print(f"built {len(clips) + len(ESC50_CLIPS)} clips in {CLIPS.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
