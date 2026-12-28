"""Command line: python -m vad file.wav  (--scores to see every Frame's score, --mic for the live mic)"""

import argparse
import json
import sys

from vad.detect import detect
from vad.framing import FRAME_SIZE, Framer
from vad.live import run_mic
from vad.model import Scorer
from vad.wav import SAMPLE_RATE, WavFormatError, read_wav


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m vad")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("wav", nargs="?", help="16 kHz mono WAV file")
    source.add_argument("--mic", action="store_true", help="print speech started / ended live from the default mic")
    parser.add_argument("--scores", action="store_true", help="print the Speech Probability of every Frame")
    args = parser.parse_args(argv)

    if args.mic:
        if args.scores:
            parser.error("--scores works only with a WAV file")
        return run_mic()

    try:
        audio = read_wav(args.wav)
    except WavFormatError as e:
        print(e, file=sys.stderr)
        return 2

    if args.scores:
        scorer = Scorer()
        framer = Framer()
        for i, frame in enumerate(framer.push(audio) + framer.flush()):
            print(f"{i * FRAME_SIZE / SAMPLE_RATE:7.3f}s  {scorer.score(frame):.3f}")
        return 0

    segments = [{"start": round(s.start, 3), "end": round(s.end, 3)} for s in detect(audio)]
    print(json.dumps(segments))
    return 0


if __name__ == "__main__":
    sys.exit(main())
