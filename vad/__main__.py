"""Command line: python -m vad --scores file.wav"""

import argparse
import sys

from vad.framing import FRAME_SIZE, Framer
from vad.model import Scorer
from vad.wav import SAMPLE_RATE, WavFormatError, read_wav


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m vad")
    parser.add_argument("wav", help="16 kHz mono WAV file")
    parser.add_argument("--scores", action="store_true", help="print the Speech Probability of every Frame")
    args = parser.parse_args(argv)

    try:
        audio = read_wav(args.wav)
    except WavFormatError as e:
        print(e, file=sys.stderr)
        return 2

    scorer = Scorer()
    framer = Framer()
    for i, frame in enumerate(framer.push(audio) + framer.flush()):
        print(f"{i * FRAME_SIZE / SAMPLE_RATE:7.3f}s  {scorer.score(frame):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
