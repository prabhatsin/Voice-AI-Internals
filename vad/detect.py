"""Find the Speech Segments in a whole file's samples."""

from vad.framing import Framer
from vad.model import Scorer
from vad.segmenter import Segment, Segmenter


def detect(audio):
    """The Speech Segments in 16 kHz mono float samples, in order."""
    scorer, framer, segmenter = Scorer(), Framer(), Segmenter()
    found = [segmenter.push(scorer.score(f)) for f in framer.push(audio) + framer.flush()]
    found.append(segmenter.finish(len(audio)))
    return [s for s in found if isinstance(s, Segment)]
