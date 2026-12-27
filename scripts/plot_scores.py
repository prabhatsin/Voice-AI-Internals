"""Dev only: plot a WAV's waveform with each Frame's Speech Probability below it.

    uv run python scripts/plot_scores.py clip.wav            # opens a window
    uv run python scripts/plot_scores.py clip.wav -o out.png # saves instead
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vad.framing import FRAME_SIZE, Framer  # noqa: E402
from vad.model import Scorer  # noqa: E402
from vad.wav import SAMPLE_RATE, WavFormatError, read_wav  # noqa: E402

START_THRESHOLD = 0.5
END_THRESHOLD = 0.35

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"
SILENCE = "#eb6834"
SILENCE_BAND = "#fbe6dc"


def frame_scores(audio):
    scorer = Scorer()
    framer = Framer()
    return np.array([scorer.score(f) for f in framer.push(audio) + framer.flush()])


def silent_runs(silent):
    """(first, last + 1) Frame indexes of each run of silent Frames."""
    edges = np.diff(np.concatenate([[0], silent.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def plot(path, audio, probs):
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "grid.color": GRID,
        "font.size": 10,
    })
    fig, (wave_ax, prob_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(12, 5), height_ratios=[1, 1], layout="constrained"
    )
    fig.suptitle(Path(path).name, color=TEXT_PRIMARY, x=0.01, ha="left", fontsize=12)

    frame_seconds = FRAME_SIZE / SAMPLE_RATE
    silent = probs < END_THRESHOLD
    for first, last in silent_runs(silent):
        for ax in (wave_ax, prob_ax):
            ax.axvspan(first * frame_seconds, last * frame_seconds, color=SILENCE_BAND, linewidth=0)

    # Samples after the last full Frame have no score; they take the last Frame's colour.
    leftover = len(audio) - len(silent) * FRAME_SIZE
    last_silent = bool(silent[-1]) if len(silent) else False
    sample_silent = np.concatenate([np.repeat(silent, FRAME_SIZE), np.full(leftover, last_silent)])
    t = np.arange(len(audio)) / SAMPLE_RATE
    wave_ax.plot(t, np.where(sample_silent, np.nan, audio), color=SERIES, linewidth=0.6, label="speech")
    wave_ax.plot(t, np.where(sample_silent, audio, np.nan), color=SILENCE, linewidth=1.2, label="silence (< 0.35)")
    wave_ax.set_ylim(-1, 1)
    wave_ax.set_ylabel("Amplitude")
    legend = wave_ax.legend(loc="upper right", frameon=False, ncols=2, labelcolor=TEXT_SECONDARY)
    for handle in legend.legend_handles:
        handle.set_linewidth(3)

    # Each score covers its Frame, so draw it as a step held for 32 ms. A silent Frame's
    # flat part, and the edges going into and out of it, are drawn in the silence colour.
    frame_starts = np.arange(len(probs)) * frame_seconds
    flats = [[(x, p), (x + frame_seconds, p)] for x, p in zip(frame_starts, probs)]
    edges = [[(x, a), (x, b)] for x, a, b in zip(frame_starts[1:], probs[:-1], probs[1:])]
    edge_silent = silent[:-1] | silent[1:]
    colours = [SILENCE if s else SERIES for s in np.concatenate([silent, edge_silent])]
    prob_ax.add_collection(LineCollection(flats + edges, colors=colours, linewidths=2, capstyle="round"))
    for y, label in ((START_THRESHOLD, "start 0.5"), (END_THRESHOLD, "end 0.35")):
        prob_ax.axhline(y, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        prob_ax.annotate(label, (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                         textcoords="offset points", va="center", color=TEXT_SECONDARY)
    prob_ax.set_ylim(0, 1.02)
    prob_ax.set_ylabel("Speech Probability")
    prob_ax.set_xlabel("Time (s)")
    prob_ax.set_xlim(0, len(audio) / SAMPLE_RATE)

    for ax in (wave_ax, prob_ax):
        ax.grid(axis="y", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", help="16 kHz mono WAV file")
    parser.add_argument("-o", "--out", help="save to this image file instead of opening a window")
    args = parser.parse_args(argv)

    try:
        audio = read_wav(args.wav)
    except WavFormatError as e:
        print(e, file=sys.stderr)
        return 2

    fig = plot(args.wav, audio, frame_scores(audio))
    if args.out:
        fig.savefig(args.out, dpi=120)
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
