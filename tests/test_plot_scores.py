import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import plot_scores  # noqa: E402


def test_plots_a_file_that_is_not_a_whole_number_of_frames():
    # 1100 samples: 2 full Frames and 76 samples, which get a third, padded Frame.
    audio = np.random.default_rng(0).uniform(-0.1, 0.1, 1100).astype(np.float32)

    fig = plot_scores.plot("clip.wav", audio, plot_scores.frame_scores(audio))

    wave_ax = fig.axes[0]
    assert all(len(line.get_xdata()) == 1100 for line in wave_ax.get_lines())
