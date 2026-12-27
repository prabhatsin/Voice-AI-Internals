"""Score Frames with the pinned Silero v5 ONNX model (onnxruntime, CPU, one thread)."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from vad.wav import SAMPLE_RATE

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "silero_vad_v5.1.2.onnx"


class Scorer:
    """One per stream. Keeps the model's memory between Frames until reset()."""

    def __init__(self, model_path=MODEL_PATH):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def score(self, frame_with_context):
        """Speech Probability (0 to 1) for one Frame given with its 64 context samples."""
        x = np.asarray(frame_with_context, dtype=np.float32)[np.newaxis, :]
        prob, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        return float(prob[0, 0])
