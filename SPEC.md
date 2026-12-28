# Silero VAD — Version 1 Spec

Terms (Frame, Speech Segment, Speech Start, Speech End, User Turn) are defined in [GLOSSARY.md](./GLOSSARY.md).

## Scope

- **V1:** one WAV file in, a list of Speech Segment start and end times out.
- **Later (live mic):** audio conversion, padded segment audio for ASR, and SpeechStarted/SpeechEnded events.
- **Not in v1:** echo cancellation and a barge-in / `agent_speaking` flag. V1 is tested with headphones.
- **Speech End** only means speech stopped. For now the agent treats it as the end of a **User Turn**.

## Runtime

- Silero VAD v5 ONNX model, run with **onnxruntime** on CPU, one thread, one session per stream. The VAD must not depend on torch.
- Pin the `.onnx` model file version in the repo. Test-only dependencies: `silero-vad`, `torch` (and `torchaudio`, which silero-vad imports).

## Input

- 16 kHz mono WAV only. Any other format is refused with: `ffmpeg -i in.wav -ar 16000 -ac 1 out.wav`.
- The file is fed through in **Frames** of 512 samples (32 ms), the same way live audio will be. Input of any length is accepted; leftover samples carry over to the next push.
- Each Frame is scored together with the 64 samples before it, as Silero v5 requires.

## Detection settings

| Setting | Value | Notes |
|---|---|---|
| Start threshold | 0.5 | Speech Start when the probability is ≥ this |
| End threshold | 0.35 | Start threshold − 0.15; counts as silence below this |
| Minimum silence | 500 ms | Silence needed before a Speech End |
| Minimum speech | 250 ms | Shorter segments are dropped |
| Padding | 100 ms each side | Clamped to [0, end of file] |

- **Speech End time** = when the silence *began*, plus padding. The 500 ms affects only when the end is known, not the time reported.
- Speech still active at the end of the file: close the segment at the end of the file, then apply the minimum-speech rule.
- Segments are always ≥ 500 ms apart, so padding never makes them overlap and no merging is needed.

## State reset

- Reset model state at the start of each file (and later, each mic call).
- Never reset after a Speech End.

## Output

JSON to stdout, in seconds rounded to 3 decimals:

```json
[{"start": 0.640, "end": 2.310}]
```

## Testing

### Test clips (16 kHz mono, built automatically)

Nothing is recorded or labelled by hand. `scripts/build_clips.py` builds every clip from downloaded speech and noise (sources and licences in [samples/README.md](./samples/README.md)):

- "yes" and "no" from Google's mini_speech_commands; sentences from Mini LibriSpeech dev-clean-2 (short ones with no long pauses inside); "haan" from Piper Hindi TTS; cough and keyboard from ESC-50.
- Each piece of speech is trimmed at its edges by energy (not with Silero), then joined with exact silences and faint background noise.
- The true start and end of the speech in each clip is saved as JSON next to it.
- Clip 7 is two sentences from one speaker joined by exactly 300 ms of silence, standing in for one sentence with a pause (real pauses inside a sentence can't be timed without word alignments).

| # | Clip | Expected |
|---|---|---|
| 1 | Silence only | 0 segments |
| 2 | "yes" | 1 segment, not dropped |
| 3 | "no" | 1 segment, not dropped |
| 4 | "haan" | 1 segment, not dropped |
| 5 | Cough / keyboard clicks | 0 segments — **known-limit test: reported, never fails the run** |
| 6 | One sentence | 1 segment |
| 7 | Sentence with a ~300 ms mid-sentence pause | 1 segment (not split) |
| 8 | Two sentences ~1 s apart | 2 segments |
| 9 | Speech cut off at end of file | Last segment ends exactly at end of file |
| 10 | Speech starting in the first 50 ms | Start clamped to 0 |
| — | 48 kHz stereo WAV | Refused, with the ffmpeg hint |

Clips 2–4 check that the 250 ms minimum speech doesn't drop short answers.

### Check A — against the true times saved by the clip builder

- The true times are of the speech itself, so 100 ms padding (clamped to the file) is added to them before comparing.
- The segment count must match exactly.
- Every start and end must be within **200 ms**. Print the actual difference for every boundary so the tolerance can be tightened later.
- The cough and keyboard clips are reported but never fail the run.

**Known limit: soft word endings.** Silero can stop hearing a soft, fading word ending (like the "-er" of "suffer" in clip 10) before it really ends, so a Speech End can come up to about **200 ms** early. This is how the model scores, not the segment logic (Check B agrees to the sample), so it is recorded here rather than fixed.

### Check B — against Silero's `get_speech_timestamps`

- Called with the same settings as above (0.5 / 0.35 / 500 ms / 250 ms / 100 ms). Run with onnxruntime, not torch's JIT model.
- Run on every built clip and on `samples/test.wav`.
- Both sides use the pinned `models/silero_vad_v5.1.2.onnx` file, so only the logic differs.
- The segment count must match, and every time, compared in samples, must be within **32 ms** (512 samples, one Frame). Includes the cough and keyboard clips.
- Print the differences.

### Running the checks

`uv run --group test python scripts/check_vad.py` builds the clips (downloads are cached in the git-ignored `downloads/`), runs both checks and prints a table of differences.

### On a mismatch

Show the difference first. Don't change any logic until it has been reviewed.
