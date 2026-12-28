# Silero VAD — Spec (Versions 1 and 2)

Terms (Frame, Speech Segment, Speech Start, Speech End, User Turn) are defined in [GLOSSARY.md](./GLOSSARY.md).

## Scope

- **V1:** one WAV file in, a list of Speech Segment start and end times out.
- **V2 (live mic):** the terminal prints "speech started" and "speech ended" as they happen. See [Version 2 — Live mic](#version-2--live-mic).
- **Later:** audio conversion, padded segment audio for ASR, echo cancellation and a barge-in / `agent_speaking` flag. V1 and V2 are tested with headphones.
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

## Version 2 — Live mic

### Command

- `python -m vad --mic` reads the system's default mic. There is no option to choose a device.
- Audio is read with `sounddevice` (on top of PortAudio) as 16 kHz mono. If the mic can't give that, the program refuses to start with a clear message, the same way a wrong WAV is refused.
- The model never runs inside the `sounddevice` callback. The callback only puts each block of audio in a queue; the main loop takes blocks from the queue and scores them.
- A new Scorer (fresh model state) is used for each mic session. The Framer and Scorer are reused unchanged.

### Output

One plain line per event on stdout, times in seconds from when the mic opened, rounded to 3 decimals:

```
speech started 1.240
speech ended 3.010
```

- **speech started** prints only when a Frame scoring 0.5 or more takes the open Speech Segment past the 250 ms minimum speech (measured from the Speech Start to the end of that Frame). Time spent in silence never triggers it: a 100 ms burst followed by silence prints nothing. The time printed is the padded **Speech Start**, not the moment it was printed.
- Because of this, every "started" is followed by an "ended", and short noises (a click, a short cough) print nothing. A longer cough can still count as speech, as in V1 (see the cough clip in the V1 results).
- **speech ended** uses the same rules and padding as V1.
- If a Speech Segment ends that was never announced, both lines are printed together, so the live output always matches the WAV output. This happens when the session stops (see [Stopping](#stopping)) and also when speech carries on only with scores between 0.35 and 0.5, which keep a segment open without announcing it.
- Times are worked out by counting samples, exactly as for a file.
- Every line is flushed as soon as it is printed.

### Segmenter change

- The Segmenter must also report the moment a Frame scoring 0.5 or more takes an open Speech Segment past the minimum speech, so "started" can be printed. Today it only reports when a segment ends.
- Its rules don't change, so V1's output and Checks A and B stay the same.

### Stopping

- Ctrl+C stops the program. Audio already queued is scored, then the session is finished exactly like the end of a file: the leftover partial Frame is scored and the Segmenter's `finish()` closes any open Speech Segment at the time Ctrl+C was pressed.
- If "speech started" was printed, `speech ended <time>` follows. If `finish()` returns a Speech Segment that was never announced, both `speech started` and `speech ended` are printed, so the live and WAV results still match. The last, zero-padded Frame never announces a segment by itself, because `finish()` may still drop it as too short.
- Then the program exits cleanly with no traceback.

### Dropped audio

- If `sounddevice` reports that audio was dropped, print a one-line warning to stderr and keep going. Times are not corrected.

### Testing

- **Automated:** feed every built clip and `samples/test.wav` to the live code in mic-sized blocks. The Speech Segments it reports must be identical to what `python -m vad file.wav` finds.
- **Automated:** a 100 ms burst followed by silence prints nothing; silence after speech never triggers "speech started"; a segment that `finish()` returns without having been announced prints both lines.
- **Manual:** say a few sentences into the headset and check the printed lines look right.

### Not in V2

Audio conversion, saving segment audio for ASR, echo cancellation, barge-in, and choosing a device.
