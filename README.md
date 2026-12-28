# VAD

Finds where people speak in a WAV file or, live, from the microphone. You give it a 16 kHz mono WAV, and it prints the start and end time of each stretch of speech (a Speech Segment), in seconds. With `--mic` it prints "speech started" and "speech ended" as they happen.

It uses the Silero VAD v5 model (the pinned file `models/silero_vad_v5.1.2.onnx`), run with onnxruntime on the CPU. It does not need torch. Audio is read in Frames of 512 samples (32 ms), the same way for a file and for the mic.

See [SPEC.md](./SPEC.md) for the full rules and [GLOSSARY.md](./GLOSSARY.md) for the terms.

## Install

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

## Run

```sh
uv run python -m vad file.wav
```

```json
[{"start": 0.64, "end": 2.31}]
```

It prints `[]` when there is no speech. To see the model's score for every Frame, add `--scores`.

Only 16 kHz mono 16-bit WAV is accepted. Anything else is refused with the command to convert it:

```sh
ffmpeg -i in.wav -ar 16000 -ac 1 out.wav
```

### Live mic

```sh
uv run python -m vad --mic
```

```
speech started 1.240
speech ended 3.010
```

It reads the system's default mic (PortAudio must be installed) until you press Ctrl+C. Times are in seconds from when the mic opened, padded the same way as for a file. "speech started" prints once a Frame scoring 0.5 or more takes the speech past 250 ms, so short noises print nothing. If a segment ends without having been announced, for example when you press Ctrl+C, both lines print together. A file fed through the live code in small blocks gives exactly the same segments as `python -m vad file.wav`.

## Settings

| Setting | Value | What it does |
|---|---|---|
| Start threshold | 0.5 | A Frame scoring 0.5 or more starts speech. |
| End threshold | 0.35 | A Frame scoring below 0.35 counts as silence. Scores in between don't start speech or count as silence. |
| Minimum silence | 500 ms | Speech ends only after this much silence. The end time reported is when the silence began, not 500 ms later. |
| Minimum speech | 250 ms | Segments this short or shorter are dropped. |
| Padding | 100 ms | Added before and after each segment, but never before 0 or past the end of the file. |

The settings are in `vad/segmenter.py`.

## Checks

```sh
uv run --group test python scripts/check_vad.py
```

This command:
1. Downloads the speech and noise sources into `downloads/` (about 770 MB the first time).
2. Builds the test clips into `samples/clips/`. Nothing is recorded or labelled by hand; [samples/README.md](./samples/README.md) lists the sources and licences.
3. Runs two checks and prints a table of differences. The script exits with code 1 if anything fails.

- **Check A** compares the VAD with the true speech times saved by the clip builder, plus 100 ms padding. The number of segments must match, and every time must be within 200 ms.
- **Check B** compares the VAD with Silero's own `get_speech_timestamps`, using the same model file and settings. The number of segments must match, and every time must be within 32 ms (one Frame).

The checks also run on `samples/test.wav`, which must be present. Check B needs silero-vad and torch, which are only in the `test` dependency group.

## Results

Differences are the VAD's time minus the true time (A) or Silero's time (B), in ms, as start/end.

| Clip | Check A | Check B |
|---|---|---|
| Silence only | 0 segments, ok | ok |
| "yes" | −8 / +54, ok | 0 / 0 |
| "no" | −8 / −4, ok | 0 / 0 |
| "haan" | +56 / +42, ok | 0 / 0 |
| Cough | 1 segment instead of 0, reported (known limit) | 0 / 0 |
| Keyboard | 0 segments, ok | ok |
| One sentence | −8 / −8, ok | 0 / 0 |
| Sentence with a 300 ms pause | +24 / +32, one segment, ok | 0 / 0 |
| Two sentences 1 s apart | +24 / +36 and −4 / +36, ok | 0 / 0 |
| Speech cut off at end of file | +24 / 0, ok | 0 / 0 |
| Speech starting in the first 50 ms | 0 / −198, ok | 0 / 0 |
| samples/test.wav (7 segments) | no true times | 0 / 0 for all |
| 48 kHz stereo WAV | refused with the ffmpeg hint | |

Check B matches Silero to the sample on every clip, so the segment logic follows Silero's rules exactly. The differences in Check A come from the model's scores, not from the logic.

## Known limits

- **Coughs can count as speech.** The model scores a cough as speech, so it becomes a segment. Silero's own function does the same.
- **Soft word endings can be cut early.** A fading ending, like the "-er" of "suffer", can end the segment up to about 200 ms before the sound really stops. The speech-starting-in-the-first-50-ms clip passes Check A with only 2 ms to spare because of this.
- **No echo cancellation.** It is tested as if the user wears headphones; the agent's own voice from a speaker would count as speech.
- **Speech End is not end of turn.** A Speech End only means speech stopped. For now the agent treats it as the end of the user's turn.
