# Test audio

Nothing here is recorded or labelled by hand. `scripts/build_clips.py` downloads the sources below into `downloads/` and builds the SPEC.md test clips into `samples/clips/`. Both folders are git-ignored; run the script (or `scripts/check_vad.py`, which runs it first) to recreate them.

Each `clips/NN_name.wav` (16 kHz mono) has a `clips/NN_name.json` next to it with the true start and end of the speech in seconds, the clip's length, and which source files it was built from.

## How the clips are built

- Speech pieces are trimmed at their edges by energy: the first and last 10 ms block within 35 dB of the piece's loudest block. Silero is not used.
- Each piece is scaled to −20 dBFS RMS and joined with exact silences. Gaussian noise at −60 dBFS RMS is added over the whole clip, seeded from the clip's name.
- Sentences are 1.5–4 s long after trimming, with no quiet gap longer than 150 ms inside.
- Clip 7 (a sentence with a ~300 ms pause) is two sentences from one speaker joined by 300 ms of silence. Its truth is one stretch of speech.
- Clip 9 is a sentence cut off at a loud point 60% of the way through. Its sentence must also have no quiet lead-in (a breath before the first word): a 10 ms block within 20 dB of the loudest must come in its first 50 ms. This is judged by energy, not by Silero.
- The cough and keyboard clips are the ESC-50 files converted with ffmpeg, without changes.

## Sources and licences

| Used for | Source | Licence |
|---|---|---|
| "yes", "no" | Google [mini_speech_commands](http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip), a subset of Speech Commands (Warden, 2018) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Sentences | [Mini LibriSpeech](https://www.openslr.org/31/) `dev-clean-2`, from LibriSpeech (Panayotov et al., 2015), read LibriVox audiobooks | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| "haan" (हाँ) | Generated with [Piper](https://github.com/OHF-Voice/piper1-gpl) `piper-tts==1.9.2` and the [hi_IN-pratham-medium](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/hi/hi_IN/pratham/medium) voice. Generated once and cached in `downloads/piper/haan.wav`, as Piper's output changes from run to run | Voice repository: MIT. The voice's training data: [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/) (see its MODEL_CARD) |
| Cough | [ESC-50](https://github.com/karolpiczak/ESC-50) (Piczak, 2015) at commit `33c8ce9`, `audio/1-19111-A-24.wav`, from [cough1.aiff](http://www.freesound.org/people/Fratz/sounds/19111/) by Fratz | Dataset: [CC BY-NC 3.0](http://creativecommons.org/licenses/by-nc/3.0/). Clip: CC BY |
| Keyboard | ESC-50, same commit, `audio/1-137-A-32.wav`, from [keyboard-typing.wav](http://www.freesound.org/people/Anton/sounds/137/) by Anton | Dataset: CC BY-NC 3.0. Clip: CC BY |

Because of the NC (non-commercial) terms on ESC-50 and the Piper voice's data, the built clips are for testing only and are not committed.

`test.wav` is not built by the script. Check B also runs on it.
