# Voice Activity Detection

Decides when a user is speaking in an audio stream, using the Silero VAD model only, so a voice agent knows when speech starts and stops.

## Language

**Frame**:
A fixed block of 512 samples of 16 kHz mono audio (32 ms), the unit the model scores.
_Avoid_: Chunk, window, block

**Speech Probability**:
The model's score, from 0 to 1, that a single **Frame** contains speech.
_Avoid_: Confidence, VAD score

**Speech Segment**:
A stretch of audio, between a **Speech Start** and a **Speech End**, that the VAD judged to be speech.
_Avoid_: Utterance, turn, chunk

**Speech Start**:
The moment a **Speech Segment** begins, not the later moment the VAD becomes sure of it.
_Avoid_: Onset, trigger

**Speech End**:
The moment a **Speech Segment** finishes; it means only that speech stopped, not that the user is done talking.
_Avoid_: Endpoint, end of turn

**User Turn**:
Everything the user says before the agent replies. For now the agent treats each **Speech End** as the end of a **User Turn**, but the two are different concepts.
_Avoid_: Utterance, segment
