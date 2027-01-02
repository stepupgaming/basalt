# ZONOS3-Small

Zyphra's speech model, in both directions. Text to 44.1 kHz speech, in a voice of its own or one cloned from a recording, other
sounds from a description, and a recording carried on in its own sound. Sound to text: transcripts, with speakers and pauses if
asked, translations, descriptions of a sound, and chat about it.

## Pack

Built from Zyphra's NVFP4 checkpoint, the audio codec and the voice encoders included:

```
python tools/convert/convert.py --checkpoint DIR --decoder zac.gguf --codec-encoder ENCODER_DIR --out ZONOS3-Small-NVFP4.basalt
```

The experts keep the checkpoint's NVFP4 values. `zac.gguf` is the codec's decoder as a GGUF. `ENCODER_DIR` holds the codec's encoder,
Zyphra's `codec_encoder.safetensors` and `teacher.safetensors` (2.6 GB): going on from a recording and `history` turns with sound need
it, and are refused by a pack without it. It can be left out and added later:

```
python tools/convert/convert.py --codec-encoder ENCODER_DIR --into ZONOS3-Small-NVFP4.basalt --undo-dir DIR
```

## Running

One text to one WAV file:

```
basalt --model ZONOS3-Small-NVFP4.basalt --text "Hello there." --out hello.wav
basalt --model ZONOS3-Small-NVFP4.basalt --text-file chapter.txt --voice me.wav --voice-text "The words said in me.wav." --out chapter.wav
```

`--voice` takes a 44.1 kHz WAV file of 1 to 240 seconds, with `--voice-text` its words. Tags in brackets (`[laugh]`) reach the
model as written. Text is spoken in one take up to about 2,500 characters, two to three minutes of speech. A longer one is cut into
chunks at sentence ends, and without a voice the later chunks clone the first. Takes of over four minutes are not safe with this
model: 5,000 characters in one take lost their last 180 words, and sent piece by piece over the WebSocket they ended in the same
sentences said over and over.

One WAV file (44.1 kHz) to text, of any length, translated, or asked about:

```
basalt --model ZONOS3-Small-NVFP4.basalt --hear talk.wav
basalt --model ZONOS3-Small-NVFP4.basalt --hear talk.wav --translate French
basalt --model ZONOS3-Small-NVFP4.basalt --hear talk.wav --text "How many people speak?"
```

A recording (44.1 kHz WAV) carried on in its own sound; only the new part is written, 30 seconds at most. Needs the codec's
encoder in the pack:

```
basalt --model ZONOS3-Small-NVFP4.basalt --extend song.wav --out more.wav
```

`--language de` (or `pt-BR`, or `German`) has numbers, dates and abbreviations spelled out before they are spoken. That is done by
Zyphra's own library, zyphra-textnorm 0.3, built with its `capi` feature and put beside the program as `zyphra_textnorm.dll`
(Linux: `libzyphra_textnorm.so`). Without the library a request that names a language is refused; without a language the text is read
as typed. It reads 911 as a number, nine hundred and eleven.

As a server: `basalt serve ZONOS3-Small-NVFP4.basalt`. A speech model has a server of its own: it does not share an address
with other models, and it has no stats page. An unknown field is refused. One request is answered at a time and others wait, also
for a WebSocket's utterance that is still being typed. A client that hangs up ends its request.

| Route | |
| --- | --- |
| `POST /v1/audio/speech` | text to speech |
| `POST /v1/audio/generations` | a sound from a description (`prompt`, `seconds`) |
| `POST /v1/audio/continuations` | a sound file carried on in its own sound |
| `POST /v1/audio/transcriptions` | what is said in a sound file |
| `POST /v1/audio/translations` | the same in another `language` (default English) |
| `POST /v1/chat/completions` | chat with text and sound in, text out |
| `POST /v1/completions` | text goes on from a `prompt` |
| `GET`, `POST /v1/audio/voices`, `DELETE /v1/audio/voices/NAME` | voices kept by name |
| `WS /v1/audio/speech/stream` | text spoken while it is typed |
| `WS /v1/audio/transcriptions/stream` | sound written down while it is heard |

Sound files go in as WAV, and with `ffmpeg` on the server's PATH also as MP3, FLAC, Ogg, AAC, MP4 or WebM. Sound comes out as WAV or
PCM, and with `ffmpeg` in the other formats and rates.

### Speech

```
curl http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Hello there.", "response_format": "wav"}' -o hello.wav
```

| Field | |
| --- | --- |
| `input` | the text |
| `voice` | `"default"`, the name of a kept voice, or `{"audio": a sound file in base64, "text": its words}`, or a list of these, one a speaker. Any sample rate |
| `ref_audio`, `ref_text` | the same as one `voice` given as a sound |
| `references` | a list of further voices, for `[speaker:2]` and on |
| `history` | what was said before, for a fitting tone: a list of `{"text", "speaker", "audio"}`. `audio`, a sound file in base64, may be left out; it needs the codec's encoder in the pack, and `text` must be the words said in it, or the model stops at once. Now and then a take with such a sound leaves out its last sentence (4 of 42): ask again with another `seed` |
| `instructions` | how to say it: a string or a list |
| `reference_cfg`, `instruction_cfg`, `tag_cfg` | 1 to 5: how closely to keep to the voice, the instructions and the tags. Each one over 1 makes speech slower |
| `response_format` | `wav` (default), `pcm`, `mp3`, `opus`, `aac`, `flac` |
| `sample_rate` | 8000 to 48000; default 44100, and 48000 for `opus` |
| `stream`, `stream_format` | `stream: true` sends the sound as it is made (always so for `pcm`); `stream_format: "sse"` sends it as events, in base64 |
| `seed`, `temperature`, `top_k`, `top_p`, `repetition_penalty` | sampling. `top_p` is 0.5 by default, as in Zyphra's server |
| `max_frames` or `max_seconds`, `chunk_size`, `language`, `pauses` | the longest chunk in frames (15 a second) or seconds, the characters a chunk holds (2500; 1000 with a `*_cfg` over 1 and for Chinese, Japanese and Korean), the text's language (its numbers and dates are then spelled out, see above), `true` to let the model place pauses |

### Sounds

```
curl http://127.0.0.1:8080/v1/audio/generations -H "Content-Type: application/json" \
  -d '{"prompt": "A large dog barking twice, then growling", "seconds": 6}' -o dog.wav
```

`prompt` describes the sound; an empty one leaves it to the model. `seconds` is the wanted length. Up to 30 it is told to the model,
which learned from descriptions that state one, and the sound may then end a little earlier or later; above 30 it is only the limit.
`max_frames` or `max_seconds` set that limit by themselves (30 seconds without any of them). The sampling, format and `stream` fields
are as for speech. Zyphra's studio uses `temperature` 0.75 and `top_p` 0.69, and up to 1.0 and 0.9 for livelier sounds. Leave
`repetition_penalty` alone: at 1 the sounds go on too long and a quarter of them were close to silent.

### Going on from a recording

```
curl http://127.0.0.1:8080/v1/audio/continuations -F file=@song.mp3 -F max_seconds=20 -o more.wav
```

Form fields: `file`; `max_seconds` (30) or `max_frames`; `response_format`, `sample_rate`, `stream` and the sampling fields as for
speech. The answer holds the new sound alone, in one channel. It works for speech, music and other sounds, and takes no words: what
is said next is the model's own, and drifts into invented words. The model may also end the sound before `max_seconds`, music above all;
another `seed` gives another length.

### Transcription

```
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@talk.mp3 -F speaker_labels=true
```

Form fields: `file`; `prompt`, words or names that may come up; `instructions`; `speaker_labels` (`[speaker:1]`); `pauses`
(`[pause:0.85]`); `response_format` `json` or `text`; `stream`; `max_new_tokens` and the sampling fields. A sound over five minutes is
heard in windows. There are no word times.

### Chat

OpenAI's messages, with `input_audio` parts in user messages and a text answer; `logprobs`, `stream` and `stream_options` work, tools
do not. `"task": "caption"` describes the sound; on speech it may write down the words instead unless it is asked a question.
Temperature is 1 by default here, as in Zyphra's server.

### Voices

`POST /v1/audio/voices` takes a form: `audio_sample` (1 to 240 seconds), `name`, `consent` and `ref_text`, the words said in it. Voices
are files in the cache folder (`~/.cache/basalt/voices`) and outlive the server.

### WebSockets

The first message is `{"type": "session.config", ...}`, and `session.configured` answers it. For speech it holds the fields above but
`input`, and `lookahead` (0 to 3 words the voice waits for); then `{"type": "input.text", "text"}` as often as wanted and
`{"type": "input.done"}`. Back come `audio.start`, the sound in binary messages, `audio.done` and `session.done`. One utterance is one
take and is never cut, so send `input.done` every two to three minutes of speech and go on with the next one.

For transcription it holds `sample_rate` (16000), `chunk_seconds` (2), `max_seconds` (300) and `instructions`; the sound follows in
binary messages, 16-bit little-endian, one channel, then `input.done`. Back come `transcript.text.delta`, `transcript.text.done` and
`session.done`. Its `input_tokens` leave out the sound. `session.close` ends either.

## Architecture

The `zonos3` architecture (code in `src/models/zonos3`):

- **Layers:** 48, of which 36 are gated delta net layers and every fourth is full attention. Attention residuals: each half layer
  reads a learned mix of the earlier blocks' outputs.
- **Experts:** 256 a layer, top 8, in a latent width of 640; layer 0 is dense.
- **Audio:** 10 codebooks a frame, 15 frames a second, decoded to sound while the next frames are made.

## Memory

The experts a card cannot hold stay in page-locked RAM and are read over PCIe when they are routed to. All experts take
33.2 GB, so a 16 GB card needs about 23 GB of free RAM beside it. `data/profiles/zonos3-48x256.prof` ranks the experts by how
often speech routes to them, and the most used ones are placed on the card; `--expert-profile-save` makes a profile of your own.

## Speed

On an RTX 5060 Ti (16 GB), with a quarter of the experts on the card:

| | |
| --- | --- |
| Speech | 1.1 to 1.2 times real time |
| First sound, with a voice of about 8 seconds | 0.8 to 1.4 s |
| First sound, with a voice of 4 minutes | 9 s |
| Transcription | 3 to 5 times real time; 302 s of speech in 78 s |
| Text | 12 to 14 tokens a second |
| Load from an NVMe drive | 31 s |

## Limits

One card, one request at a time, 16,384 rows of context (text, voices and the chunk's own frames).

Sounds from a description depend on the sound. Zyphra trained for them but stopped before the end, and the codec has only ever learned
speech. A sound classifier recognised the dog in all 9 takes of our last test and the laughter in all 9; rain, waves, gravel, a door
and a café were rarely recognised, a piano sometimes. Other sampling settings did not change that.
