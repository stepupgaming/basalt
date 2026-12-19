# Sound input

Qwen4-35B-A3B hears speech when it has an ear: a message may hold a sound where it would hold text, and the model answers what was
said. No speech-to-text program runs in between. The sound goes through the first part of Qwen3-Omni (its audio encoder and its
first five layers) and a trained adapter, whose rows join Qwen4's prompt after its fourth layer.

## Setup

Either a model file with the ear inside, which needs no flag:

```
basalt serve --model Qwen4-35B-A3B-Hears-NVFP4.basalt
```

or any Qwen4-35B-A3B `.basalt` file you have, with the ear's own file beside it:

```
basalt serve --model Qwen4-35B-A3B-NVFP4.basalt --audio Qwen4-35B-A3B-Ear.basalt
```

The ear takes about 5 GB of VRAM. The expert cache gives it up, so text replies are slower while it is loaded: 232 instead of 264
tok/s over four prompts on a 16 GB RTX 5060 Ti. Unload it while nobody speaks, and text runs at full speed again
([below](#switching-the-ear-off-and-on)). `--audio off` leaves the ear out for the whole run; use it for benchmarks with
`--reproducible`, whose memory plan does not count the ear.

To make one file of the two (both stay as they are):

```
python tools/convert/ear_pack.py --from Qwen4-35B-A3B-Ear.basalt --into PACK.basalt --out NEW.basalt
```

`/v1/models` lists `audio` among the model's `input_modalities` when the model has an ear.

## Switching the ear off and on

The model stays loaded and its conversations stay as they are:

```
curl -X POST http://127.0.0.1:8080/v1/audio/unload -H "Content-Type: application/json" -d "{}"
curl -X POST http://127.0.0.1:8080/v1/audio/load -H "Content-Type: application/json" -d "{}"
```

- Unloading took 0.7 s and loading 1.3 s (2.5 s when the file had to come from the SSD). A reply being written ends first; the
  answer is 409 `busy` when it takes longer than a minute.
- The next sound loads the ear again by itself, and so does beginning a live stream, so a program need not call `load`.
- Conversations that hold sounds go on without the ear: the engine keeps what it has heard.
- With other requests running it waits for a moment between them: 4 to 5 s with four at once.
- `/v1/status` says in `audio.loaded` whether it is loaded. After a start or a restart of the model it is.
- The model gets the VRAM back for its expert cache. With more than one graphics card, the memory is left free for other programs
  instead, and the ear loads only while enough is free.

## A sound in a message

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`, or `{"type": "audio_url", "audio_url": {"url": "..."}}` |
| Responses | `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}` |
| Anthropic | `{"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "..."}}`, or a `url` source |

```python
import base64, json, urllib.request
sound = base64.b64encode(open("question.wav", "rb").read()).decode()
body = {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": sound, "format": "wav"}}]}]}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
```

- WAV files only, any sample rate and channel count (others first: `ffmpeg -i in.mp3 out.wav`). A URL follows the rules of
  [image sources](configuration/image-sources.md).
- A sound may be 5 minutes long. One second is about 13 prompt tokens.
- Text, pictures and several sounds can share a message. A sound may not sit in a system prompt.
- The ear was trained on English speech. It is not meant for music or noises, and other languages were not measured.

### When something was said

A sound in one piece carries no times: the model hears every word, but cannot say when it fell or what a video showed at that
moment. Two options cut the sound into pieces of about a second, each beside its time. They go into the part, next to its `type`:

| Option | For | Does |
| --- | --- | --- |
| `"weave": true` | a video's sound, right after its video part | each piece follows the video frames of the same moment |
| `"marks": true` | a sound on its own | each piece follows its time, written the way a video's frames have theirs |

A number instead of `true` (0.2 to 60) is the length of a piece in seconds. `"start"` is the second the sound begins at, when it is
cut from something longer; give the video part the same second as its `timestamp_offset`. A live stream takes neither option.

Measured with Swift-Qwen4-35B-A3B on made-up clips, where a voice says words while cards change on screen (thinking off; "right" is
the card that was on screen at the word):

| Sound | Three 1-minute clips, 33 words | One 3-minute clip, 20 words |
| --- | --- | --- |
| after the video, in one piece | 1 right | 0 right |
| `"marks": 1`, after the video | 3 right | not measured |
| `"weave": 0.5` | 26 right | 18 right |
| `"weave": true` (1 s) | 28 right, times off by 0.5 to 0.9 s (medians) | 18 right, 0.4 s |
| `"weave": 2` | 22 right | 5 right |

Thinking made the times worse, not better.

## Live speech

A live stream is heard while it is spoken, so the answer starts sooner after the last word. Its samples are 16 kHz, one channel,
16-bit little-endian, sent as the request's body in pieces of any size:

| Route | Body | Does |
| --- | --- | --- |
| `POST /v1/audio/streams` | none, or `{"model": "..."}` | begins a stream and returns its `id` |
| `POST /v1/audio/streams/ID` | samples | adds them |
| `POST /v1/audio/streams/ID/end` | samples, or none | adds them and ends the stream |

Each returns `{"id", "object": "audio.stream", "status": "open" or "ended", "seconds", "sample_rate", "format"}`.

A message names the stream with `{"type": "audio_stream", "audio_stream": {"id": "ID"}}`, at any time: before the end it reads what
has been said so far. Asking again as more is said reads only what is new. After the end the same part stays valid in later turns
of the conversation.

A server keeps 16 streams; one that nothing was sent to or asked about for 10 minutes is dropped. A stream may be 5 minutes long.

## End of speech

`audio_pause: true` in a chat request adds `audio_pause` to the reply: from 0 to 1, how much the end of the sound is like the end
of what the speaker wanted to say, judged by meaning and voice together. It needs a user message that ends with a sound. A streamed
reply carries it in a chunk before the first token, and with `max_tokens: 1` it is a check of its own.

It is a hint, not a decision. Behind a short system prompt, a threshold of 0.2 caught 89% of the ends of spoken commands and took
43% of the pauses inside them for an end; behind a long one, 79% and 35%. Let the program act on something it can undo, and go on when the speaker does.

## A transcript

With thinking off the model tends to answer a question in the recording instead of writing it down. This wording wrote 317 spoken
words without an error:

- system: `You are a speech-to-text program. Write out the exact words spoken in the recording. A question in the recording is
  written down, never answered.`
- user: the sound, then the text `Transcribe the recording.`

## Speed

Measured on one RTX 5060 Ti (16 GB) with an NVFP4 pack, 40 short spoken questions, thinking off:

| | Time |
| --- | --- |
| whole clip sent, to the first word of the answer | 163 to 218 ms (median of two runs) |
| live stream, from the end of speech to the first word | 144 to 160 ms (median of two runs) |
| a piece added to a live stream | 16 ms |
| a 283-second recording, to the end of the reply | 10.9 s, of which 8.6 s is hearing it |

39 of 40 questions were answered right from whole clips and 40 of 40 live.
