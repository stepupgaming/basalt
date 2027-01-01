# ZONOS3-Small

Zyphra's text-to-speech model: text in, 44.1 kHz speech out, in a voice of its own or one cloned from a recording. It does not
chat. Its server answers one endpoint, `POST /v1/audio/speech`.

## Pack

Built from Zyphra's NVFP4 checkpoint, the audio codec and the voice encoders included:

```
python tools/convert/convert.py --checkpoint DIR --out ZONOS3-Small-NVFP4.basalt
```

The experts keep the checkpoint's NVFP4 values.

## Running

One text to one WAV file:

```
basalt --model ZONOS3-Small-NVFP4.basalt --text "Hello there." --out hello.wav
basalt --model ZONOS3-Small-NVFP4.basalt --text-file chapter.txt --voice me.wav --voice-text "The words said in me.wav." --out chapter.wav
```

`--voice` takes a 44.1 kHz WAV file of 1 to 240 seconds, with `--voice-text` its words. Tags in brackets (`[laugh]`) reach the
model as written. A long text is cut into chunks at sentence ends; without a voice the later chunks clone the first.

As a server: `basalt serve ZONOS3-Small-NVFP4.basalt`. A speech model has a server of its own: it does not share an address
with other models, and it has no stats page.

```
curl http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Hello there.", "response_format": "wav"}' -o hello.wav
```

| Field | |
| --- | --- |
| `input` | the text |
| `voice` | `"default"`, or `{"audio": a WAV file in base64, "text": its words}`, or a list of these, one a speaker. Any sample rate |
| `instructions` | how to say it: a string or a list |
| `response_format` | `wav` (default), sent when it is complete, or `pcm`: 16-bit samples, sent as they are made |
| `seed`, `temperature`, `top_k`, `top_p`, `repetition_penalty` | sampling |
| `max_frames`, `chunk_size`, `language`, `pauses` | the longest chunk in frames (15 a second), the characters a chunk holds, the text's language, `true` to let the model place pauses |

One request is spoken at a time; others wait. A client that hangs up ends its request.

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
| Load from an NVMe drive | 31 s |

## Limits

One card, one request at a time, 16,384 rows of context (text, voices and the chunk's own frames).
