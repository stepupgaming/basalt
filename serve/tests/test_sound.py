"""Sound input: WAV files, live streams, the prompt's sound tokens, the pause reading, and the refusals."""
from __future__ import annotations

import base64
import io
import json
import struct
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import sound_text  # noqa: E402
from serve.engine import sound  # noqa: E402
from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import media_of, openai_to_messages  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.models.qwen4 import Qwen4  # noqa: E402
from serve.prompt import AUDIO_KEY  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

PAD = "<|audio_pad|>"
PAD_ID = 256 + len(ByteTokenizer.SPECIALS) + 1
STREAMS = "/v1/audio/streams"


def wav(seconds=0.5, rate=16000, channels=1, value=1000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(struct.pack("<h", value) * int(seconds * rate) * channels)
    return out.getvalue()


def part(data: bytes, form="wav") -> dict:
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": form}}


class EarTokenizer(ByteTokenizer):
    """ByteTokenizer that knows the sound tokens."""
    SPECIALS = [*ByteTokenizer.SPECIALS, "<|audio_start|>", PAD, "<|audio_end|>", "<think>", "</think>",
                "<tool_call>", "</tool_call>"]


class EarEngine(MockEngine):
    """MockEngine with an ear: one row per 100 ms, the commands recorded."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.info = {"audio": 1, "audio_pause": 1}
        self.gen, self.asleep, self.heard, self.commands, self.lose = 1, False, b"", [], 0
        self.on, self.known, self.busy, self.full = True, set(), 0, False

    def alive(self):
        return True

    def sound(self, word, pcm=b""):
        self.commands.append(word)
        if word in ("LOAD", "UNLOAD") and self.busy:
            self.busy -= 1
            raise ValueError("the sound could not be read: not while batch slots are decoding")
        if word == "LOAD" and self.full:
            raise ValueError("the sound could not be read: the ear needs 5000 MiB of VRAM and 100 are free")
        if word in ("LOAD", "UNLOAD"):
            self.on = word == "LOAD"
            return word.lower() + "ed", 0
        if not self.on and not (word == "CLIP" and pcm in self.known):
            raise ValueError("the sound could not be read: the ear is not loaded")
        if word == "CLIP":
            self.known.add(pcm)
        if word == "BEGIN":
            self.heard = b""
        elif word == "PUSH":
            self.heard += pcm
        got = pcm if word == "CLIP" else self.heard
        return f"{word.lower()}{len(got)}", max(1, len(got) // 3200)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if sampling.get("audio_pause") and stamps is not None:
            stamps["pause"] = 0.75
        yield from super().generate(ids, max_new, sampling, cancel, embeddings, session, stamps)


class Wav(unittest.TestCase):
    def test_rates_and_channels_become_the_ears_samples(self):
        for rate, channels in ((16000, 1), (44100, 2), (48000, 1), (8000, 2)):
            got = np.frombuffer(sound.read_wav(wav(1.0, rate, channels)), "<i2")
            self.assertEqual(len(got), 16000)
            self.assertLess(abs(int(np.median(got)) - 1000), 12, (rate, channels))

    def test_a_tone_keeps_its_pitch(self):
        rate = 44100
        x = (np.sin(2 * np.pi * 440 * np.arange(rate) / rate) * 8000).astype("<i2").tobytes()
        head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(x), b"WAVE", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16,
                           b"data", len(x))
        got = np.frombuffer(sound.read_wav(head + x), "<i2").astype(float)
        self.assertEqual(int(np.argmax(np.abs(np.fft.rfft(got)))), 440)

    def test_other_sample_formats(self):
        for kind, bits, body in ((3, 32, np.full(800, 0.5, "<f4").tobytes()), (1, 32, np.full(800, 1 << 30, "<i4").tobytes()),
                                 (1, 24, b"\x00\x00\x40" * 800), (1, 8, b"\xc0" * 800)):
            head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 0, b"WAVE", b"fmt ", 16, kind, 1, 16000, 0, bits // 8, bits,
                               b"data", len(body))
            got = np.frombuffer(sound.read_wav(head + body), "<i2")
            self.assertEqual((len(got), int(got[400])), (800, 16384), (kind, bits))

    def test_refusals_say_what_to_send(self):
        for data, why in ((b"ID3" + b"x" * 50, "WAV"), (wav(0.0), "empty"), (b"RIFF\0\0\0\0WAVE", "no samples"),
                          (wav(301, 8000), "5 minutes")):
            with self.assertRaisesRegex(ValueError, why):
                sound.read_wav(data)


class Api(unittest.TestCase):
    ear = True

    def setUp(self):
        self.tok = EarTokenizer()
        self.engine = (EarEngine if self.ear else MockEngine)(self.tok, "</think>\n\nhello", max_context=4096)
        dialect = Qwen4()
        self.svc = Service(self.engine, self.tok, dialect.template(""), dialect=dialect)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body, raw=False):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, r.read().decode() if raw else json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def ask(self, *content, **more):
        return self.post("/v1/chat/completions", {"model": "basalt", "max_tokens": 8, **more,
                                                  "messages": [{"role": "user", "content": list(content)}]},
                         raw=bool(more.get("stream")))


class Requests(Api):
    def test_a_clip_fills_its_rows(self):
        code, r = self.ask(part(wav(0.5)), {"type": "text", "text": "what was said?"})
        self.assertEqual(code, 200, r)
        ids, sampling = self.engine.requests[-1]
        self.assertEqual(ids.count(PAD_ID), 5)
        self.assertEqual(sampling[AUDIO_KEY].handles, ["clip16000"])
        self.assertNotIn("audio_pause", r)

    def test_two_sounds_keep_their_order(self):
        self.assertEqual(self.ask(part(wav(0.3)), {"type": "text", "text": "then"}, part(wav(0.2)))[0], 200)
        ids, sampling = self.engine.requests[-1]
        self.assertEqual((ids.count(PAD_ID), sampling[AUDIO_KEY].handles), (5, ["clip9600", "clip6400"]))

    def test_a_text_request_after_a_sound_has_none(self):
        self.ask(part(wav()))
        self.ask({"type": "text", "text": "hi"})
        self.assertIsNone(self.engine.requests[-1][1].get(AUDIO_KEY))

    def test_written_sound_tokens_are_text(self):
        mark = "<|audio_start|>" + PAD
        self.assertEqual(self.ask({"type": "text", "text": mark}, part(wav()), **{AUDIO_KEY: "x"})[0], 200)
        ids, sampling = self.engine.requests[-1]
        self.assertEqual((ids.count(PAD_ID), sampling[AUDIO_KEY].handles), (5, ["clip16000"]))
        self.assertEqual(self.ask({"type": "text", "text": mark}, **{AUDIO_KEY: "x"})[0], 200)
        self.assertEqual(self.engine.requests[-1][0].count(PAD_ID), 0)
        self.assertIsNone(self.engine.requests[-1][1].get(AUDIO_KEY))

    def test_audio_pause_in_both_shapes(self):
        code, r = self.ask(part(wav()), audio_pause=True)
        self.assertEqual((code, r["audio_pause"]), (200, 0.75))
        code, text = self.ask(part(wav()), audio_pause=True, stream=True)
        chunks = [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")]
        at = [i for i, c in enumerate(chunks) if "audio_pause" in c]
        words = [i for i, c in enumerate(chunks) if c["choices"] and c["choices"][0]["delta"].get("content")]
        self.assertEqual(len(at), 1)
        self.assertLess(at[0], words[0])

    def test_refusals(self):
        for content, more, why in (
                ([part(b"ID3" * 20)], {}, "WAV"), ([part(wav())], {"audio_pause": 1}, "boolean"),
                ([{"type": "text", "text": "hi"}], {"audio_pause": True}, "no sound"),
                ([{"type": "audio_stream", "audio_stream": {"id": "stream_x"}}], {}, "no audio stream"),
                ([{"type": "input_audio", "input_audio": {}}], {}, "sound")):
            code, r = self.ask(*content, **more)
            self.assertEqual(code, 400, r)
            self.assertIn(why, r["error"]["message"])

    def test_the_model_says_it_hears(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=20) as r:
            card = json.loads(r.read())["data"][0]
        self.assertIn("audio", card["architecture"]["input_modalities"])


class Streams(Api):
    def begin(self):
        code, r = self.post(STREAMS, b"")
        self.assertEqual(code, 200, r)
        return r["id"]

    def test_a_stream_is_read_while_it_grows_and_after(self):
        sid = self.begin()
        item = {"type": "audio_stream", "audio_stream": {"id": sid}}
        self.assertIn("no sound yet", self.ask(item)[1]["error"]["message"])
        self.assertEqual(self.post(f"{STREAMS}/{sid}", bytes(6400))[1]["seconds"], 0.2)
        self.assertEqual(self.ask(item)[0], 200)
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["peek6400"])
        self.post(f"{STREAMS}/{sid}", bytes(3200))
        self.assertEqual(self.post(f"{STREAMS}/{sid}/end", b"")[1]["status"], "ended")
        self.assertEqual(self.ask(item)[0], 200)
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["end9600"])
        self.assertEqual(self.engine.commands, ["BEGIN", "PUSH", "PEEK", "PUSH", "END"])
        self.assertIn("has ended", self.post(f"{STREAMS}/{sid}", bytes(2))[1]["error"]["message"])
        self.engine.gen += 1                        # a restart: the ended stream is sent again, as a clip
        self.assertEqual(self.ask(item)[0], 200)
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["clip9600"])

    def test_two_streams_take_turns(self):
        a, b = self.begin(), self.begin()
        self.post(f"{STREAMS}/{a}", bytes(3200))
        self.post(f"{STREAMS}/{b}", bytes(6400))         # `a` is being spoken: kept for later
        self.assertEqual(self.engine.commands, ["BEGIN", "PUSH"])
        self.ask({"type": "audio_stream", "id": b})
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["peek6400"])
        self.ask({"type": "audio_stream", "id": a})
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["peek3200"])

    def test_push_refusals(self):
        sid = self.begin()
        self.assertIn("16-bit", self.post(f"{STREAMS}/{sid}", b"abc")[1]["error"]["message"])
        self.assertEqual(self.post(f"{STREAMS}/nothing", b"ab")[0], 404)
        self.assertEqual(self.post(f"{STREAMS}/{sid}/other", b"ab")[0], 404)
        for _ in range(sound.STREAMS_MAX - 1):
            self.begin()
        self.assertIn("end one first", self.post(STREAMS, b"")[1]["error"]["message"])


class Switch(Api):
    def switch(self, word):
        code, r = self.post(f"/v1/audio/{word}", {})
        return code, r.get("status") or r["error"]["message"]

    def status(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=20) as r:
            return json.loads(r.read())["audio"]

    def test_unloaded_it_keeps_what_it_heard_and_a_new_sound_loads_it(self):
        self.ask(part(wav(0.5)))
        self.assertEqual(self.status(), {"enabled": True, "loaded": True})
        self.assertEqual(self.switch("unload"), (200, "unloaded"))
        self.assertEqual(self.switch("unload"), (200, "unloaded"))
        self.assertEqual(self.status(), {"enabled": True, "loaded": False})
        self.assertEqual(self.ask({"type": "text", "text": "hi"})[0], 200)
        self.assertEqual(self.ask(part(wav(0.5)))[0], 200)                   # heard before
        self.assertEqual(self.engine.commands, ["CLIP", "UNLOAD", "CLIP"])
        self.assertEqual(self.ask(part(wav(0.3)))[0], 200)
        self.assertEqual(self.engine.commands[3:], ["CLIP", "LOAD", "CLIP"])
        self.assertTrue(self.status()["loaded"])

    def test_a_new_stream_loads_it(self):
        self.switch("unload")
        sid = self.post(STREAMS, b"")[1]["id"]
        self.post(f"{STREAMS}/{sid}", bytes(3200))
        self.assertEqual(self.ask({"type": "audio_stream", "id": sid})[0], 200)
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["peek3200"])

    def test_an_open_stream_goes_on_after_an_unload(self):
        sid = self.post(STREAMS, b"")[1]["id"]
        self.post(f"{STREAMS}/{sid}", bytes(3200))
        self.switch("unload")
        self.post(f"{STREAMS}/{sid}", bytes(3200))                           # kept, not a reason to load
        self.assertFalse(self.engine.on)
        self.assertEqual(self.ask({"type": "audio_stream", "id": sid})[0], 200)
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["peek6400"])

    def test_it_waits_for_parallel_replies(self):
        self.engine.busy = 3
        self.assertEqual(self.switch("unload"), (200, "unloaded"))
        self.assertEqual(self.engine.commands, ["UNLOAD"] * 4)
        self.assertFalse(self.svc.sounds.moving)

    def test_no_room_is_said(self):
        self.switch("unload")
        self.engine.full = True
        for code, why in (self.switch("load"), (lambda r: (r[0], r[1]["error"]["message"]))(self.ask(part(wav())))):
            self.assertEqual(code, 400)
            self.assertIn("could not be loaded: the ear needs 5000 MiB", why)


class NoEar(Api):
    ear = False

    def test_refused(self):
        self.assertIn("no ear", self.post("/v1/audio/load", {})[1]["error"]["message"])
        self.assertIn("no ear", self.ask(part(wav()))[1]["error"]["message"])
        self.assertIn("no ear", self.post(STREAMS, b"")[1]["error"]["message"])


class Shapes(unittest.TestCase):
    def test_every_part_shape(self):
        src = "data:audio/wav;base64,AAAA"
        for p in ({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                  {"type": "audio_url", "audio_url": {"url": src}}, {"type": "audio_url", "audio_url": src},
                  {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "AAAA"}}):
            messages = openai_to_messages({"messages": [{"role": "user", "content": [p]}]})[0]
            self.assertEqual([m["source"] for m in media_of(messages)], [src], p)


class Placed(Api):
    """A sound in pieces, each beside its time: serve/sound_text.py."""

    def video(self):
        from serve.engine.vision import VideoRows
        from serve.tests.test_video import FakeVision
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.svc.vision = FakeVision(d.name, video=VideoRows(4, 3, [0.25, 0.75, 1.25, 1.75]))

    def prompt(self):
        ids = self.engine.requests[-1][0]
        return self.tok.decode(ids)

    def test_marks_write_the_time_into_a_sound(self):
        self.assertEqual(self.ask({**part(wav(2.0)), "marks": 1, "start": 60})[0], 200)
        run = "<|audio_start|>" + PAD * 10 + "<|audio_end|>"
        self.assertIn("<60.0 seconds>" + run + "<61.0 seconds>" + run, self.prompt())
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["clip64000"])

    def test_a_woven_sound_follows_the_frames_of_its_moment(self):
        self.video()
        clip = {"type": "video_url", "video_url": "https://x/a.mp4", "timestamp_offset": 10}
        code, r = self.ask(part(wav(0.3)), clip, {**part(wav(2.0)), "weave": True}, {"type": "text", "text": "what?"},
                           part(wav(0.2)))
        self.assertEqual(code, 200, r)
        frames = "<|vision_start|>" + "<|video_pad|>" * 3 + "<|vision_end|>"
        run = "<|audio_start|>{}<|audio_end|>"
        self.assertIn(run.format(PAD * 3) + "<|vision_start|><10.2 seconds>" + frames + "<10.8 seconds>" + frames
                      + run.format(PAD * 10) + "<11.2 seconds>" + frames + "<11.8 seconds>" + frames + run.format(PAD * 10)
                      + "<|vision_end|>what?" + run.format(PAD * 2), self.prompt())
        self.assertEqual(self.engine.requests[-1][1][AUDIO_KEY].handles, ["clip9600", "clip64000", "clip6400"])

    def test_every_row_is_placed_once(self):
        for times in ([0.1], [0.25 + k * 0.5 for k in range(40)], [5.0, 15.0], [0.1, 0.2, 0.3, 19.0], [30.0, 40.0]):
            for rows in (1, 7, 251):
                for every in (0.2, 1.0, 5.0):
                    after, counts = sound_text.woven(times, rows, 20.0, every, 0, "#")
                    self.assertEqual((len(after), sum(counts), "".join(after).count("#")), (len(times), rows, len(counts)))
                    self.assertEqual(sum(n for _, n in sound_text.marked(rows, 20.0, every, 0)), rows)

    def test_a_long_gap_between_frames_holds_timed_pieces(self):
        after, counts = sound_text.woven([1.0, 5.0], 60, 6.0, 1.0, 100, "#")
        self.assertEqual(after, ["<100.0 seconds>#<101.0 seconds>#<102.0 seconds>#",
                                 "<103.0 seconds>#<104.0 seconds>#<105.0 seconds>#"])
        self.assertEqual(counts, [10] * 6)

    def test_options_out_of_place_are_refused(self):
        self.video()
        clip = {"type": "video_url", "video_url": "https://x/a.mp4"}
        for content, why in (([{**part(wav()), "weave": True}], "right after its video"),
                             ([clip, {"type": "text", "text": "x"}, {**part(wav()), "weave": True}], "right after its video"),
                             ([clip, {**part(wav()), "weave": 0.01}], "from 0.2 to 60"),
                             ([{**part(wav()), "marks": "often"}], "from 0.2 to 60"),
                             ([{**part(wav()), "marks": 1, "start": -2}], "start must be"),
                             ([clip, {**part(wav()), "weave": True, "marks": True}], "not both"),
                             ([{"type": "audio_stream", "audio_stream": {"id": "x"}, "marks": 1}], "live stream")):
            code, r = self.ask(*content)
            self.assertEqual(code, 400, r)
            self.assertIn(why, r["error"]["message"])


class Commands(unittest.TestCase):
    def test_keys(self):
        eng = ProcessEngine.__new__(ProcessEngine)
        req = sound.Request(None, [])
        req.handles = ["a1", "b2"]
        keys = eng.sampling_keys({AUDIO_KEY: req, "audio_pause": True})
        self.assertIn(" audio=a1,b2 pause=1", keys)

    def test_a_lost_live_sound_is_said(self):
        class Two:
            def __init__(self):
                self.n = 3

            def forget(self):
                pass

            def rows_of(self, x):
                self.n += 1
                return "h", self.n
        req = sound.Request(Two(), [object()])
        req.read()
        with self.assertRaisesRegex(EngineError, "send the request again"):
            req.read_again()


if __name__ == "__main__":
    unittest.main()
