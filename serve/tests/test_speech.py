"""The speech model's server over a scripted engine: requests in, sound out, refusals, a hang-up and an engine that ended."""
from __future__ import annotations

import base64
import http.client
import io
import json
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.handler_server import _server  # noqa: E402
from serve.security import host_names_for  # noqa: E402
from serve.voice import requests  # noqa: E402
from serve.voice.engine import SpeechEngine  # noqa: E402
from serve.voice.http import make_handler  # noqa: E402
from serve.voice.store import VoiceStore  # noqa: E402

ENGINE = r'''
import json, sys, threading, queue
inp, out = sys.stdin.buffer, sys.stdout.buffer
asks, fed, stop = queue.Queue(), queue.Queue(), threading.Event()
def say(b): out.write(b); out.flush()
def write(s, **more): say(b"TEXT " + json.dumps({"text": s, **more}).encode() + b"\n")
def done(**what): say(b"DONE " + json.dumps({"reason": "stop", **what}).encode() + b"\n")
def read():
    while line := inp.readline():
        word, _, rest = line.strip().partition(b" ")
        if word == b"STOP": stop.set()
        if word == b"QUIT": break
        if word in (b"SPEAK", b"WRITE", b"FEED"):
            n, _, body = rest.partition(b" ")
            (fed if word == b"FEED" else asks).put((json.loads(body), inp.read(int(n))))
    asks.put(None)
threading.Thread(target=read, daemon=True).start()
say(b"INFO x=1\nREADY 16384\n")
while ask := asks.get():
    body, samples = ask
    task = body.get("task", "speak")
    if task == "live":
        said, end = "", False
        while not end:
            more, _ = fed.get(); said += more["text"]; end = more["end"]
        if said == "slow":
            stop.clear(); cut = stop.wait(3)
            if cut: open(sys.argv[1], "w").write("stopped")
        say(b"AUDIO %d\n" % (2 * len(said)) + b"\1\0" * len(said)); done(frames=len(said)); continue
    if task == "transcribe_stream":
        heard, end = [], False
        while not end:
            more, samples = fed.get(); end = more["end"]
            heard.append(len(samples) // 4); write("%d " % heard[-1])
        done(prompt_rows=sum(heard), tokens=len(heard)); continue
    if task in ("transcribe", "chat", "caption", "complete"):
        token = {"token": {"bytes": "c3a9", "logprob": -0.5}, "top": [{"bytes": "65", "logprob": -2}]} if "top_logprobs" in body else {}
        write(json.dumps({"samples": len(samples) // 4, **body}), **token); write("!", **token)
        done(prompt_rows=5, tokens=2); continue
    if task == "continue":
        want = {"task": "continue", "samples": len(samples) // 4, "temperature": 0.5, "max_frames": 30}
        if body != want: say(b"BAD " + json.dumps(body).encode() + b"\n"); continue
    if task in ("generate", "continue"): say(b"AUDIO 88200\n" + b"\0\x10" * 44100); done(frames=15); continue
    text = body["text"]
    if text == "bad": say(b"BAD too long\n"); continue
    if text == "die": say(b"AUDIO 2\n\n\n"); sys.exit(3)
    stop.clear(); i = 0
    while i < 2 or (text == "long" and not stop.wait(0.01)):
        say(b"AUDIO 4\n\n\r\n" + bytes([i % 256])); i += 1
    if text == "long": open(sys.argv[1], "w").write("stopped")
    say(b"DONE " + json.dumps({"frames": i, "reason": "stop"}).encode() + b"\n")
'''


def wav(n: int, rate: int = 44100) -> str:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(b"\x00\x10" * n)
    return base64.b64encode(out.getvalue()).decode()


class TestSpeech(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        script, self.mark = Path(self.dir.name) / "engine.py", Path(self.dir.name) / "mark"
        script.write_text(ENGINE, encoding="utf-8")
        self.engine = SpeechEngine([sys.executable, str(script), str(self.mark)])
        self.shared = SimpleNamespace(api_key="", allowed_hosts=[], cors_origins=[], max_payload=1 << 20, health_loading_503=True)
        store = VoiceStore(Path(self.dir.name) / "voices")
        self.httpd = _server(("127.0.0.1", 0), make_handler(self.engine, "voice", self.shared, host_names_for("127.0.0.1"), store), None)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.engine.close)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection(*self.httpd.server_address[:2], timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, body if body is None or isinstance(body, bytes) else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

    def form(self, path, file, data, **fields):
        parts = [f'--XX\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
        parts.append(f'--XX\r\nContent-Disposition: form-data; name="{file}"; filename="a.wav"\r\n\r\n'.encode() + data + b"\r\n--XX--\r\n")
        return self.ask("POST", path, b"".join(parts), **{"Content-Type": "multipart/form-data; boundary=XX"})

    def events(self, answer):
        self.assertEqual(answer[0], 200, answer[1])
        said = [line.removeprefix("data: ") for line in answer[1].decode().split("\n\n") if line]
        return [json.loads(x) for x in said if x != "[DONE]"]

    def socket(self, path):
        s = socket.create_connection(self.httpd.server_address[:2], timeout=20)
        self.addCleanup(s.close)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        f = s.makefile("rb")
        self.addCleanup(f.close)
        head = b"".join(iter(f.readline, b"\r\n"))
        self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", head)       # the answer to the RFC's own example key

        def send(message, kind=None, first=0x80):
            data = message if isinstance(message, bytes) else json.dumps(message).encode()
            kind = kind if kind is not None else 2 if isinstance(message, bytes) else 1
            n = len(data)
            size = bytes([0x80 | n]) if n < 126 else struct.pack(">BH", 254, n) if n < 1 << 16 else struct.pack(">BQ", 255, n)
            s.sendall(bytes([first | kind]) + size + b"abcd" + bytes(b ^ b"abcd"[i % 4] for i, b in enumerate(data)))

        def get():
            kind, n = f.read(2)
            n = struct.unpack(">H", f.read(2))[0] if n == 126 else struct.unpack(">Q", f.read(8))[0] if n == 127 else n
            data = f.read(n)
            return json.loads(data) if kind & 15 == 1 else data
        return send, get

    def speak(self, **body):
        return self.ask("POST", "/v1/audio/speech", body)

    def test_speech_as_a_file_and_as_a_stream(self):
        self.assertEqual(self.ask("GET", "/health")[0], 503)
        status, data = self.speak(input="hello")
        self.assertEqual(status, 200)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getframerate(), w.getnframes()), (44100, 4))
        self.assertEqual(self.speak(input="hello", response_format="pcm"), (200, b"\n\r\n\x00\n\r\n\x01"))
        self.assertEqual(self.ask("GET", "/health")[0], 200)
        self.assertEqual(json.loads(self.ask("GET", "/v1/models")[1])["data"][0]["id"], "voice")

    def test_refusals(self):
        for body in ({}, {"input": " "}, {"input": "bad"}, {"input": "x", "voice": "alloy"}, {"input": "x", "speed": 2},
                     {"input": "x", "response_format": "mp4"}, {"input": "x", "sample_rate": 44000},
                     {"input": "x", "history": [{"text": "y", "audio": "AA"}]}, {"input": "x", "voice": {"audio": "%"}}, {"input": "x", "sped": 1}):
            self.assertEqual(self.speak(**body)[0], 400, body)
        self.shared.api_key = "k"
        self.assertEqual(self.speak(input="x")[0], 401)
        self.assertEqual(self.ask("POST", "/v1/audio/speech", {"input": "x"}, Authorization="Bearer k")[0], 200)
        self.assertEqual(self.ask("GET", "/health", Host="evil.example")[0], 403)

    def test_voices_reach_the_engine_as_samples(self):
        request, samples = requests.speech({"input": "x", "instructions": "calm", "seed": 3, "voice": [
            {"audio": wav(44100), "text": "one"}, {"audio": "data:audio/wav;base64," + wav(16000, 16000)}]})
        self.assertEqual(request, {"text": "x", "seed": 3, "instructions": ["calm"], "voices": [
            {"samples": 44100, "transcript": "one"}, {"samples": 44100, "transcript": ""}]})
        self.assertEqual(len(samples), 2 * 44100 * 4)

    def test_the_sound_of_earlier_turns_follows_the_voices(self):
        request, samples = requests.speech({"input": "x", "voice": {"audio": wav(44100)}, "history": [
            {"text": "a", "audio": wav(100)}, {"text": "b", "speaker": 2}, {"text": "c", "audio": wav(200)}]})
        self.assertEqual(request["history"], [{"text": "a", "speaker": 1, "samples": 100}, {"text": "b", "speaker": 2},
                                              {"text": "c", "speaker": 1, "samples": 200}])
        self.assertEqual(len(samples), (44100 + 100 + 200) * 4)

    def test_a_recording_goes_on(self):
        clip, path = base64.b64decode(wav(16000, 16000)), "/v1/audio/continuations"
        status, data = self.form(path, "file", clip, temperature="0.5", max_seconds="2", sample_rate="22050")
        self.assertEqual(status, 200, data)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual(w.getframerate(), 22050)
        events = self.events(self.form(path, "file", clip, temperature="0.5", max_frames="30", stream_format="sse", response_format="pcm"))
        self.assertEqual(events[-1]["type"], "speech.audio.done")
        for fields in ({"max_seconds": "0"}, {"max_seconds": "nan"}, {"max_frames": "x"}, {"prompt": "rain"}):
            self.assertEqual(self.form(path, "file", clip, **fields)[0], 400, fields)
        self.assertEqual(self.form(path, "sound", clip)[0], 400)
        for form in ("pcm", "wav"):
            self.mark.unlink(missing_ok=True)
            c = http.client.HTTPConnection(*self.httpd.server_address[:2], timeout=20)
            c.request("POST", "/v1/audio/speech", json.dumps({"input": "long", "response_format": form}))
            if form == "pcm":
                r = c.getresponse()
                r.read(8)
                r.close()
            time.sleep(0.2)
            c.close()
            self.assertEqual(self.speak(input="hello")[0], 200)     # its turn comes once the other one stopped
            self.assertTrue(self.mark.exists(), form)

    def test_an_engine_that_ended_is_started_again(self):
        self.assertEqual(self.speak(input="die")[0], 500)
        self.assertEqual(self.speak(input="hello")[0], 200)

    def test_speech_as_events(self):
        events = self.events(self.speak(input="hello", stream_format="sse", response_format="pcm"))
        self.assertEqual(b"".join(base64.b64decode(e["audio"]) for e in events[:-1]), b"\n\r\n\x00\n\r\n\x01")
        self.assertEqual(events[-1], {"type": "speech.audio.done", "finish_reason": "stop",
                                      "usage": {"input_tokens": 0, "output_tokens": 2, "total_tokens": 2}})

    def test_a_sound_says_how_long_it_is(self):
        def made(**body):
            out = requests.generation({"prompt": " Rain ", **body})
            return out["text"], out["max_frames"]
        self.assertEqual(made(), ("Rain", 450))
        self.assertEqual(made(seconds=4), ("Rain\nDuration: 4 s.", 105))
        self.assertEqual(made(seconds=2.5, max_seconds=3), ("Rain\nDuration: 2.5 s.", 45))
        self.assertEqual(made(seconds=60), ("Rain", 900))           # longer than it learned: cut there
        self.assertEqual(made(prompt="", seconds=5), ("", 75))
        for wrong in (0, True, "4", 601):
            self.assertRaises(ValueError, requests.generation, {"prompt": "Rain", "seconds": wrong})

    @unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg")
    def test_other_formats_go_out_and_come_in(self):
        for form in ("mp3", "opus", "aac", "flac"):
            status, data = self.ask("POST", "/v1/audio/generations", {"prompt": "rain", "response_format": form})
            self.assertEqual(status, 200, data)
            status, data = self.form("/v1/audio/transcriptions", "file", data)
            self.assertEqual(status, 200, data)
        status, data = self.speak(input="x", sample_rate=16000)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((status, w.getframerate()), (200, 16000))
        status, data = self.form("/v1/audio/transcriptions", "file", b"#EXTM3U\nfile:///etc/passwd\n")
        self.assertEqual(status, 400)

    def test_transcriptions_and_translations(self):
        clip = base64.b64decode(wav(16000, 16000))
        status, data = self.form("/v1/audio/transcriptions", "file", clip, prompt="names", speaker_labels="true", temperature="0.5")
        self.assertEqual(status, 200, data)
        answer = json.loads(data)
        self.assertEqual(answer["usage"], {"type": "tokens", "input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
        self.assertEqual(json.loads(answer["text"][:-1]), {
            "task": "transcribe", "samples": 44100, "context": "names", "speaker_labels": True, "temperature": 0.5})
        said = self.form("/v1/audio/translations", "file", clip, language="Spanish", response_format="text")[1].decode()
        self.assertEqual(json.loads(said[:-1])["translate"], "Spanish")
        events = self.events(self.form("/v1/audio/transcriptions", "file", clip, stream="true"))
        self.assertEqual("".join(e["delta"] for e in events[:-1]), events[-1]["text"])
        self.assertEqual(events[-1]["type"], "transcript.text.done")
        for fields in ({"response_format": "srt"}, {"stream": "maybe"}, {"timestamp_granularities[]": "word"}):
            self.assertEqual(self.form("/v1/audio/transcriptions", "file", clip, **fields)[0], 400, fields)
        self.assertEqual(self.form("/v1/audio/transcriptions", "sound", clip)[0], 400)

    def test_chat_takes_sound(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [
            {"type": "text", "text": "Who?"}, {"type": "input_audio", "input_audio": {"data": wav(44100), "format": "wav"}}]}]
        body = {"messages": messages, "logprobs": True, "top_logprobs": 1}
        status, data = self.ask("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        answer = json.loads(data)
        choice = answer["choices"][0]
        self.assertEqual(json.loads(choice["message"]["content"][:-1]), {
            "task": "chat", "samples": 44100, "system": "Be brief.", "temperature": 1.0, "max_tokens": 1024, "top_logprobs": 1,
            "turns": [{"user": True, "parts": [{"text": "Who?"}, {"samples": 44100}]}]})
        self.assertEqual(choice["logprobs"]["content"][0], {"token": "é", "logprob": -0.5, "bytes": [195, 169],
                                                            "top_logprobs": [{"token": "e", "logprob": -2, "bytes": [101]}]})
        self.assertEqual(answer["usage"], {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        raw = self.ask("POST", "/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
        self.assertTrue(raw[1].endswith(b"data: [DONE]\n\n"))
        events = self.events(raw)
        self.assertEqual(events[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual("".join(e["choices"][0]["delta"]["content"] for e in events[:3]), choice["message"]["content"])
        self.assertEqual((events[3]["choices"][0]["finish_reason"], events[4]["choices"], events[4]["usage"]), ("stop", [], answer["usage"]))
        for bad in ([], [{"role": "user", "content": ""}], [*messages, {"role": "assistant", "content": "I"}], [messages[1], messages[0], messages[1]],
                    [{"role": "assistant", "content": messages[1]["content"]}, messages[1]]):
            self.assertEqual(self.ask("POST", "/v1/chat/completions", {"messages": bad})[0], 400, bad)
        self.assertEqual(self.ask("POST", "/v1/chat/completions", {"messages": messages, "top_logprobs": 1})[0], 400)

    def test_completions(self):
        answer = json.loads(self.ask("POST", "/v1/completions", {"prompt": ["Once"], "max_tokens": 9})[1])
        self.assertEqual(json.loads(answer["choices"][0]["text"][:-1]), {"task": "complete", "samples": 0, "text": "Once", "max_tokens": 9})

    def test_voices_are_kept_by_name(self):
        clip, voices = base64.b64decode(wav(44100)), "/v1/audio/voices"
        self.assertEqual(json.loads(self.ask("GET", voices)[1]), {"voices": ["default"], "uploaded_voices": []})
        status, data = self.form(voices, "audio_sample", clip, name="con", consent="yes", ref_text="hi")
        self.assertEqual((status, json.loads(data)["duration_s"]), (200, 1.0))
        self.assertEqual(json.loads(self.ask("GET", voices)[1])["voices"], ["default", "con"])
        request, samples = requests.speech({"input": "x", "voice": "con"}, VoiceStore(Path(self.dir.name) / "voices"))
        self.assertEqual((request["voices"], len(samples)), ([{"samples": 44100, "transcript": "hi"}], 4 * 44100))
        self.assertEqual(self.speak(input="x", voice={"id": "con"})[0], 200)
        self.assertEqual(self.form(voices, "audio_sample", clip, name="con", consent="yes")[0], 409)
        for fields in ({"name": "../x", "consent": "yes"}, {"name": "default", "consent": "yes"}, {"name": "b"}):
            self.assertEqual(self.form(voices, "audio_sample", clip, **fields)[0], 400, fields)
        self.assertEqual(self.ask("DELETE", voices + "/con")[0], 200)
        self.assertEqual(self.ask("DELETE", voices + "/con")[0], 404)
        self.assertEqual(self.speak(input="x", voice="con")[0], 400)

    def test_text_is_spoken_while_it_comes(self):
        send, get = self.socket("/v1/audio/speech/stream")
        send({"type": "session.config", "session": {"lookahead": 1}})
        about = get()
        self.assertEqual((about["type"], about["response_format"], about["sample_rate"]), ("session.configured", "pcm", 44100))
        for index in range(2):
            send({"type": "input.text", "text": "ab"})
            send(b'{"type": "input.te', 1, 0)               # a message in two frames, a ping between them
            send(b"", 9)
            send(b'xt", "text": "c"}', 0)
            self.assertEqual(get(), b"")
            send({"type": "input.done"})
            self.assertEqual(get(), {"type": "audio.start", "utterance_index": index, "format": "pcm", "sample_rate": 44100})
            self.assertEqual(get(), b"\1\0" * 3)
            self.assertEqual(get()["usage"]["output_tokens"], 3)
            self.assertEqual(get(), {"type": "session.done", "utterance_index": index})
        send({"type": "nonsense"})
        self.assertEqual(get()["type"], "error")
        send({"type": "session.close"})
        self.assertEqual(get(), struct.pack(">H", 1000))

    def test_sound_is_written_down_while_it_comes(self):
        send, get = self.socket("/v1/audio/transcriptions/stream")
        send({"type": "session.config", "chunk_seconds": 1})
        self.assertEqual(get()["sample_rate"], 16000)
        for _ in range(5):
            send(b"\0\0" * 8000)
        self.assertEqual([get()["delta"] for _ in range(2)], ["44100 ", "44100 "])
        send({"type": "input.done"})
        self.assertEqual(get()["delta"], "22050 ")
        last = get()
        self.assertEqual((last["text"], last["usage"]["output_tokens"]), ("44100 44100 22050 ", 3))
        self.assertEqual(get(), {"type": "session.done"})

    def test_a_ping_is_answered_while_the_answer_is_made(self):
        send, get = self.socket("/v1/audio/speech/stream")
        send({"type": "session.config"})
        get()
        send({"type": "input.text", "text": "slow"})
        send({"type": "input.done"})
        send({"type": "input.text", "text": "next"})        # waits for its turn
        begun = time.monotonic()
        send(b"here?", 9)
        self.assertEqual(get(), b"here?")
        self.assertLess(time.monotonic() - begun, 2)
        self.assertEqual([get()["type"], len(get()), get()["type"], get()["type"]], ["audio.start", 8, "audio.done", "session.done"])
        send({"type": "input.done"})
        self.assertEqual([get()["utterance_index"], len(get())], [1, 8])

    def test_hanging_up_while_the_answer_is_made_stops_it(self):
        send, get = self.socket("/v1/audio/speech/stream")
        send({"type": "session.config"})
        get()
        send({"type": "input.text", "text": "slow"})
        send({"type": "input.done"})
        time.sleep(0.5)
        send(struct.pack(">H", 1000), 8)
        self.assertEqual(self.speak(input="hello")[0], 200)
        self.assertTrue(self.mark.exists())

    def test_a_socket_that_hangs_up_frees_the_engine(self):
        send, get = self.socket("/v1/audio/speech/stream")
        send({"type": "session.config"})
        get()
        send({"type": "session.close"})
        get()
        self.assertEqual(self.speak(input="hello")[0], 200)
        self.assertEqual(self.ask("GET", "/v1/audio/speech/stream")[0], 426)


if __name__ == "__main__":
    unittest.main()
