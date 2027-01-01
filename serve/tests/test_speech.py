"""The speech model's server over a scripted engine: requests in, sound out, refusals, a hang-up and an engine that ended."""
from __future__ import annotations

import base64
import http.client
import io
import json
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
from serve.speech import SpeechEngine, engine_request, make_handler  # noqa: E402

ENGINE = r'''
import json, sys, threading, queue
inp, out = sys.stdin.buffer, sys.stdout.buffer
asks, stop = queue.Queue(), threading.Event()
def say(b): out.write(b); out.flush()
def read():
    while line := inp.readline():
        word, _, rest = line.strip().partition(b" ")
        if word == b"STOP": stop.set()
        if word == b"QUIT": break
        if word == b"SPEAK":
            n, _, body = rest.partition(b" ")
            asks.put((json.loads(body), inp.read(int(n))))
    asks.put(None)
threading.Thread(target=read, daemon=True).start()
say(b"INFO x=1\nREADY 16384\n")
while ask := asks.get():
    body, samples = ask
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
        self.httpd = _server(("127.0.0.1", 0), make_handler(self.engine, "voice", self.shared, host_names_for("127.0.0.1")), None)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.engine.close)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection(*self.httpd.server_address[:2], timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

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
                     {"input": "x", "response_format": "mp3"}, {"input": "x", "voice": {"audio": "%"}}, {"input": "x", "sped": 1}):
            self.assertEqual(self.speak(**body)[0], 400, body)
        self.shared.api_key = "k"
        self.assertEqual(self.speak(input="x")[0], 401)
        self.assertEqual(self.ask("POST", "/v1/audio/speech", {"input": "x"}, Authorization="Bearer k")[0], 200)
        self.assertEqual(self.ask("GET", "/health", Host="evil.example")[0], 403)

    def test_voices_reach_the_engine_as_samples(self):
        request, samples = engine_request({"input": "x", "instructions": "calm", "seed": 3, "voice": [
            {"audio": wav(44100), "text": "one"}, {"audio": "data:audio/wav;base64," + wav(16000, 16000)}]})
        self.assertEqual(request, {"text": "x", "seed": 3, "instructions": ["calm"], "voices": [
            {"samples": 44100, "transcript": "one"}, {"samples": 44100, "transcript": ""}]})
        self.assertEqual(len(samples), 2 * 44100 * 4)

    def test_a_hang_up_stops_the_engine(self):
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


if __name__ == "__main__":
    unittest.main()
