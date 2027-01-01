"""The WebSocket routes of a speech model: text spoken while it is typed (/v1/audio/speech/stream) and sound written down
while it is heard (/v1/audio/transcriptions/stream).

Both are a session: the client's first message is session.config (its fields beside the type, or under "session"), answered
by session.configured; then any number of utterances or recordings, each ended by input.done and answered by session.done;
session.close ends it. What goes wrong comes back as {"type": "error", "error": {..}}."""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import sys
import threading
import uuid
from collections import deque

import numpy as np

from serve.engine.sound import _resample
from serve.voice import requests
from serve.voice.audio import RATE, Encoder
from serve.voice.engine import EngineFailed, Feed, SpeechEngine
from serve.voice.store import VoiceStore

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CONFIG_S, IDLE_S = 30, 300          # how long the client may take for its first message, and for each later one
SILENT_S = 1800                     # a connection nothing moves on for this long is dead; longer than any answer takes
GOODBYE_S = 1                       # for the client to answer a close
SHORTEST_S = 0.1                   # of sound the model hears
TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10


class Closed(Exception):
    """The client ended the connection."""


class WebSocket:
    """The server's side of one connection (RFC 6455, no extensions). A thread of its own reads it, so a ping is answered
    and a client that hangs up is noticed also while a long answer is made."""

    def __init__(self, handler, most: int):
        self.read, self.write, self.socket, self.most = handler.rfile, handler.wfile, handler.connection, most
        self._lock = threading.Lock()
        self._change = threading.Condition()
        self._come: deque[bytes | str] = deque()    # messages nobody has received yet
        self.gone = False                           # nothing more will come
        self._over = False                          # nobody will receive what comes
        self.socket.settimeout(SILENT_S)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    @staticmethod
    def accepts(headers) -> str | None:
        """The answer to an upgrade's key; None when the request is not a WebSocket's."""
        key = headers.get("Sec-WebSocket-Key")
        if headers.get("Upgrade", "").lower() != "websocket" or headers.get("Sec-WebSocket-Version") != "13" or not key:
            return None
        return base64.b64encode(hashlib.sha1(key.strip().encode() + GUID).digest()).decode()

    def _frame(self, kind: int, data: bytes) -> None:
        n = len(data)
        size = bytes([n]) if n < 126 else struct.pack(">BH", 126, n) if n < 1 << 16 else struct.pack(">BQ", 127, n)
        with self._lock:
            self.write.write(bytes([0x80 | kind]) + size + data)
            self.write.flush()

    def send(self, message: bytes | dict) -> None:
        self._frame(*((BINARY, message) if isinstance(message, bytes) else (TEXT, json.dumps(message).encode())))

    def close(self, code: int = 1000) -> None:
        try:
            self._frame(CLOSE, struct.pack(">H", code))
        except (OSError, ValueError):
            pass

    def _exactly(self, n: int) -> bytes:
        data = self.read.read(n)
        if len(data) != n:
            raise Closed
        return data

    def receive(self, seconds: float) -> bytes | str:
        """The next message. Closed when there is none; TimeoutError after `seconds` of silence."""
        with self._change:
            if not self._change.wait_for(lambda: self._come or self.gone, seconds):
                raise TimeoutError
            if not self._come:
                raise Closed
            message = self._come.popleft()
            self._change.notify_all()
            return message

    def _read(self) -> None:
        try:
            while True:
                message = self._message()
                with self._change:
                    self._come.append(message)
                    self._change.notify_all()
                    # a client that sends faster than it is heard waits, as it would with nobody reading
                    self._change.wait_for(lambda: self._over or len(self._come) < 2 or sum(map(len, self._come)) < self.most)
                    if self._over:
                        return
        except (Closed, OSError, ValueError):
            pass
        finally:
            with self._change:
                self.gone = True
                self._change.notify_all()

    def finish(self) -> None:
        """Ends the reading, so the connection can be closed: the client gets a moment to answer the close first."""
        with self._change:
            self._over = True
            self._change.notify_all()
        self._reader.join(GOODBYE_S)
        if self._reader.is_alive():
            try:
                self.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._reader.join()

    def _message(self) -> bytes | str:
        whole, sort = bytearray(), None
        while True:
            first, second = self._exactly(2)
            kind, n = first & 15, second & 127
            if n > 125:
                n = struct.unpack(">H" if n == 126 else ">Q", self._exactly(2 if n == 126 else 8))[0]
            if first & 0x70 or not second & 0x80 or (kind >= CLOSE and (n > 125 or not first & 0x80)):
                self.close(1002)
                raise Closed
            if len(whole) + n > self.most:
                self.close(1009)
                raise Closed
            mask = np.frombuffer(self._exactly(4) * (n // 4 + 1), np.uint8)[:n]
            data = (np.frombuffer(self._exactly(n), np.uint8) ^ mask).tobytes()
            if kind == CLOSE:
                self.close()
                raise Closed
            if kind == PING:
                self._frame(PONG, data)
            if kind >= CLOSE:
                continue
            if (kind == 0) != (sort is not None) or kind not in (0, TEXT, BINARY):
                self.close(1002)
                raise Closed
            sort = sort or kind
            whole += data
            if first & 0x80:
                return bytes(whole) if sort == BINARY else whole.decode("utf-8", "replace")


class Session:
    """One connection: the reading side here, the engine's answers in a thread of their own."""

    def __init__(self, ws: WebSocket, engine: SpeechEngine, store: VoiceStore | None):
        self.ws, self.engine, self.store, self.id = ws, engine, store, f"sess-{uuid.uuid4().hex}"
        self.feed: Feed | None = None           # of the utterance or recording under way
        self.pump: threading.Thread | None = None

    def run(self) -> None:
        try:
            first = True
            while True:
                try:
                    message = self.ws.receive(CONFIG_S if first else IDLE_S)
                    if not self.take(message, first):
                        return self.ws.close()
                    first = False
                except TimeoutError:
                    self.error("nothing came for too long")
                    return self.ws.close(1008)
                except ValueError as e:
                    self.error(str(e))
                    if first:
                        return self.ws.close(1008)
        except (Closed, OSError):
            pass
        finally:
            if self.feed:
                self.feed.stop()
            if self.pump:
                self.pump.join()
            self.ws.finish()

    def error(self, why: str, kind: str = "invalid_request_error") -> None:
        self.ws.send({"type": "error", "error": {"message": why, "type": kind, "param": None, "code": None}})

    def take(self, message: bytes | str, first: bool) -> bool:
        """Does what one message asks; False ends the session."""
        if isinstance(message, bytes):
            if first:
                raise ValueError("the first message must be session.config")
            self.sound(message)
            return True
        body = json.loads(message)
        kind = body.pop("type", None) if isinstance(body, dict) else None
        if first and kind != "session.config":
            raise ValueError("the first message must be session.config")
        if kind == "session.config":
            if self.feed:
                raise ValueError("session.config goes between utterances only")
            self.configure(body.get("session", body))
        elif kind == "input.done":
            self.done()
        elif kind == "input.text":
            self.text(requests.text(body.get("text"), "text"))
        elif kind == "session.close":
            return False
        else:
            raise ValueError(f"unknown message type {kind!r}")
        return True

    def configured(self, **what) -> None:
        self.ws.send({"type": "session.configured", "session_id": self.id, **what})

    def begin(self, verb: str, request: dict, samples: bytes = b"") -> None:
        self.feed = Feed()
        self.pump = threading.Thread(target=self._pump, args=(verb, request, samples, self.feed), daemon=True)
        self.pump.start()

    def _pump(self, verb: str, request: dict, samples: bytes, feed: Feed) -> None:
        answer = self.engine.answer(verb, request, samples, feed)
        try:
            self.answer(answer)
        except (ValueError, EngineFailed) as e:
            print(f"[server] error: {e}", file=sys.stderr, flush=True)
            try:
                self.error(str(e), "invalid_request_error" if isinstance(e, ValueError) else "server_error")
            except OSError:
                pass
        except OSError:
            pass                                # the client has gone
        finally:
            answer.close()

    def ended(self) -> None:
        if self.pump:
            while self.pump.is_alive() and not self.ws.gone:
                self.pump.join(0.2)
            if self.pump.is_alive():
                self.feed.stop()                # the client hung up: nobody hears the rest
            self.pump.join()
        self.feed = self.pump = None

    def sound(self, data: bytes) -> None:
        raise ValueError("this route takes text messages only")

    def text(self, text: str) -> None:
        raise ValueError("this route takes sound, in binary messages")


class SpeechSession(Session):
    """input.text {"text"} as often as wanted -> audio.start, binary messages of sound, audio.done."""
    index = 0

    def configure(self, body) -> None:
        self.request, self.samples = requests.live(body, self.store)
        out = requests.sound_out(body, "pcm")
        self.form = out["form"], out["rate"]
        encoder = Encoder(*self.form)
        encoder.stop()
        self.configured(response_format=encoder.form, sample_rate=encoder.rate)

    def text(self, text: str) -> None:
        if text and not self.feed:
            self.begin("SPEAK", self.request, self.samples)
        if text:
            self.feed.give(text=text)

    def done(self) -> None:
        if self.feed:
            self.feed.give(end=True)
        self.ended()
        self.ws.send({"type": "session.done", "utterance_index": self.index})
        self.index += 1

    def answer(self, answer) -> None:
        encoder, begun = Encoder(*self.form, whole=False), False
        try:
            for kind, piece in answer:
                data = encoder.feed(piece) if kind == "audio" else encoder.close()
                if data and not begun:
                    begun = True
                    self.ws.send({"type": "audio.start", "utterance_index": self.index, "format": encoder.form, "sample_rate": encoder.rate})
                if data:
                    self.ws.send(data)
                if kind == "done":
                    self.ws.send({"type": "audio.done", "utterance_index": self.index, "usage": usage(piece), "finish_reason": piece["reason"]})
        finally:
            encoder.stop()


class TranscriptionSession(Session):
    """Binary messages of 16-bit little-endian PCM, one channel -> transcript.text.delta, transcript.text.done."""

    def configure(self, body) -> None:
        body = requests.check(body, ("sample_rate", "chunk_seconds", "instructions", "max_seconds", "max_new_tokens", *requests.SAMPLING))
        self.rate, chunk, longest = body.get("sample_rate", 16000), body.get("chunk_seconds", 2.0), body.get("max_seconds", 300)
        for value, name, low, high in ((self.rate, "sample_rate", 8000, 48000), (chunk, "chunk_seconds", 0.5, 10), (longest, "max_seconds", 0.1, 300)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise ValueError(f"{name} must be from {low} to {high}")
        self.rate = int(self.rate)
        self.frames = max(1, round(chunk * requests.FRAMES_S))
        self.left = int(longest * self.rate) * 2        # bytes of this recording still taken
        self.longest = self.left
        self.request = {"task": "transcribe_stream", **{k: body[k] for k in requests.SAMPLING if k in body}}
        if body.get("instructions"):
            self.request["instructions"] = [requests.text(body["instructions"], "instructions")]
        if "max_new_tokens" in body:
            self.request["max_tokens"] = body["max_new_tokens"]
        self.waiting = bytearray()
        self.configured(sample_rate=self.rate, chunk_seconds=chunk)

    def sound(self, data: bytes) -> None:
        if len(data) > self.left:
            raise ValueError(f"the recording is longer than {self.longest // 2 / self.rate:g} seconds")
        self.left -= len(data)
        self.waiting += data
        # a stretch is cut off only when what stays can be one too; it is a whole number of the model's frames
        chunk, least = round(self.frames * self.rate / requests.FRAMES_S), int(SHORTEST_S * self.rate) + 1
        while len(self.waiting) // 2 >= chunk + least:
            self.give(chunk, self.frames * RATE // requests.FRAMES_S)

    def give(self, n: int, samples: int | None = None) -> None:
        """Feeds the first `n` samples that wait, as exactly `samples` of the model's; None: the last of the recording."""
        heard = _resample(np.frombuffer(bytes(self.waiting[:2 * n]), "<i2").astype(np.float32) / 32768, self.rate, RATE)
        del self.waiting[:2 * n]
        if samples:
            heard = np.pad(heard[:samples], (0, max(0, samples - len(heard))))
        if not self.feed:
            self.begin("WRITE", self.request)
        self.feed.give(samples=heard.astype("<f4").tobytes(), end=samples is None)

    def done(self) -> None:
        n = len(self.waiting) // 2
        if n > SHORTEST_S * self.rate:
            self.give(n)
        elif self.feed:
            self.feed.give(end=True)
        else:
            self.ws.send({"type": "transcript.text.done", "text": "", "usage": None, "finish_reason": "stop"})
        self.waiting.clear()
        self.left = self.longest
        self.ended()
        self.ws.send({"type": "session.done"})

    def answer(self, answer) -> None:
        said = []
        for kind, piece in answer:
            if kind == "text" and piece["text"]:
                said.append(piece["text"])
                self.ws.send({"type": "transcript.text.delta", "delta": piece["text"]})
            elif kind == "done":
                self.ws.send({"type": "transcript.text.done", "text": "".join(said), "usage": usage(piece), "finish_reason": piece["reason"]})


def usage(done: dict) -> dict:
    """What a request took: rows of its prompt, and tokens written or frames of sound made."""
    read, made = done.get("prompt_rows", 0), done.get("tokens", done.get("frames", 0))
    return {"input_tokens": read, "output_tokens": made, "total_tokens": read + made}


ROUTES = {"/v1/audio/speech/stream": SpeechSession, "/v1/audio/transcriptions/stream": TranscriptionSession}
