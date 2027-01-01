"""The server of a speech model: POST /v1/audio/speech, GET /v1/models and GET /health.

The engine is the same binary with a protocol of its own (src/models/<arch>/program.cpp): one request at a time, its sound
back in pieces as it is made. A request whose client has gone is stopped. An engine that ended is started again by the
next request."""
from __future__ import annotations

import base64
import binascii
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler

from serve.engine import lifeline
from serve.engine.modelfile import ModelFile
from serve.engine.sound import wav_samples
from serve.engine.vision_env import child_env
from serve.handler_server import _server
from serve.security import host_allowed, host_names_for, key_matches, origin_allowed, url_host
from serve.util.console import tagged

ARCHS = ("zonos3",)
RATE = 44100
VOICE_MAX_S = 240
# what a request may set besides its text, voices and instructions; the engine checks the values
SETTINGS = ("seed", "temperature", "top_k", "top_p", "repetition_penalty", "max_frames", "chunk_size", "language", "pauses")
OPENAI = ("model", "input", "voice", "instructions", "response_format", "stream_format", "speed")


class EngineFailed(Exception):
    """The engine ended or could not go on."""


class SpeechEngine:
    def __init__(self, command: list[str], env: dict | None = None):
        self.command, self.env = command, env
        self.turn = threading.Lock()        # one request at a time
        self.writing = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.ready = False

    def start(self) -> None:
        """Starts the engine unless it runs, and waits until it can speak. Called with the turn held."""
        if self.proc is not None and self.proc.poll() is None:
            return
        self.ready = False
        try:
            self.proc = lifeline.popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.env)
        except OSError as e:
            raise EngineFailed(f"the engine could not be started: {e}") from e
        while not (line := self._line()).startswith("READY"):
            print(line, file=sys.stderr, flush=True)
        self.ready = True

    def _line(self) -> str:
        line = self.proc.stdout.readline()
        if not line.endswith(b"\n"):
            self.ready = False
            raise EngineFailed(f"the engine ended (exit {self.proc.wait()})")
        return line.decode("utf-8", "replace").rstrip()

    def _send(self, data: bytes) -> None:
        try:
            with self.writing:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except OSError:
            pass                            # it ended: the next read says so

    def speak(self, request: dict, samples: bytes):
        """The sound of one request as 16-bit PCM pieces, then its DONE facts (a dict). Closed early, it stops the
        engine and reads what was still on its way."""
        with self.turn:
            self.start()
            self._send(b"SPEAK %d %s\n" % (len(samples), json.dumps(request).encode()))
            self._send(samples)
            over = False
            try:
                while True:
                    kind, _, rest = self._line().partition(" ")
                    if kind == "AUDIO":
                        yield self.proc.stdout.read(int(rest))
                        continue
                    over = True
                    if kind == "BAD":
                        raise ValueError(rest)
                    if kind != "DONE":
                        raise EngineFailed(rest or kind)
                    yield json.loads(rest)
                    return
            except EngineFailed:
                over = True
                raise
            finally:
                if not over:
                    self._send(b"STOP\n")
                    self._drain()

    def _drain(self) -> None:
        try:
            while True:
                kind, _, rest = self._line().partition(" ")
                if kind != "AUDIO":
                    return
                self.proc.stdout.read(int(rest))
        except EngineFailed:
            pass

    def close(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        self._send(b"STOP\nQUIT\n")
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def wav_header(n: int) -> bytes:
    """The header of a WAV file holding `n` bytes of one channel of 16-bit samples."""
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + n, b"WAVE", b"fmt ", 16, 1, 1, RATE, RATE * 2, 2, 16, b"data", n)


def _text(value, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def engine_request(body) -> tuple[dict, bytes]:
    """The engine's request and the voices' samples for the body of POST /v1/audio/speech; ValueError says what is wrong."""
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    unknown = sorted(set(body) - set(OPENAI) - set(SETTINGS))
    if unknown:
        raise ValueError(f"unknown field: {', '.join(unknown)}")
    if not _text(body.get("input"), "input").strip():
        raise ValueError("input is empty")
    if body.get("speed") not in (None, 1):
        raise ValueError("speed is not supported: ask for a pace in instructions")
    if body.get("response_format") not in (None, "wav", "pcm"):
        raise ValueError("response_format must be wav or pcm")
    if body.get("stream_format") not in (None, "audio"):
        raise ValueError("stream_format must be audio")
    out = {"text": body["input"], **{k: body[k] for k in SETTINGS if body.get(k) is not None}}
    said = body.get("instructions")
    if said:
        out["instructions"] = [_text(x, "instructions") for x in (said if isinstance(said, list) else [said])]
    given = body.get("voice")
    voices, samples = [], []
    for v in [] if given in (None, "", "default") else given if isinstance(given, list) else [given]:
        if not isinstance(v, dict) or not set(v) <= {"audio", "text"}:
            raise ValueError('voice must be "default", or {"audio": a WAV file in base64, "text": the words said in it}, or a '
                             "list of these, one a speaker")
        try:
            sound = base64.b64decode(_text(v.get("audio"), "voice.audio").partition("base64,")[2] or v["audio"], validate=True)
        except binascii.Error:
            raise ValueError("voice.audio is not base64") from None
        pcm = wav_samples(sound, RATE, VOICE_MAX_S).astype("<f4").tobytes()
        voices.append({"samples": len(pcm) // 4, "transcript": _text(v.get("text") or "", "voice.text")})
        samples.append(pcm)
    if voices:
        out["voices"] = voices
    return out, b"".join(samples)


def make_handler(engine: SpeechEngine, name: str, shared, names: set[str]):
    created = int(time.time())

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:
            pass

        def _head(self, status: int, kind: str, length: int | None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            if length is None:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", str(length))
            origin = self.headers.get("Origin")
            if origin and origin_allowed(origin, self.headers.get("Host"), names, shared.cors_origins):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()

        def _json(self, status: int, value: dict) -> None:
            data = json.dumps(value).encode()
            self._head(status, "application/json", len(data))
            self.wfile.write(data)

        def _error(self, status: int, why: str) -> None:
            self.close_connection = True        # a body may still be unread
            kind = "invalid_request_error" if status < 500 else "server_error"
            self._json(status, {"error": {"message": why, "type": kind, "param": None, "code": None}})

        def _let_in(self, key: bool = True) -> bool:
            host, origin = self.headers.get("Host"), self.headers.get("Origin")
            if not host_allowed(host, names, "*" in shared.allowed_hosts):
                self._error(403, "this Host is not allowed (--allowed-host)")
            elif origin and not shared.api_key and not origin_allowed(origin, host, names, shared.cors_origins):
                self._error(403, "this Origin is not allowed (--cors-origin)")
            elif key and shared.api_key and not key_matches(
                    self.headers.get("x-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ").strip(),
                    shared.api_key):
                self._error(401, "the API key is missing or wrong")
            else:
                return True
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            origin = self.headers.get("Origin", "")
            if origin_allowed(origin, self.headers.get("Host"), names, shared.cors_origins):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            if not self._let_in(key=path != "/health"):
                return
            if path == "/health":
                loading = shared.health_loading_503 and not engine.ready
                self._json(503 if loading else 200, {"status": "ok" if engine.ready else "loading", "model": name})
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [
                    {"id": name, "object": "model", "created": created, "owned_by": "basalt"}]})
            else:
                self._error(404, "a speech model answers /v1/audio/speech, /v1/models and /health")

        def do_POST(self) -> None:
            if not self._let_in():
                return
            if self.path.partition("?")[0] != "/v1/audio/speech":
                return self._error(404, "a speech model answers POST /v1/audio/speech")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._error(411, "send the body with a Content-Length")
            if not 0 <= length <= shared.max_payload:
                return self._error(413, f"the body is over {shared.max_payload >> 20} MiB (--max-payload-mib)")
            try:
                body = json.loads(self.rfile.read(length))
                request, samples = engine_request(body)
                sound = engine.speak(request, samples)
                first = next(sound)             # what is wrong with a request shows before its first sound
            except ValueError as e:
                return self._error(400, str(e))
            except EngineFailed as e:
                print(f"[server] error: {e}", file=sys.stderr, flush=True)
                return self._error(500, str(e))
            try:
                self._stream(first, sound) if body.get("response_format") == "pcm" else self._file(first, sound)
            except ConnectionError:
                self.close_connection = True    # the client has gone
            except (EngineFailed, ValueError) as e:
                print(f"[server] error: {e}", file=sys.stderr, flush=True)
                self.close_connection = True    # a stream cut without its last chunk is an error to the client
            finally:
                sound.close()

        def _gone(self) -> bool:
            """Whether the client hung up while its file is being made."""
            try:
                return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                return True

        def _stream(self, piece, sound) -> None:
            self._head(200, f"audio/pcm;rate={RATE}", None)
            while isinstance(piece, bytes):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                piece = next(sound)
            self.wfile.write(b"0\r\n\r\n")

        def _file(self, piece, sound) -> None:
            pcm = bytearray()
            try:
                while isinstance(piece, bytes):
                    pcm += piece
                    if self._gone():
                        raise ConnectionAbortedError
                    piece = next(sound)
            except (EngineFailed, ValueError) as e:
                print(f"[server] error: {e}", file=sys.stderr, flush=True)
                return self._error(500, str(e))
            self._head(200, "audio/wav", 44 + len(pcm))
            self.wfile.write(wav_header(len(pcm)) + pcm)

    return Handler


def is_speech(path: str) -> bool:
    """Whether the model file is a speech model; a file that cannot be read is for the other models' checks to name."""
    try:
        meta = json.loads(ModelFile(path).read("meta"))
        return (meta.get("gguf_kv") or {}).get("general.architecture") in ARCHS
    except (OSError, ValueError, KeyError, struct.error):
        return False


def speech_main(settings: tuple, shared, listen=None) -> int:
    """Serves the speech model of a start's settings (model_settings())."""
    a, _, file_words, cli_words = settings
    command = [os.path.abspath(a.engine_bin), "--serve", "--model", os.path.abspath(a.model), *file_words, *cli_words]
    name = a.alias or json.loads(ModelFile(a.model).read("meta")).get("name") or "speech"

    def on_sigterm(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    return serve_speech(SpeechEngine(command, child_env({"gpu": a.gpu})), name, shared, a.host, a.port, listen)


def serve_speech(engine: SpeechEngine, name: str, shared, host: str, port: int, listen=None) -> int:
    """Serves until it is interrupted; the exit code."""
    names = host_names_for(host, shared.allowed_hosts, shared.cors_origins)
    httpd = _server((host, port), make_handler(engine, name, shared, names), listen)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(tagged("ready", f"http://{url_host(host)}:{port}/v1/audio/speech" + (" api-key=on" if shared.api_key else "")), flush=True)
    try:
        with engine.turn:
            engine.start()
        print(tagged("weights", f"loaded {name}"), flush=True)
        while True:
            time.sleep(1)                       # a timed wait keeps Ctrl+C deliverable
    except EngineFailed as e:
        print(f"[server] error: {e}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        engine.close()
