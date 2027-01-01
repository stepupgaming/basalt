"""The HTTP routes of a speech model, after OpenAI's: what each answers, as one body or as events."""
from __future__ import annotations

import base64
import contextlib
import json
import re
import select
import socket
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler
from urllib.parse import unquote

from serve.security import host_allowed, key_matches, origin_allowed
from serve.voice import requests, ws
from serve.voice.audio import Encoder, decode
from serve.voice.engine import EngineFailed, SpeechEngine
from serve.voice.store import NAME, VOICE_MAX_S, VoiceStore

EVENTS = "text/event-stream"
VOICES = "/v1/audio/voices"


class Refused(Exception):
    def __init__(self, status: int, why: str):
        super().__init__(why)
        self.status = status


def read_form(kind: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    """The fields and the files of a multipart/form-data body."""
    mark = re.search(r'boundary="?([^";]+)', kind)
    if not kind.lower().startswith("multipart/form-data") or not mark:
        raise ValueError("send the body as multipart/form-data")
    fields, files = {}, {}
    for part in (b"\r\n" + body).split(b"\r\n--" + mark[1].encode())[1:]:
        if part.startswith(b"--"):
            return fields, files
        head, found, data = part.partition(b"\r\n\r\n")
        said = head.decode("utf-8", "replace")
        name = re.search(r'content-disposition:[^\r\n]*?[; ]name="([^"]*)"', said, re.IGNORECASE)
        if not found or not name:
            break
        if re.search(r"content-disposition:[^\r\n]*?[; ]filename", said, re.IGNORECASE):
            files[name[1]] = data
        else:
            fields[name[1]] = data.decode("utf-8", "replace")
    raise ValueError("the multipart body is broken off")


def logprob(piece: dict) -> dict:
    """An entry of OpenAI's logprobs.content."""
    def item(token: dict) -> dict:
        data = bytes.fromhex(token["bytes"])
        return {"token": data.decode("utf-8", "replace"), "logprob": token["logprob"], "bytes": list(data)}
    return {**item(piece["token"]), "top_logprobs": [item(t) for t in piece["top"]]}


def chat_usage(done: dict) -> dict:
    u = ws.usage(done)
    return {"prompt_tokens": u["input_tokens"], "completion_tokens": u["output_tokens"], "total_tokens": u["total_tokens"]}


def make_handler(engine: SpeechEngine, name: str, shared, names: set[str], store: VoiceStore | None = None):
    created = int(time.time())

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        sent = False                            # the head of this answer

        def log_message(self, *_args) -> None:
            pass

        # ---- answers

        def _head(self, status: int, kind: str, length: int | None, **more: str) -> None:
            self.sent = True
            self.send_response(status)
            self.send_header("Content-Type", kind)
            if length is None:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", str(length))
            for key, value in more.items():
                self.send_header(key.replace("_", "-"), value)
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
            self._json(status, {"error": self._why(status, why)})

        @staticmethod
        def _why(status: int, why: str) -> dict:
            return {"message": why, "type": "invalid_request_error" if status < 500 else "server_error", "param": None, "code": None}

        def _piece(self, data: bytes) -> None:
            if data:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

        def _event(self, value: dict) -> None:
            self._piece(b"data: %s\n\n" % json.dumps(value).encode())

        def _end(self) -> None:
            self.wfile.write(b"0\r\n\r\n")

        @contextlib.contextmanager
        def _events(self):
            """Sends events inside; an engine that fails on the way is one of them."""
            self._head(200, EVENTS, None, Cache_Control="no-cache")
            try:
                yield self._event
            except (EngineFailed, ValueError) as e:
                print(f"[server] error: {e}", file=sys.stderr, flush=True)
                self._event({"type": "error", "error": self._why(500, str(e))})
            self._end()

        # ---- requests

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

        def _body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise Refused(411, "send the body with a Content-Length") from None
            if not 0 <= length <= shared.max_payload:
                raise Refused(413, f"the body is over {shared.max_payload >> 20} MiB (--max-payload-mib)")
            return self.rfile.read(length)

        def _form(self, file: str) -> tuple[dict, bytes]:
            fields, files = read_form(self.headers.get("Content-Type", ""), self._body())
            if file not in files:
                raise ValueError(f"the form has no file named {file}")
            return requests.form_fields(fields), files[file]

        def _gone(self) -> bool:
            """Whether the client hung up while its answer is being made."""
            try:
                return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                return True

        @contextlib.contextmanager
        def _ask(self, verb: str, request: dict, samples: bytes = b""):
            """The engine's answer. What is wrong with a request shows before its first piece, so that one is waited for."""
            answer = engine.answer(verb, request, samples)

            def all_of(first):
                yield first
                yield from answer
            try:
                yield all_of(next(answer))
            finally:
                answer.close()

        def _watched(self, answer):
            """The answer's pieces while the client is still there: for a body that is sent only at the end."""
            for piece in answer:
                if self._gone():
                    raise ConnectionAbortedError
                yield piece

        # ---- sound out

        def _sound(self, request: dict, samples: bytes, body: dict) -> None:
            out = requests.sound_out(body)
            encoder = Encoder(out["form"], out["rate"], whole=not out["stream"])
            rate = {"X_Sample_Rate": str(encoder.rate)}
            try:
                with self._ask("SPEAK", request, samples) as answer:
                    if out["events"]:
                        with self._events() as event:
                            for kind, piece in answer:
                                data = encoder.feed(piece) if kind == "audio" else encoder.close()
                                if data:
                                    event({"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()})
                                if kind == "done":
                                    event({"type": "speech.audio.done", "usage": ws.usage(piece), "finish_reason": piece["reason"]})
                    elif out["stream"]:
                        self._head(200, encoder.type, None, **rate)
                        for kind, piece in answer:
                            self._piece(encoder.feed(piece) if kind == "audio" else encoder.close())
                        self._end()
                    else:
                        for kind, piece in self._watched(answer):
                            if kind == "audio":
                                encoder.feed(piece)
                        data = encoder.close()
                        self._head(200, encoder.type, len(data), X_Finish_Reason=piece["reason"], **rate)
                        self.wfile.write(data)
            finally:
                encoder.stop()

        # ---- text out

        def _transcript(self, request: dict, samples: bytes, form: str, stream: bool) -> None:
            with self._ask("WRITE", request, samples) as answer:
                said = []
                if stream:
                    with self._events() as event:
                        for kind, piece in answer:
                            if kind == "done":
                                event({"type": "transcript.text.done", "text": "".join(said), "usage": {"type": "tokens", **ws.usage(piece)}})
                            elif piece["text"]:
                                said.append(piece["text"])
                                event({"type": "transcript.text.delta", "delta": piece["text"]})
                    return
                for kind, piece in self._watched(answer):
                    if kind == "text":
                        said.append(piece["text"])
            if form == "text":
                data = "".join(said).encode()
                self._head(200, "text/plain; charset=utf-8", len(data))
                self.wfile.write(data)
            else:
                self._json(200, {"text": "".join(said), "usage": {"type": "tokens", **ws.usage(piece)}})

        def _completion(self, request: dict, samples: bytes, body: dict, chat: bool) -> None:
            """chat.completion and text_completion, or their chunks."""
            stream = requests.flag(body.get("stream") or False, "stream")
            asked = "top_logprobs" in request
            sort = "chat.completion" if chat else "text_completion"
            about = {"id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}", "created": int(time.time()), "model": name}

            def choice(text: str, why: str | None, entries: list) -> dict:
                said = {"message": {"role": "assistant", "content": text}} if chat else {"text": text}
                return {"index": 0, **said, "logprobs": {"content": entries} if asked else None, "finish_reason": why}

            with self._ask("WRITE", request, samples) as answer:
                if stream:
                    with self._events() as event:
                        def chunk(delta: dict | str, why: str | None = None, entries: list | None = None) -> None:
                            one = {"index": 0, **({"delta": delta} if chat else {"text": delta}),
                                   "logprobs": {"content": entries} if entries else None, "finish_reason": why}
                            event({**about, "object": sort + ".chunk" if chat else sort, "choices": [one]})
                        if chat:
                            chunk({"role": "assistant", "content": ""})
                        for kind, piece in answer:
                            if kind == "text":
                                chunk({"content": piece["text"]} if chat else piece["text"], None, [logprob(piece)] if "token" in piece else None)
                                continue
                            chunk({} if chat else "", piece["reason"])
                            if (body.get("stream_options") or {}).get("include_usage"):
                                event({**about, "object": sort + ".chunk" if chat else sort, "choices": [], "usage": chat_usage(piece)})
                        self._piece(b"data: [DONE]\n\n")
                    return
                said, entries = [], []
                for kind, piece in self._watched(answer):
                    if kind == "text":
                        said.append(piece["text"])
                        if "token" in piece:
                            entries.append(logprob(piece))
            self._json(200, {**about, "object": sort, "choices": [choice("".join(said), piece["reason"], entries)], "usage": chat_usage(piece)})

        # ---- voices

        def _add_voice(self) -> None:
            fields, data = self._form("audio_sample")
            fields = requests.check(fields, ("name", "consent", "ref_text"))
            voice = fields.get("name", "")
            if not NAME.fullmatch(voice) or voice == "default":
                raise ValueError("name must be 1 to 64 letters, digits, - or _, and not default")
            if not fields.get("consent"):
                raise ValueError("consent is missing: say that the speaker agreed")
            pcm = decode(data, "audio_sample", VOICE_MAX_S)
            if len(pcm) // 4 < 44100:
                raise ValueError("audio_sample must be at least 1 second long")
            try:
                self._json(200, store.add(voice, pcm, fields.get("ref_text", ""), fields["consent"]))
            except FileExistsError:
                raise Refused(409, f"voice {voice!r} already exists") from None

        # ---- routes

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            origin = self.headers.get("Origin", "")
            if origin_allowed(origin, self.headers.get("Host"), names, shared.cors_origins):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE")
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
            elif path == VOICES and store:
                kept = store.all()
                self._json(200, {"voices": ["default", *(v["name"] for v in kept)], "uploaded_voices": kept})
            elif path in ws.ROUTES:
                self._socket(ws.ROUTES[path])
            else:
                self._error(404, f"a speech model has no {path}; it answers /health, /v1/models and {', '.join(POSTS)}")

        def _socket(self, session) -> None:
            accept = ws.WebSocket.accepts(self.headers)
            if not accept:
                return self._error(426, "this route is a WebSocket (version 13)")
            self.close_connection = True
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            session(ws.WebSocket(self, shared.max_payload), engine, store).run()

        def do_DELETE(self) -> None:
            path = unquote(self.path.partition("?")[0])
            if not self._let_in():
                return
            voice = path.removeprefix(VOICES + "/")
            if store and voice != path and store.remove(voice):
                self._json(200, {"name": voice, "deleted": True})
            else:
                self._error(404, "there is no such voice")

        def do_POST(self) -> None:
            self.sent = False
            if not self._let_in():
                return
            route = POSTS.get(self.path.partition("?")[0])
            if not route:
                return self._error(404, f"a speech model answers POST {', '.join(POSTS)}")
            try:
                route(self)
            except ConnectionError:
                self.close_connection = True    # the client has gone
            except (Refused, ValueError, EngineFailed) as e:
                status = e.status if isinstance(e, Refused) else 400 if isinstance(e, ValueError) else 500
                if status == 500 or self.sent:
                    print(f"[server] error: {e}", file=sys.stderr, flush=True)
                if self.sent:
                    self.close_connection = True    # a stream cut without its last chunk is an error to the client
                else:
                    self._error(status, str(e))

        def _speech(self) -> None:
            body = json.loads(self._body())
            self._sound(*requests.speech(body, store), body)

        def _generation(self) -> None:
            body = json.loads(self._body())
            self._sound(requests.generation(body), b"", body)

        def _continuation(self) -> None:
            fields, data = self._form("file")
            self._sound(*requests.continuation(fields, data), fields)

        def _heard(self, translate: bool) -> None:
            fields, data = self._form("file")
            self._transcript(*requests.heard(fields, data, translate), fields.get("response_format", "json"), fields.get("stream", False))

        def _chat(self) -> None:
            body = json.loads(self._body())
            self._completion(*requests.chat(body), body, chat=True)

        def _complete(self) -> None:
            body = json.loads(self._body())
            self._completion(requests.completion(body), b"", body, chat=False)

    POSTS = {"/v1/audio/speech": Handler._speech, "/v1/audio/transcriptions": lambda h: h._heard(False),
             "/v1/audio/translations": lambda h: h._heard(True), "/v1/chat/completions": Handler._chat,
             "/v1/completions": Handler._complete, "/v1/audio/generations": Handler._generation,
             "/v1/audio/continuations": Handler._continuation}
    if store:
        POSTS[VOICES] = Handler._add_voice
    return Handler
