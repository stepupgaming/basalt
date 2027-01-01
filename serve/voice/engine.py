"""The engine of a speech model, which is the same binary with a protocol of its own (src/models/<arch>/program.cpp): one
request at a time, its sound or text back in pieces as it is made. A request whose client has gone is stopped. An engine
that ended is started again by the next request."""
from __future__ import annotations

import json
import subprocess
import sys
import threading

from serve.engine import lifeline


class EngineFailed(Exception):
    """The engine ended or could not go on."""


class Feed:
    """What a request gets after it was sent: more text, or more sound. Given before its turn came, it waits here."""

    def __init__(self):
        self._lock = threading.Lock()
        self._waiting: list[bytes] = []
        self._send = None
        self._over = False

    def give(self, text: str = "", samples: bytes = b"", end: bool = False) -> None:
        line = b"FEED %d %s\n" % (len(samples), json.dumps({"text": text, "end": end}).encode()) + samples
        with self._lock:
            if self._send:
                self._send(line)
            elif not self._over:
                self._waiting.append(line)

    def opened(self, send, request: bytes) -> bool:
        """Sends the request and what waited for it; False when it was stopped before its turn."""
        with self._lock:
            if self._over:
                return False
            self._send = send
            for line in [request, *self._waiting]:
                send(line)
            self._waiting.clear()
            return True

    def stop(self) -> None:
        """Ends the request, also one whose turn has not come."""
        with self._lock:
            if self._send:
                self._send(b"STOP\n")
            self._over = True
            self._waiting.clear()

    def closed(self) -> None:
        """The request is answered: the engine would take what comes now for the next one's."""
        with self._lock:
            self._send, self._over = None, True


class SpeechEngine:
    def __init__(self, command: list[str], env: dict | None = None):
        self.command, self.env = command, env
        self.turn = threading.Lock()        # one request at a time
        self.writing = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.ready = False

    def start(self) -> None:
        """Starts the engine unless it runs, and waits until it can answer. Called with the turn held."""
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
        return line.decode("utf-8", "replace").rstrip("\r\n")

    def _send(self, data: bytes) -> None:
        try:
            with self.writing:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except OSError:
            pass                            # it ended: the next read says so

    def answer(self, verb: str, request: dict, samples: bytes = b"", feed: Feed | None = None):
        """One request's answer: ("audio", 16-bit PCM) for SPEAK or ("text", the TEXT facts) for WRITE, any number of
        them, then ("done", the DONE facts). Closed early, it stops the engine and reads what was still on its way."""
        with self.turn:
            self.start()
            if not (feed := feed or Feed()).opened(
                    self._send, b"%s %d %s\n" % (verb.encode(), len(samples), json.dumps(request).encode()) + samples):
                yield "done", {"reason": "cancelled"}
                return
            over = False
            try:
                while True:
                    kind, _, rest = self._line().partition(" ")
                    if kind == "AUDIO":
                        yield "audio", self.proc.stdout.read(int(rest))
                    elif kind == "TEXT":
                        yield "text", json.loads(rest)
                    else:
                        over = True
                        if kind == "BAD":
                            raise ValueError(rest)
                        if kind != "DONE":
                            raise EngineFailed(rest or kind)
                        feed.closed()
                        yield "done", json.loads(rest)
                        return
            except EngineFailed:
                over = True
                raise
            finally:
                feed.closed()
                if not over:
                    self._send(b"STOP\n")
                    self._drain()

    def _drain(self) -> None:
        try:
            while True:
                kind, _, rest = self._line().partition(" ")
                if kind == "AUDIO":
                    self.proc.stdout.read(int(rest))
                elif kind != "TEXT":
                    return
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
