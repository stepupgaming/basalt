"""Sound input: WAV files and live streams in, the engine's rows out.

A clip is sent to the engine whole. A live stream (POST /v1/audio/streams) is heard while it is spoken: the engine takes in
each piece as it comes, and a request that names the stream reads what has been said so far. The engine hears one stream at
a time, so the server keeps every stream's samples and sends them again when another one had the turn, or the engine
restarted.

The ear can be unloaded and loaded while the engine runs (POST /v1/audio/unload, /v1/audio/load). The engine keeps the rows
of what it has heard, so only new sound needs the ear, and loads it again."""
from __future__ import annotations

import base64
import struct
import threading
import time
import uuid

from serve.engine.errors import EngineDied, EngineError

RATE = 16000                    # what the ear hears: one channel of 16-bit samples
CLIP_MAX_S = 300                # one sound's length: the ear's own context holds about five minutes
PIECE = 2 * RATE * 4            # bytes of samples sent to the engine at once
STREAMS_MAX = 16
STREAM_IDLE_S = 600.0           # a stream nobody pushed to or asked about for this long is dropped
TURN_S = 5.0                    # a push takes the engine's ear from another stream only after it was quiet this long
WAV_ONLY = "a sound must be a WAV file (convert others first: ffmpeg -i in.mp3 out.wav)"
SWITCH_S = 300.0                # a load or unload waits this long for the replies being written
UNLOADED = "the ear is not loaded"          # the engine's words (audio_input.cpp)
SLOTS_BUSY = "batch slots are decoding"     # (commands.cpp)
NO_EAR = "this model has no ear, so it cannot hear sound (it needs a model file with one, or --audio FILE)"


def _seconds(pcm) -> float:
    return len(pcm) / 2 / RATE


def _too_long(most_s: int = CLIP_MAX_S) -> ValueError:
    return ValueError(f"a sound can be at most {most_s // 60} minutes long")


def _samples(kind: int, bits: int, data: bytes):
    """A WAV data chunk as floats in -1..1."""
    import numpy as np
    if kind == 3 and bits in (32, 64):
        return np.nan_to_num(np.frombuffer(data, "<f4" if bits == 32 else "<f8").astype(np.float32))
    if kind == 1 and bits == 8:
        return (np.frombuffer(data, np.uint8).astype(np.float32) - 128) / 128
    if kind == 1 and bits == 16:
        return np.frombuffer(data, "<i2").astype(np.float32) / 32768
    if kind == 1 and bits == 24:
        b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        return ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8).astype(np.float32) / (1 << 23)
    if kind == 1 and bits == 32:
        return (np.frombuffer(data, "<i4") / (1 << 31)).astype(np.float32)
    raise ValueError(f"this WAV file's samples (format {kind}, {bits} bits) are not read: use 16-bit PCM")


def _resample(x, rate: int, to: int):
    """`x` at `to` samples a second: its spectrum cut or padded, which keeps everything both rates can hold."""
    import math

    import numpy as np
    if rate == to:
        return x
    step = rate // math.gcd(rate, to)
    n = len(x)
    whole = -(-(n + rate // 10) // step) * step             # a little silence after it: the transform wraps around
    out = whole * to // rate
    spec = np.fft.rfft(x, whole)
    keep = min(len(spec), out // 2 + 1)
    cut = np.zeros(out // 2 + 1, spec.dtype)
    cut[:keep] = spec[:keep]
    return np.fft.irfft(cut, out)[:max(1, n * to // rate)] * (out / whole)


def read_wav(data: bytes) -> bytes:
    """A WAV file of any rate and channels as the ear's samples (16 kHz, one channel, 16-bit). ValueError with what to
    send instead."""
    import numpy as np
    return np.clip(np.rint(wav_samples(data, RATE, CLIP_MAX_S) * 32767), -32768, 32767).astype("<i2").tobytes()


def wav_samples(data: bytes, rate_out: int, most_s: int):
    """A WAV file of any rate and channels as floats: one channel at `rate_out`, at most `most_s` seconds."""
    import numpy as np
    if len(data) < 12 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        raise ValueError(WAV_ONLY)
    at, fmt, body = 12, None, None
    while at + 8 <= len(data) and body is None:
        name, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        chunk = data[at + 8:at + 8 + size]                  # a size past the end (a file written as a stream) is the rest
        if name == b"fmt " and len(chunk) >= 16:
            kind, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", chunk)
            if kind == 0xFFFE and len(chunk) >= 26:         # extensible: the format is its sub-format's first word
                kind = struct.unpack_from("<H", chunk, 24)[0]
            fmt = kind, channels, rate, bits
        elif name == b"data":
            body = chunk
        at += 8 + size + (size & 1)
    if fmt is None or body is None:
        raise ValueError("this WAV file has no samples in it")
    kind, channels, rate, bits = fmt
    frame = channels * bits // 8
    if not 1 <= channels <= 32 or not 4000 <= rate <= 384000 or frame == 0:
        raise ValueError(f"this WAV file says it has {channels} channels at {rate} Hz")
    frames = len(body) // frame
    if frames == 0:
        raise ValueError("the sound is empty")
    if frames > most_s * rate:
        raise _too_long(most_s)
    x = _samples(kind, bits, body[:frames * frame]).reshape(-1, channels).mean(axis=1)
    return _resample(x, rate, rate_out)


class Stream:
    """One live stream: every sample so far and, once it ended, the engine's name for it."""

    def __init__(self):
        self.id = "stream_" + uuid.uuid4().hex[:24]
        self.pcm = bytearray()
        self.sent = 0                   # bytes of it the engine has heard, while it is the engine's live stream
        self.ended = False
        self.held = None                # (engine start, handle, rows) of an ended one
        self.at = time.monotonic()      # last used


class Request:
    """The sounds of one request's prompt: what to read again should the engine no longer have them."""

    def __init__(self, sounds: Sounds, items: list):
        self.sounds, self.items = sounds, items             # a clip's samples, or a Stream
        self.handles: list[str] = []
        self.rows: list[int] = []

    def read(self) -> None:
        got = [self.sounds.rows_of(x) for x in self.items]
        self.handles, self.rows = [h for h, _ in got], [n for _, n in got]

    def seconds(self) -> list[float]:
        return [_seconds(x.pcm if isinstance(x, Stream) else x) for x in self.items]

    def read_again(self) -> None:
        """After the engine lost one (it restarted, or newer sounds took its place). The prompt already counts the rows."""
        rows = self.rows
        self.sounds.forget()
        self.read()
        if self.rows != rows:
            raise EngineError("the engine lost this request's live sound; send the request again")


class Sounds:
    """One model's sounds. Every method that talks to the engine is called with the service's `fifo` held, but push,
    which takes it when it is free and otherwise leaves the samples for the next one."""

    def __init__(self, engine, fifo):
        self.engine, self.fifo = engine, fifo
        self.streams: dict[str, Stream] = {}
        self.lock = threading.Lock()                        # `streams` and their samples
        self.live: Stream | None = None                     # the stream the engine hears now
        self.start = None                                   # ... in this start of the engine
        self.moving = False                                 # a load or unload waits or runs: no new reply begins
        self.moved = lambda: None                           # called after one, with the turn still held

    def available(self) -> bool:
        return str((getattr(self.engine, "info", None) or {}).get("audio")) == "1"

    def loaded(self) -> bool:
        """The ear's weights are on the GPU (unloaded, the engine keeps what it has heard, and hears nothing new)."""
        return self.available() and str(self.engine.info.get("audio_loaded", "1")) == "1"

    def switch(self, on: bool, wait: float = SWITCH_S) -> None:
        """Load or unload the ear, once no parallel reply is being written. ValueError when that took too long or the ear
        does not fit."""
        if self.loaded() == on:
            return
        self.moving = True
        until, started = time.monotonic() + wait, time.monotonic()
        try:
            while True:
                try:
                    self.engine.sound("LOAD" if on else "UNLOAD")
                    break
                except ValueError as e:
                    if SLOTS_BUSY not in str(e) or time.monotonic() > until:
                        why = str(e).removeprefix("the sound could not be read: ")
                        raise ValueError(f"the ear could not be {'loaded' if on else 'unloaded'}: {why}") from None
                time.sleep(0.05)
            self.live = None
            self.engine.info["audio_loaded"] = "1" if on else "0"
            print(f"[server] the ear is {'loaded' if on else 'unloaded'}, in {time.monotonic() - started:.1f} s", flush=True)
        finally:
            self.moving = False
            self.moved()

    def _start(self):
        return getattr(self.engine, "gen", 0)

    def forget(self) -> None:
        """The engine's sounds are taken as gone: the next use sends them again."""
        self.live = None
        with self.lock:
            for s in self.streams.values():
                s.held = None

    def get(self, sid) -> Stream:
        with self.lock:
            s = self.streams.get(sid) if isinstance(sid, str) else None
            if s is None:
                raise ValueError(f"no audio stream {str(sid)[:64]!r}: it was dropped after "
                                 f"{STREAM_IDLE_S / 60:.0f} minutes without use, or never begun")
            s.at = time.monotonic()
            return s

    def begin(self) -> Stream:
        now = time.monotonic()
        with self.lock:
            for sid in [k for k, s in self.streams.items() if now - s.at > STREAM_IDLE_S]:
                del self.streams[sid]
            if len(self.streams) >= STREAMS_MAX:
                ended = [s for s in self.streams.values() if s.ended]
                if not ended:
                    raise ValueError(f"{STREAMS_MAX} audio streams are open: end one first")
                del self.streams[min(ended, key=lambda s: s.at).id]
            s = Stream()
            self.streams[s.id] = s
        return s

    def push(self, s: Stream, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise ValueError("send whole 16-bit samples (an even number of bytes)")
        with self.lock:
            if s.ended:
                raise ValueError("this audio stream has ended")
            if _seconds(s.pcm) + _seconds(pcm) > CLIP_MAX_S:
                raise _too_long()
            s.pcm += pcm
        if not self.fifo.acquire(blocking=False):           # a reply is being written: the next push or request sends it
            return
        try:
            other = self.live
            if other is not None and other is not s and not other.ended and time.monotonic() - other.at < TURN_S:
                return
            if self.loaded() and self.engine.alive() and not self.engine.asleep:
                self._hear(s)
        except EngineDied:
            pass                                            # the next request starts the engine and sends it all
        finally:
            self.fifo.release()

    def _hear(self, s: Stream) -> None:
        """The engine's live stream is `s`, with every sample it has."""
        live, self.live = self.live, None                   # none, should the engine refuse or end below
        if live is not s or self.start != self._start():
            self.engine.sound("BEGIN")
            self.start, s.sent = self._start(), 0
        while True:
            with self.lock:
                piece = bytes(s.pcm[s.sent:s.sent + PIECE])
            if not piece:
                self.live = s
                return
            self.engine.sound("PUSH", piece)
            s.sent += len(piece)

    def end(self, s: Stream) -> None:
        """No more samples. The engine keeps the rows under one name for the requests to come."""
        with self.lock:
            if s.ended:
                return
            s.ended = True
        if self.live is s and self.start == self._start() and s.pcm:
            try:
                self._hear(s)
                s.held = (self.start, *self.engine.sound("END"))
            except (ValueError, EngineDied):
                pass                                        # read as a clip when a request names it
            self.live = None

    def rows_of(self, x) -> tuple[str, int]:
        """(the engine's handle, its rows) of a clip's samples or of a stream as it stands. Sound the engine has not heard
        before loads an unloaded ear."""
        try:
            return self._rows_of(x)
        except ValueError as e:
            if UNLOADED not in str(e):
                raise
        self.switch(True)
        return self._rows_of(x)

    def _rows_of(self, x) -> tuple[str, int]:
        if isinstance(x, Stream):
            if not x.pcm:
                raise ValueError("the audio stream has no sound yet")
            if not x.ended:
                self._hear(x)
                return self.engine.sound("PEEK")
            if x.held is not None and x.held[0] == self._start():
                return x.held[1:]
            x = bytes(x.pcm)
        return self.engine.sound("CLIP", x)


class EngineSound:
    """ProcessEngine's sound commands."""

    def sound(self, word: str, pcm: bytes = b"") -> tuple[str, int]:
        """AUDIO <word>: (handle, rows). Caller holds the service FIFO, as for encode_images."""
        line = f"AUDIO {word}" + (" " + base64.b64encode(pcm).decode("ascii") if pcm else "")
        f = self._encode(line, 1, "sound", None)[0].split()
        return f[1], int(f[2])
