"""Sound files in and out of a speech model's server. WAV and PCM at the model's rate need nothing else; the other formats
and rates go through the ffmpeg on the PATH."""
from __future__ import annotations

import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from serve.engine.sound import wav_samples

RATE = 44100
HEAR_MAX_S = 6000                   # of one sound; the engine takes 1 GiB of samples
RATES = (8000, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm"}
CODERS = {"mp3": ("-f", "mp3"), "opus": ("-c:a", "libopus", "-f", "ogg"), "aac": ("-f", "adts"), "flac": ("-f", "flac"),
          "wav": ("-f", "s16le"), "pcm": ("-f", "s16le")}
UNKNOWN = 0xFFFFFFFF                # the sizes in the header of a WAV whose end is not known


def _ffmpeg(why: str) -> list[str]:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError(f"{why} needs ffmpeg on the server's PATH")
    return [exe, "-nostdin", "-hide_banner", "-loglevel", "error"]


def _container(data: bytes) -> str | None:
    """The ffmpeg reader of a sound file, by its first bytes. Only plain containers: no playlist, which could name other files."""
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"OggS":
        return "ogg"
    if data[4:8] == b"ftyp":
        return "mov"
    if data[:4] == b"\x1aE\xdf\xa3":
        return "matroska"
    if data[:3] == b"ID3":
        return "mp3"
    if len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0:
        return "mp3" if data[1] & 0x06 else "aac"       # an ADTS header has layer 0
    return None


def decode(data: bytes, what: str, most_s: int = HEAR_MAX_S) -> bytes:
    """A sound file as the engine's samples: 44.1 kHz, one channel, f32. ValueError says what is wrong with it."""
    if data[:4] in (b"RIFF", b"RF64"):
        return wav_samples(data, RATE, most_s).astype("<f4").tobytes()
    kind = _container(data)
    if not kind:
        raise ValueError(f"{what} is not a WAV, MP3, FLAC, Ogg, AAC, MP4 or WebM file")
    command = _ffmpeg(f"{what}: a sound that is not WAV")
    with tempfile.TemporaryDirectory(prefix="basalt-sound-") as folder:     # an MP4 may have its index at the end
        file = Path(folder) / "sound"
        file.write_bytes(data)
        ran = subprocess.run([*command, "-protocol_whitelist", "file", "-f", kind, "-i", str(file), "-map", "0:a:0", "-t", str(most_s + 1),
                              "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                             stdin=subprocess.DEVNULL, capture_output=True, check=False)
    if ran.returncode or not ran.stdout:
        why = ran.stderr.decode("utf-8", "replace").strip()
        print(f"[server] ffmpeg: {why}", file=sys.stderr, flush=True)
        raise ValueError(f"{what} cannot be read as {kind}, or has no sound in it")
    if len(ran.stdout) > most_s * RATE * 4:
        raise ValueError(f"{what} is longer than {most_s} seconds")
    return ran.stdout


def wav_header(n: int, rate: int = RATE) -> bytes:
    """The header of a WAV file holding `n` bytes of one channel of 16-bit samples."""
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", min(36 + n, UNKNOWN), b"WAVE", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16, b"data", n)


class Encoder:
    """The engine's PCM as a file of `form`, in pieces. `whole`: nothing comes out before close()."""

    def __init__(self, form: str, rate: int | None = None, whole: bool = True):
        self.form, self.whole = form, whole
        self.rate = rate or (48000 if form == "opus" else RATE)
        self.type = TYPES[form] + (f";rate={self.rate}" if form == "pcm" else "")
        self._made = bytearray()
        self._head = form == "wav" and not whole
        self._proc = None
        if form in ("wav", "pcm") and self.rate == RATE:
            return
        if self.rate not in RATES or (form == "opus" and self.rate in (22050, 32000, RATE)):
            raise ValueError(f"sample_rate {self.rate} does not go with {form}")
        command = _ffmpeg(f"{form} at {self.rate} Hz")
        flush = ("-flush_packets", "1")
        self._proc = subprocess.Popen([*command, "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", "-ar", str(self.rate),
                                       *flush, *CODERS[form], "pipe:1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._out: queue.SimpleQueue = queue.SimpleQueue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        with self._proc.stdout as out:
            while piece := out.read1(1 << 16):
                self._out.put(piece)

    def _take(self, made: bytes) -> bytes:
        if self.whole:
            self._made += made
            return b""
        if made and self._head:
            self._head = False
            return wav_header(UNKNOWN, self.rate) + made
        return made

    def _ready(self) -> bytes:
        out = bytearray()
        while not self._out.empty():
            out += self._out.get()
        return bytes(out)

    def feed(self, pcm: bytes) -> bytes:
        if not self._proc:
            return self._take(pcm)
        try:
            self._proc.stdin.write(pcm)
            self._proc.stdin.flush()
        except OSError as e:
            raise ValueError(f"ffmpeg could not write {self.form}") from e
        return self._take(self._ready())

    def close(self) -> bytes:
        """The rest of the file: all of it when `whole`."""
        rest = b""
        if self._proc:
            self._proc.stdin.close()
            self._reader.join()
            if self._proc.wait():
                raise ValueError(f"ffmpeg could not write {self.form}")
            rest = self._ready()
        rest = self._take(rest)
        if not self.whole:
            return rest
        return (wav_header(len(self._made), self.rate) if self.form == "wav" else b"") + bytes(self._made)

    def stop(self) -> None:
        """Ends ffmpeg when the sound is not wanted any more; after close() it does nothing."""
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
