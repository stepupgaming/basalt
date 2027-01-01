"""Voices kept by name: NAME.wav and NAME.json (the words said in it) in one folder, which outlives the server."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np

from serve.engine.sound import wav_samples
from serve.voice.audio import RATE, wav_header

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
VOICE_MAX_S = 240


class VoiceStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self._lock = threading.Lock()

    def _file(self, name: str, kind: str) -> Path:
        return self.folder / f"voice-{name}.{kind}"         # the prefix keeps Windows' device names (con, nul) out

    def get(self, name: str) -> tuple[bytes, str]:
        """The voice's samples and the words said in it."""
        try:
            if NAME.fullmatch(name):
                about = json.loads(self._file(name, "json").read_text(encoding="utf-8"))
                return wav_samples(self._file(name, "wav").read_bytes(), RATE, VOICE_MAX_S + 1).astype("<f4").tobytes(), about["text"]
        except FileNotFoundError:
            pass
        raise ValueError(f"voice {name!r} is not registered: POST /v1/audio/voices adds one")

    def add(self, name: str, pcm: bytes, text: str, consent: str) -> dict:
        """Keeps a voice; FileExistsError when the name is taken."""
        about = {"name": name, "text": text, "consent": consent, "created_at": int(time.time()), "duration_s": round(len(pcm) / 4 / RATE, 2)}
        data = np.clip(np.rint(np.frombuffer(pcm, "<f4") * 32767), -32768, 32767).astype("<i2").tobytes()
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            if self._file(name, "json").exists():
                raise FileExistsError(name)
            self._file(name, "wav").write_bytes(wav_header(len(data)) + data)
            self._file(name, "json").write_text(json.dumps(about), encoding="utf-8")    # last: a voice is there once this is
        return self._shown(about)

    def remove(self, name: str) -> bool:
        with self._lock:
            if not NAME.fullmatch(name) or not self._file(name, "json").exists():
                return False
            self._file(name, "json").unlink()
            self._file(name, "wav").unlink(missing_ok=True)
            return True

    def all(self) -> list[dict]:
        out = []
        for file in sorted(self.folder.glob("voice-*.json")):
            try:
                out.append(self._shown(json.loads(file.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                continue                    # removed meanwhile, or not ours
        return out

    @staticmethod
    def _shown(about: dict) -> dict:
        return {k: about[k] for k in ("name", "created_at", "duration_s")}
