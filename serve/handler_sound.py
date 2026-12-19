"""The live sound routes: POST /v1/audio/streams begins one, /v1/audio/streams/ID adds samples, .../ID/end ends it."""
from __future__ import annotations

import json
import time

from serve.engine.sound import NO_EAR, PIECE, RATE

ROOT = "/v1/audio/streams"
BEGIN_BODY_MAX = 4 << 10
PUSH_BODY_MAX = 32 * PIECE                  # about two minutes of sound in one push


def sound_route(path: str) -> bool:
    return path == ROOT or path.startswith(ROOT + "/")


class SoundRoutes:
    """The Handler methods behind /v1/audio/streams."""

    def _audio_streams(self, path: str, router) -> None:
        """`path` is ROOT, ROOT/ID or ROOT/ID/end. The samples are the body itself: 16 kHz, one channel, 16-bit."""
        sid, _, verb = path[len(ROOT) + 1:].partition("/")
        if not sid:
            return self._begin_stream(router)
        svc = next((s for s in router.services if sid in s.sounds.streams), None)
        if svc is None or verb not in ("", "end"):
            self._drain_body()
            why = f"no audio stream {sid[:64]!r}" if svc is None else f"Invalid URL (POST {path[:200]})"
            return self._json(404, {"error": {"type": "invalid_request_error", "message": why}})
        svc.last_request_at = time.time()               # someone is speaking: the model stays awake
        stream = svc.sounds.get(sid)
        pcm = self._body(PUSH_BODY_MAX)
        if verb == "end":
            with svc.fifo:
                svc.sounds.end(stream)
        elif pcm:
            svc.sounds.push(stream, pcm)
        self._json(200, self._stream_body(stream))

    def _begin_stream(self, router) -> None:
        req = json.loads(self._body(BEGIN_BODY_MAX) or b"{}")
        if not isinstance(req, dict):
            raise ValueError("send a JSON object")
        name = req.get("model")
        router.await_model(name)
        svc = router.shown() if name is None or not router.multi else router.service_for(name)
        if svc is None:
            return self._json(404, {"error": {"type": "invalid_request_error", "message": "model not found"}})
        if not svc.audio_on():
            raise ValueError(NO_EAR)
        self._json(200, self._stream_body(svc.sounds.begin()))

    @staticmethod
    def _stream_body(stream) -> dict:
        return {"id": stream.id, "object": "audio.stream", "status": "ended" if stream.ended else "open",
                "seconds": round(len(stream.pcm) / 2 / RATE, 3), "sample_rate": RATE, "format": "pcm16"}
