"""The sound routes: POST /v1/audio/streams begins a live one, /v1/audio/streams/ID adds samples, .../ID/end ends it;
/v1/audio/load and /v1/audio/unload put the ear on the GPU or take it off."""
from __future__ import annotations

import json
import time

from serve.engine.errors import EngineDied, EngineStuck, GpuBusy
from serve.engine.sound import NO_EAR, PIECE, RATE

ROOT = "/v1/audio/streams"
EAR_ROUTES = {"/v1/audio/load": True, "/v1/audio/unload": False}
BEGIN_BODY_MAX = 4 << 10
PUSH_BODY_MAX = 32 * PIECE                  # about two minutes of sound in one push


def sound_route(path: str) -> bool:
    return path == ROOT or path.startswith(ROOT + "/")


class SoundRoutes:
    """The Handler methods behind /v1/audio/."""

    def _hearing(self, req: dict, router):
        """The service the request names, or the shown one; None once the refusal is sent."""
        name = req.get("model")
        router.await_model(name)
        svc = router.shown() if name is None or not router.multi else router.service_for(name)
        if svc is None:
            self._json(404, {"error": {"type": "invalid_request_error", "message": "model not found"}})
        elif not svc.audio_on():
            raise ValueError(NO_EAR)
        return svc

    def _ear(self, on: bool, req: dict, router) -> None:
        svc = self._hearing(req, router)
        if svc is None:
            return
        try:
            status = svc.set_ear(on)
        except (GpuBusy, EngineStuck, EngineDied) as e:
            return self._json(503, {"error": {"type": "server_error", "message": str(e)}})
        self._json(409 if status == "busy" else 200, {"status": status})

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
        svc = self._hearing(req, router)
        if svc is None:
            return
        stream = svc.sounds.begin()
        svc.wake_ear()
        self._json(200, self._stream_body(stream))

    @staticmethod
    def _stream_body(stream) -> dict:
        return {"id": stream.id, "object": "audio.stream", "status": "ended" if stream.ended else "open",
                "seconds": round(len(stream.pcm) / 2 / RATE, 3), "sample_rate": RATE, "format": "pcm16"}
