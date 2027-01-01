"""Starts the server of a speech model: whether a pack is one, its engine's command, and serving until it is interrupted.
The routes are in serve/voice/."""
from __future__ import annotations

import json
import os
import signal
import struct
import sys
import threading
import time

from serve.engine.modelfile import ModelFile, cache_root
from serve.engine.vision_env import child_env
from serve.handler_server import _server
from serve.security import host_names_for, url_host
from serve.util.console import tagged
from serve.voice.engine import EngineFailed, SpeechEngine
from serve.voice.http import make_handler
from serve.voice.store import VoiceStore

ARCHS = ("zonos3",)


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
    httpd = _server((host, port), make_handler(engine, name, shared, names, VoiceStore(cache_root() / "voices")), listen)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(tagged("ready", f"http://{url_host(host)}:{port}/v1" + (" api-key=on" if shared.api_key else "")), flush=True)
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
