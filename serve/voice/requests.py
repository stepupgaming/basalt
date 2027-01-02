"""The bodies of a speech model's routes as requests to its engine. ValueError says what is wrong with one; the engine checks
the numbers."""
from __future__ import annotations

import base64
import binascii
import math

from serve.voice.audio import TYPES, decode
from serve.voice.store import VOICE_MAX_S, VoiceStore

FRAMES_S = 15                       # the model's frames a second
GENERATE_S = 30                     # of sound made from a description or after a recording, unless the request says
STATED_S = 30                       # the longest clip the model learned to make from a description
SAMPLING = ("seed", "temperature", "top_k", "top_p", "repetition_penalty")
GUIDANCE = ("reference_cfg", "instruction_cfg", "tag_cfg")
VOICES = ("voice", "ref_audio", "ref_text", "references", "instructions")
SOUND_OUT = ("response_format", "stream", "stream_format", "sample_rate")
LENGTH = ("max_frames", "max_new_tokens", "max_seconds")
SPEECH = ("model", "input", "speed", "history", "language", "pauses", "chunk_size", *VOICES, *SAMPLING, *GUIDANCE, *SOUND_OUT, *LENGTH)
LIVE = ("language", "pauses", "lookahead", "response_format", "sample_rate", *VOICES, *SAMPLING, *GUIDANCE, *LENGTH)
GENERATION = ("model", "prompt", "seconds", *SAMPLING, *SOUND_OUT, *LENGTH)
CONTINUATION = ("model", *SAMPLING, *SOUND_OUT, *LENGTH)
CHAT = ("model", "messages", "task", "modalities", "max_tokens", "max_completion_tokens", "max_new_tokens", "stream", "stream_options",
        "logprobs", "top_logprobs", "user", "metadata", "store", *SAMPLING)
COMPLETION = ("model", "prompt", "max_tokens", "max_new_tokens", "stream", "stream_options", "user", *SAMPLING)
HEAR = ("model", "response_format", "max_new_tokens", *SAMPLING)
TRANSCRIPTION = (*HEAR, "prompt", "stream", "speaker_labels", "instructions", "pauses")
TRANSLATION = (*HEAR, "language")


def check(body, known: tuple) -> dict:
    """`body` without its nulls; only the `known` fields may be there."""
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    unknown = sorted(set(body) - set(known))
    if unknown:
        raise ValueError(f"unknown field: {', '.join(unknown)}")
    return {k: v for k, v in body.items() if v is not None}


def text(value, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def flag(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def one_of(value, name: str, allowed) -> str:
    if value not in allowed:
        raise ValueError(f"{name} must be {', '.join(allowed)}")
    return value


def _list(value, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def sound(value, name: str, most_s: int | None = None) -> bytes:
    """A sound file in base64, or as a data: URL, as samples."""
    value = text(value, name)
    try:
        data = base64.b64decode(value.partition("base64,")[2] if value.startswith("data:") else value, validate=True)
    except binascii.Error:
        raise ValueError(f"{name} is not base64") from None
    return decode(data, name, most_s) if most_s else decode(data, name)


def sound_out(body: dict, form: str = "wav") -> dict:
    """How the sound goes back: its form, its rate, whether in pieces, and whether as events."""
    form = one_of(body.get("response_format", form), "response_format", TYPES)
    events = one_of(body.get("stream_format", "audio"), "stream_format", ("audio", "sse")) == "sse"
    rate = body.get("sample_rate")
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, int)):
        raise ValueError("sample_rate must be a whole number")
    return {"form": form, "rate": rate, "events": events, "stream": events or flag(body.get("stream", form == "pcm"), "stream")}


def _frames(body: dict, default_s: float | None = None) -> dict:
    seconds = body.get("max_seconds", default_s)
    frames = body.get("max_frames", body.get("max_new_tokens"))
    if frames is None and seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 600:
            raise ValueError("max_seconds must be over 0 and at most 600")
        frames = max(1, round(seconds * FRAMES_S))
    return {} if frames is None else {"max_frames": frames}


class Voices:
    """The voices of one request: speaker 1 and on."""

    def __init__(self, store: VoiceStore | None):
        self.store, self.out, self.samples = store, [], []

    def add(self, pcm: bytes, said: str) -> None:
        self.out.append({"samples": len(pcm) // 4, "transcript": said})
        self.samples.append(pcm)

    def named(self, name: str) -> None:
        if not self.store:
            raise ValueError("this server keeps no voices")
        self.add(*self.store.get(name))

    def given(self, voice, name: str) -> None:
        """A name, {"id"}, {"voice": a name} or {"audio", "text"}."""
        if isinstance(voice, dict):
            voice = {{"ref_audio": "audio", "ref_text": "text", "id": "voice"}.get(k, k): v for k, v in voice.items()}
            if set(voice) <= {"audio", "text"} and "audio" in voice:
                return self.add(sound(voice["audio"], f"{name}.audio", VOICE_MAX_S), text(voice.get("text") or "", f"{name}.text"))
            if set(voice) == {"voice"}:
                voice = voice["voice"]
        if not isinstance(voice, str) or not voice:
            raise ValueError(f'{name} must be "default", the name of a registered voice, or {{"audio": a sound file in base64, "text": '
                             "the words said in it}, or a list of these, one a speaker")
        return self.named(voice)

    def read(self, body: dict) -> None:
        voice = body.get("voice")
        if voice not in (None, "", "default", {"id": "default"}):
            if "ref_audio" in body:
                raise ValueError("give either voice or ref_audio")
            for one in voice if isinstance(voice, list) else [voice]:
                self.given(one, "voice")
        elif "ref_audio" in body:
            self.given({"audio": body["ref_audio"], "text": body.get("ref_text")}, "ref_audio")
        for one in _list(body.get("references", []), "references"):
            self.given(one, "references")


def _spoken(body: dict, store: VoiceStore | None) -> tuple[dict, bytes]:
    """What a speech request and a live one share."""
    out = {k: body[k] for k in (*SAMPLING, *GUIDANCE, "language", "pauses", "chunk_size", "lookahead") if k in body}
    out |= _frames(body)
    said = body.get("instructions")
    if said:
        out["instructions"] = [text(x, "instructions") for x in (said if isinstance(said, list) else [said])]
    voices = Voices(store)
    voices.read(body)
    if voices.out:
        out["voices"] = voices.out
    return out, b"".join(voices.samples)


def speech(body, store: VoiceStore | None = None) -> tuple[dict, bytes]:
    """POST /v1/audio/speech."""
    body = check(body, SPEECH)
    if not text(body.get("input"), "input").strip():
        raise ValueError("input is empty")
    if body.get("speed", 1) != 1:
        raise ValueError("speed is not supported: ask for a pace in instructions")
    out, samples = _spoken(body, store)
    out["text"] = body["input"]
    if body.get("history"):
        out["history"] = []
        for turn in _list(body["history"], "history"):
            turn = check(turn, ("text", "speaker", "audio"))
            said = {"text": text(turn.get("text"), "history.text"), "speaker": turn.get("speaker", 1)}
            if "audio" in turn:
                pcm = sound(turn["audio"], "history.audio")
                said["samples"] = len(pcm) // 4
                samples += pcm                 # behind the voices, in the order of the turns
            out["history"].append(said)
    return out, samples


def live(body, store: VoiceStore | None = None) -> tuple[dict, bytes]:
    """The session.config of WS /v1/audio/speech/stream."""
    out, samples = _spoken(check(body, LIVE), store)
    return {**out, "task": "live"}, samples


def generation(body) -> dict:
    """POST /v1/audio/generations. An empty prompt makes sound of the model's own choosing."""
    body = check(body, GENERATION)
    prompt, most, seconds = text(body.get("prompt"), "prompt").strip(), GENERATE_S, body.get("seconds")
    if seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0.1 <= seconds <= 600:
            raise ValueError("seconds must be from 0.1 to 600")
        most = seconds
        if prompt and seconds <= STATED_S:
            # The descriptions it learned from say how long their clip is. The room over it lets the sound end by itself.
            prompt, most = f"{prompt}\nDuration: {round(seconds, 1):g} s.", math.ceil(seconds * 1.25) + 2
    return {"task": "generate", "text": prompt, **{k: body[k] for k in SAMPLING if k in body}, **_frames(body, most)}


def continuation(fields: dict, data: bytes) -> tuple[dict, bytes]:
    """POST /v1/audio/continuations."""
    body = check(fields, CONTINUATION)
    samples = decode(data, "file")
    return {"task": "continue", "samples": len(samples) // 4, **{k: body[k] for k in SAMPLING if k in body},
            **_frames(body, GENERATE_S)}, samples


def _written(body: dict, max_tokens: int | None = None) -> dict:
    out = {k: body[k] for k in SAMPLING if k in body}
    n = body.get("max_completion_tokens", body.get("max_tokens", body.get("max_new_tokens", max_tokens)))
    return out if n is None else {**out, "max_tokens": n}


def form_fields(fields: dict) -> dict:
    """The text fields of a form with their numbers and booleans read."""
    out: dict = {}
    for name, value in fields.items():
        if name in ("stream", "speaker_labels", "pauses"):
            if value.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{name} must be true or false")
            out[name] = value.lower() in ("true", "1")
        elif name in (*SAMPLING, *LENGTH, "sample_rate"):
            try:
                out[name] = float(value) if name in ("temperature", "top_p", "repetition_penalty", "max_seconds") else int(value)
            except ValueError:
                raise ValueError(f"{name} must be a number") from None
        else:
            out[name] = value
    return out


def heard(fields: dict, data: bytes, translate: bool) -> tuple[dict, bytes]:
    """POST /v1/audio/transcriptions and /v1/audio/translations."""
    body = check(fields, TRANSLATION if translate else TRANSCRIPTION)
    one_of(body.get("response_format", "json"), "response_format", ("json", "text"))
    samples = decode(data, "file")
    out = {"task": "transcribe", "samples": len(samples) // 4, **_written(body)}
    if translate:
        out["translate"] = body.get("language") or "English"
    out |= {k: body[k] for k in ("speaker_labels", "pauses") if k in body}
    if body.get("instructions"):
        out["instructions"] = [body["instructions"]]
    if body.get("prompt"):
        out["context"] = body["prompt"]
    return out, samples


def chat(body) -> tuple[dict, bytes]:
    """POST /v1/chat/completions: text and input_audio parts."""
    if isinstance(body, dict) and body.get("tools"):
        raise ValueError("this model takes no tools")
    body = check(body, CHAT)
    task = one_of(body.get("task", "chat"), "task", ("chat", "caption"))
    if body.get("modalities", ["text"]) != ["text"]:
        raise ValueError("only text output is supported here; /v1/audio/speech makes sound")
    system, turns, samples = [], [], []
    for i, message in enumerate(_list(body.get("messages"), "messages")):
        where = f"messages.{i}"
        if not isinstance(message, dict):
            raise ValueError(f"{where} must be an object")
        role = one_of(message.get("role"), f"{where}.role", ("system", "developer", "user", "assistant"))
        content = message.get("content")
        parts = []
        for part in [{"type": "text", "text": content}] if isinstance(content, str) else _list(content, f"{where}.content"):
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text":
                parts.append({"text": text(part.get("text"), f"{where}.text")})
            elif kind != "input_audio":
                raise ValueError(f"{where}: a part must be text or input_audio")
            elif role != "user":
                raise ValueError(f"{where}: sound goes in user messages only")
            else:
                given = part.get("input_audio")
                samples.append(sound(given.get("data") if isinstance(given, dict) else None, f"{where}.input_audio.data"))
                parts.append({"samples": len(samples[-1]) // 4})
        if all(not p.get("text", "x").strip() for p in parts):
            raise ValueError(f"{where} is empty")
        if role in ("system", "developer"):
            if turns or task != "chat":
                raise ValueError(f"{where}: {role} messages go before the conversation, and with task chat only")
            system += [p["text"].strip() for p in parts]
        else:
            turns.append({"user": role == "user", "parts": parts})
    if not turns or not turns[-1]["user"]:
        raise ValueError("the last message must be a user message")
    out = {"task": task, "turns": turns, "temperature": 1.0, **_written(body, 1024)}
    if system:
        out["system"] = "\n\n".join(system)
    if flag(body.get("logprobs", False), "logprobs"):
        out["top_logprobs"] = body.get("top_logprobs", 0)
    elif "top_logprobs" in body:
        raise ValueError("top_logprobs needs logprobs: true")
    return out, b"".join(samples)


def completion(body) -> dict:
    """POST /v1/completions."""
    body = check(body, COMPLETION)
    prompt = body.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    return {"task": "complete", "text": text(prompt, "prompt"), **_written(body, 256)}
