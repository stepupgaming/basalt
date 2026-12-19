#!/usr/bin/env python3
"""Sound input for a .basalt model file: the ear, its adapter and the pause detector as the sections audio/ear,
audio/adapter and audio/pause (docs/sound.md).

    ear_pack.py --ear q3o_ear.safetensors --adapter adapter.fad [--pause turn_head.safetensors] --out EAR.basalt
        a file of the ear alone, for `--audio EAR.basalt` beside any pack of the model the adapter was made for
    ear_pack.py --from EAR.basalt --into PACK.basalt --out NEW.basalt
        one file with both: the pack's sections as they are, then the ear's. PACK.basalt is only read.

The result is read back against its hashes before it takes its name.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_file import ModelFile, ModelWriter  # noqa: E402

SECTIONS = ("audio/ear", "audio/adapter", "audio/pause")
ADAPTER_MAGIC = b"FAD2"


def die(msg: str):
    raise SystemExit(f"ear_pack: {msg}")


def check_sources(ear: str, adapter: str, pause: str | None) -> None:
    for p in filter(None, (ear, pause)):
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > 64 << 20 or f.read(1) != b"{":
                die(f"{p} is not a safetensors file")
    with open(adapter, "rb") as f:
        if f.read(4) != ADAPTER_MAGIC:
            die(f"{adapter} is not an adapter the engine reads ({ADAPTER_MAGIC.decode()})")


def finish(tmp: str, out: str) -> None:
    m = ModelFile(tmp)
    bad = [n for n in m.names() if not m.verify(n)]
    if bad:
        os.remove(tmp)
        die(f"read back wrong: {', '.join(bad)}")
    os.replace(tmp, out)
    print(f"{out}: {os.path.getsize(out):,} bytes, {len(m.names())} sections")


def room_for(out: str, need: int) -> None:
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
    if free < need + (1 << 30):
        die(f"{out} needs {need / 1e9:.1f} GB, the drive has {free / 1e9:.1f} GB free")


def ear_file(a) -> None:
    check_sources(a.ear, a.adapter, a.pause)
    src = [p for p in zip(SECTIONS, (a.ear, a.adapter, a.pause)) if p[1]]
    room_for(a.out, sum(os.path.getsize(p) for _, p in src))
    w = ModelWriter(a.out + ".part")
    w.add_bytes("meta", json.dumps({"name": a.name, "audio": {"sections": [n for n, _ in src]}}).encode())
    for name, path in src:
        w.add_file(name, path)
    w.close()
    finish(a.out + ".part", a.out)


def joined(a) -> None:
    ear, pack = ModelFile(a.ear_file), ModelFile(a.into)
    have = [n for n in SECTIONS if n in ear.names()]
    if len(have) < 2:
        die(f"{a.ear_file} holds no ear")
    if any(n in pack.names() for n in SECTIONS):
        die(f"{a.into} has an ear already")
    meta = json.loads(pack.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{a.into} is no qwen4exp pack")
    meta["audio"] = {**(json.loads(ear.read("meta")).get("audio") or {}), "name": json.loads(ear.read("meta")).get("name"),
                     "pack": os.path.basename(a.into)}   # what a folder of merged LoRA weights names (load/variant.hpp)
    if os.path.abspath(a.out) in (os.path.abspath(a.into), os.path.abspath(a.ear_file)):
        die("--out is one of the inputs")
    room_for(a.out, pack.total_bytes + ear.total_bytes)
    w = ModelWriter(a.out + ".part")
    for name in pack.names():
        if name == "meta":
            w.add_bytes("meta", json.dumps(meta).encode())
        else:
            w.add_file(name, *pack.at(name))
    for name in have:
        w.add_file(name, *ear.at(name))
    w.close()
    finish(a.out + ".part", a.out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ear", help="the ear's safetensors")
    p.add_argument("--adapter", help="the adapter (FAD2)")
    p.add_argument("--pause", help="the pause detector's safetensors")
    p.add_argument("--name", default="Qwen3-Omni ear", help="the ear file's name in its metadata")
    p.add_argument("--from", dest="ear_file", metavar="EAR.basalt", help="an ear file this tool made")
    p.add_argument("--into", metavar="PACK.basalt", help="the model file the ear joins (read only)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.ear_file and a.into and not (a.ear or a.adapter or a.pause):
        joined(a)
    elif a.ear and a.adapter and not (a.ear_file or a.into):
        ear_file(a)
    else:
        p.error("give --ear and --adapter, or --from and --into")


if __name__ == "__main__":
    main()
