"""Tests for ear_pack.py on tiny synthetic files: the ear alone, a pack joined with it, and what it refuses.

    python3 -m unittest discover -s tools/convert -p 'test_ear_pack.py'"""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, ModelWriter  # noqa: E402


def safetensors(data: bytes) -> bytes:
    head = json.dumps({"x": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}).encode()
    return struct.pack("<Q", len(head)) + head + data


class EarPack(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.d = Path(self._dir.name)
        self.ear, self.pause = safetensors(b"ear" * 999), safetensors(b"pause" * 7)
        self.adapter = b"FAD2" + bytes(range(200))
        for name, data in (("ear.st", self.ear), ("pause.st", self.pause), ("a.fad", self.adapter)):
            (self.d / name).write_bytes(data)
        self.pack("pack.basalt", "qwen4exp")

    def pack(self, name: str, arch: str) -> None:
        w = ModelWriter(str(self.d / name))
        w.add_bytes("meta", json.dumps({"name": "m", "gguf_kv": {"general.architecture": arch}}).encode())
        w.add_bytes("dense", b"weights" * 1000)
        w.add_bytes("tokenizer", b"words")
        w.close()

    def run_tool(self, *args: str):
        return subprocess.run([sys.executable, str(HERE / "ear_pack.py"), *args], cwd=self.d, capture_output=True, text=True)

    def ear_file(self, *more: str):
        return self.run_tool("--ear", "ear.st", "--adapter", "a.fad", *more, "--out", "ear.basalt")

    def test_an_ear_file_holds_its_sources(self):
        self.assertEqual(self.ear_file("--pause", "pause.st").returncode, 0)
        m = ModelFile(str(self.d / "ear.basalt"))
        self.assertEqual(m.names(), ["meta", "audio/ear", "audio/adapter", "audio/pause"])
        self.assertEqual([m.read(n) for n in m.names()[1:]], [self.ear, self.adapter, self.pause])

    def test_a_joined_pack_keeps_the_packs_sections_and_adds_the_ears(self):
        self.ear_file("--pause", "pause.st")
        before = (self.d / "pack.basalt").read_bytes()
        r = self.run_tool("--from", "ear.basalt", "--into", "pack.basalt", "--out", "both.basalt")
        self.assertEqual(r.returncode, 0, r.stderr)
        m = ModelFile(str(self.d / "both.basalt"))
        self.assertEqual(m.names(), ["meta", "dense", "tokenizer", "audio/ear", "audio/adapter", "audio/pause"])
        self.assertEqual(m.read("dense"), b"weights" * 1000)
        self.assertEqual(m.read("audio/ear"), self.ear)
        self.assertTrue(all(m.verify(n) for n in m.names()))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["gguf_kv"], {"general.architecture": "qwen4exp"})
        self.assertEqual(meta["audio"]["sections"], ["audio/ear", "audio/adapter", "audio/pause"])
        self.assertEqual(meta["audio"]["pack"], "pack.basalt")
        self.assertEqual((self.d / "pack.basalt").read_bytes(), before)
        again = self.run_tool("--from", "ear.basalt", "--into", "both.basalt", "--out", "twice.basalt")
        self.assertIn("has an ear already", again.stderr)

    def test_refusals_leave_no_file(self):
        self.ear_file()
        self.pack("other.basalt", "gemma4")
        cases = ((("--ear", "a.fad", "--adapter", "a.fad"), "is not a safetensors file"),
                 (("--ear", "ear.st", "--adapter", "ear.st"), "is not an adapter"),
                 (("--from", "ear.basalt", "--into", "other.basalt"), "is no qwen4exp pack"),
                 (("--from", "pack.basalt", "--into", "pack.basalt"), "holds no ear"),
                 (("--ear", "ear.st"), "give --ear and --adapter"))
        for args, why in cases:
            with self.subTest(args):
                r = self.run_tool(*args, "--out", "no.basalt")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(why, r.stderr)
                self.assertEqual([p.name for p in self.d.glob("no.*")], [])


if __name__ == "__main__":
    unittest.main()
