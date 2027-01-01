"""Tests for checkpoint_zonos3.py (convert.py --checkpoint DIR --decoder FILE) on a tiny synthetic checkpoint shaped as
Zyphra's release: four layers (a dense gated delta one, two with experts, an attention one), NVFP4 experts, BF16
everything else, a one-layer reference compressor.

    python3 tools/convert/test_checkpoint_zonos3.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_zonos3.py'"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_zonos3 as Z  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import basalt_values, modelopt_values, write_safetensors  # noqa: E402

D, HD, HK, HV, NH, NKV, LAYERS, NE = 256, 32, 2, 4, 4, 2, 4, 8
R, FF, DFF = D // 4, D, 2 * D
BOOK, TEXT, BOOKS, CTX, C, X = 32, 64, 3, 2, 64, 4
PARAMS = {
    "n_layers": LAYERS, "dim": D, "head_dim": HD, "n_heads": NH, "n_kv_heads": NKV, "ffn_dim_multiplier": 2.0,
    "moe_ffn_dim_multiplier": 1.0, "norm_eps": 1e-5, "rope_theta": 10000.0, "max_seqlen": 64, "n_codebooks": BOOKS,
    "codebook_size": BOOK, "eoa_id": BOOK, "audio_pad_id": BOOK + 1, "refcomp_x": X, "refcomp_latent_dim": C,
    "refcomp_encoder": "transformer", "refcomp_enc_dim": C, "refcomp_enc_layers": 1, "refcomp_enc_head_dim": 32,
    "context_codebooks": CTX, "text_vocab": TEXT, "sliding_window": -1, "attention_pattern": "gdn3_global1",
    "qknorm": True, "qwen_gating_style": "headwise", "residual_type": "block_attnres", "block_attnres_block_size": 2,
    "embedding_norm": True, "moe_router_topk": 2, "moe_n_experts": NE, "moe_alpha": 0.25, "moe_router_type": "linear",
    "moe_start_from_layer": 1, "loss_softcap": 15.0, "gdn_inner_dim": HK * HD, "gdn_head_dim": HD, "gdn_v_heads": HV,
    "gdn_split_ab": True, "chat_format": "v1", "refcomp_x_tts": 2, "refcomp_x_asr": 4,
    "wave_encoder": "wave_encoder.safetensors", "expert_format": "nvfp4",
}


def q8_values(blob: bytes, rows: int, cols: int) -> np.ndarray:
    b = np.frombuffer(blob, np.uint8).reshape(rows * cols // 32, 34)
    d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float64).reshape(-1)
    return (b[:, 2:].view(np.int8).astype(np.float64) * d[:, None]).reshape(rows, cols)


class Fixture:
    def __init__(self, d: Path, **params):
        self.rng, self.v, self.tens, self.nv = np.random.default_rng(7), {}, {}, {}
        rows = BOOK + 2
        for c in range(CTX):
            self.bf(f"multi_embedder.embedders.{c}.weight", rows, D)
        self.bf(f"multi_embedder.embedders.{CTX}.weight", TEXT + 1, D)
        self.bf("multi_output.weight", BOOKS * rows, D)
        self.bf("multi_output_text.weight", TEXT, D)
        self.bf("block_attnres_queries", 2 * LAYERS + 1, D)
        self.bf("out_norm.weight", D)
        for l in range(LAYERS):
            a, f = f"layers.{l}.attention.", f"layers.{l}.feed_forward."
            self.bf(f"layers.{l}.attention_norm.weight", D)
            self.bf(f"layers.{l}.ffn_norm.weight", D)
            if l % 4 == 3:
                for n, shape in (("wq.weight", (NH * HD, D)), ("wkv.weight", (2, NKV * HD, D)), ("gater.weight", (NH, D)),
                                 ("temp", (1, NH, 1)), ("wo.weight", (D, NH * HD))):
                    self.bf(a + n, *shape)
            else:
                ch = (2 * HK + HV) * HD
                for n, shape in (("in_proj.weight", (ch + HV * HD, D)), ("ab_proj.weight", (2 * HV, D)), ("dt_bias", (HV,)),
                                 ("A_log", (HV,)), ("conv.weight", (ch, 1, 4)), ("out_weight", (HD,)), ("wo.weight", (D, HV * HD))):
                    self.bf(a + n, *shape)
            if l == 0:
                self.bf(f + "w_in.weight", 2, DFF, D)
                self.bf(f + "w_out.weight", D, DFF)
                continue
            self.bf(f + "latent_down.weight", R, D)
            self.bf(f + "latent_up.weight", D, R)
            self.bf(f + "router.router_linear.weight", NE, D)
            self.bf(f + "router.rmsnorm_eda.weight", D)
            self.bf(f + "router.balancing_biases", NE)
            self.bf(f + "router.ent_denom")
            self.experts(f + "experts.gate_up_proj", 2 * FF, R)
            self.experts(f + "experts.down_proj", R, FF)
        p = "refcomp_transformer."
        for n, shape in (("in_norm.weight", (C,)), ("w_in.weight", (C, C)), ("out_norm.weight", (C,)),
                         ("proj1.weight", (D, X * C)), ("proj2.weight", (D, D)), ("layers.0.attention_norm.weight", (C,)),
                         ("layers.0.ffn_norm.weight", (C,)), ("layers.0.temp", (1, C // 32, 1)),
                         ("layers.0.wqkv.weight", (3 * C, C)), ("layers.0.wo.weight", (C, C)),
                         ("layers.0.w13.weight", (2 * 96, C)), ("layers.0.w2.weight", (C, 96))):
            self.bf(p + n, *shape)
        self.bf("refcomp_projection.weight", D, X * C)
        self.bf("refcomp_projection.bias", D)
        write_safetensors(d / "model.safetensors", self.tens)
        (d / "tokenizer").mkdir()
        (d / "tokenizer/superbpe.json").write_bytes(b'{"model": {}}')
        (d / "wave_encoder.safetensors").write_bytes(b"encoder")
        (d / "zac.gguf").write_bytes(b"decoder")
        spec = {"path": "tokenizer/superbpe.json", "sha256": hashlib.sha256(b'{"model": {}}').hexdigest(),
                "vocab_size": 32, "offset": 4, "bos": 2, "eos": 3}
        (d / "params.json").write_text(json.dumps({"model": {**PARAMS, "text_tokenizer_spec": spec, **params}, "source": {}}))

    def bf(self, name, *shape):
        u = (self.rng.standard_normal(shape).astype("<f4").reshape(-1).view("<u4") >> 16).astype("<u2")
        self.v[name] = S._bf16_to_f32(u).reshape(shape)
        self.tens[name] = ("BF16", list(shape), u.tobytes())

    def experts(self, name, rows, cols):
        codes = self.rng.integers(0, 256, (NE, rows, cols // 2), dtype=np.uint8)
        scales = self.rng.integers(1, 0x7F, (NE, rows, cols // 16), dtype=np.uint8)
        g = self.rng.uniform(1e-4, 1e-2, NE).astype("<f4")
        self.tens[name + "_packed"] = ("U8", list(codes.shape), codes.tobytes())
        self.tens[name + "_block_scale"] = ("F8_E4M3", list(scales.shape), scales.tobytes())
        self.tens[name + "_global_scale"] = ("F32", [NE], g.tobytes())
        self.nv[name] = (codes, scales, g)


def tool(*args):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args)], capture_output=True, text=True)


def convert(d: Path, out="out.basalt", *more):
    return tool("--checkpoint", d, "--decoder", d / "zac.gguf", "--out", d / out, "--workers", 2, *more)


class Zonos3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.fx = Fixture(cls.d)
        r = convert(cls.d)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.pack = ModelFile(str(cls.d / "out.basalt"))
        cls.meta = json.loads(cls.section("meta"))
        cls.gguf = cls.section("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def section(cls, name) -> bytes:
        off, size = cls.pack.sections[name][:2]
        with open(cls.d / "out.basalt", "rb") as f:
            f.seek(off)
            return f.read(size)

    def got(self, name) -> np.ndarray:
        t = self.meta["tensors"][name]
        raw, shape = self.gguf[t["offset"]:t["offset"] + t["bytes"]], t["shape"][::-1]
        if t["type"] == "Q8_0":
            return q8_values(raw, *shape)
        if t["type"] == "BF16":
            return S._bf16_to_f32(np.frombuffer(raw, "<u2")).reshape(shape)
        return np.frombuffer(raw, "<f4").reshape(shape)

    def near(self, name, want):
        got = self.got(name)
        self.assertEqual(got.shape, want.shape, name)
        if self.meta["tensors"][name]["type"] == "Q8_0":
            np.testing.assert_allclose(got, want, atol=np.abs(want).max() / 127, err_msg=name)
        else:
            np.testing.assert_array_equal(got, want.astype(np.float32), err_msg=name)

    def test_files_are_kept_whole(self):
        self.assertEqual(self.section("audio/encoder"), b"encoder")
        self.assertEqual(self.section("audio/decoder"), b"decoder")
        self.assertEqual(self.section("tokenizer/superbpe.json"), b'{"model": {}}')
        self.assertEqual(self.meta["arch"], "zonos3")

    def test_codec_encoder(self):
        """Converted along or added later, the pack holds both files whole, and says what it was made from."""
        enc = self.d / "enc"
        enc.mkdir()
        for i, name in enumerate(("codec_encoder", "teacher")):
            write_safetensors(enc / f"{name}.safetensors", {name: ("F32", [2], np.float32([i, 7]).tobytes())})
        r = convert(self.d, "along.basalt", "--codec-encoder", enc)
        self.assertEqual(r.returncode, 0, r.stderr)

        later = self.d / "later.basalt"
        later.write_bytes((self.d / "out.basalt").read_bytes())
        add = ("--into", later, "--codec-encoder", enc, "--undo-dir")
        r = tool(*add, self.d / "undo")
        self.assertEqual(r.returncode, 0, r.stderr)
        along = ModelFile(str(self.d / "along.basalt"))
        for pack in (along, ModelFile(str(later))):
            for name in ("codec_encoder", "teacher"):
                self.assertEqual(pack.read(f"audio/{name}"), (enc / f"{name}.safetensors").read_bytes())
            self.assertEqual(pack.read("gguf"), self.gguf)
        self.assertEqual(json.loads(ModelFile(str(later)).read("meta"))["sources"], json.loads(along.read("meta"))["sources"])

        again = tool(*add, self.d / "undo2")
        self.assertIn("has a codec encoder already", again.stderr)
        self.assertFalse((self.d / "undo2").exists())
        for name in ("codec_encoder", "teacher"):
            r = tool("--into", later, "--undo-dir", self.d / "undo" / name, "--roll-back")
            self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(later.read_bytes(), (self.d / "out.basalt").read_bytes())

    def test_attention(self):
        v, a = self.fx.v, "layers.3.attention."
        kv = v[a + "wkv.weight"]
        self.near("blk.3.attn_qkv.weight", np.concatenate([v[a + "wq.weight"], kv[0], kv[1]]))
        self.near("blk.3.attn_q_scale", np.abs(v[a + "temp"]).reshape(-1))

    def test_delta_value_heads_meet_their_key_heads(self):
        """Stored value head h is the checkpoint's head s(h), whose key head s(h) // (HV / HK) is h % HK."""
        v, a = self.fx.v, "layers.1.attention."
        p, ab, qk = v[a + "in_proj.weight"], v[a + "ab_proj.weight"], 2 * HK * HD
        qkv, z, out = self.got("blk.1.attn_qkv.weight"), self.got("blk.1.attn_gate.weight"), self.got("blk.1.ssm_out.weight")
        tol = np.abs(p).max() / 127
        np.testing.assert_allclose(qkv[:qk], p[:qk], atol=tol)
        for h in range(HV):
            s = next(s for s in range(HV) if np.array_equal(self.got("blk.1.ssm_alpha.weight")[h], ab[s]))
            self.assertEqual(s // (HV // HK), h % HK)
            row, src = slice(h * HD, (h + 1) * HD), slice(s * HD, (s + 1) * HD)
            np.testing.assert_allclose(qkv[qk:][row], p[qk:-HV * HD][src], atol=tol)
            np.testing.assert_allclose(z[row], p[-HV * HD:][src], atol=tol)
            np.testing.assert_allclose(out[:, row], v[a + "wo.weight"][:, src], atol=np.abs(v[a + "wo.weight"]).max() / 127)
            np.testing.assert_array_equal(self.got("blk.1.ssm_beta.weight")[h], ab[HV + s])
            np.testing.assert_array_equal(self.got("blk.1.ssm_conv1d.weight")[qk:][row], v[a + "conv.weight"][qk:, 0][src])
            self.assertEqual(self.got("blk.1.ssm_dt.bias")[h], v[a + "dt_bias"][s])
            self.assertAlmostEqual(float(self.got("blk.1.ssm_a")[h]), -float(np.exp(v[a + "A_log"][s].astype(np.float64))), places=5)

    def test_dense_ffn_and_router(self):
        v, f = self.fx.v, "layers.1.feed_forward.router."
        self.near("blk.0.ffn_gate.weight", v["layers.0.feed_forward.w_in.weight"][1])
        self.near("blk.0.ffn_up.weight", v["layers.0.feed_forward.w_in.weight"][0])
        want = v[f + "router_linear.weight"] * v[f + "rmsnorm_eda.weight"]
        np.testing.assert_allclose(self.got("blk.1.ffn_gate_inp.weight"), want, rtol=2 ** -8)
        self.near("blk.1.exp_probs_b.bias", v[f + "balancing_biases"])

    def test_experts(self):
        blobs, lines = self.section("experts"), self.section("experts.layout").decode().splitlines()
        self.assertEqual(len(lines), LAYERS)
        for line in lines[1:]:
            l, gu, dn, off, size = map(int, line.split())
            self.assertEqual((gu, dn), (S.NVFP4, S.NVFP4))
            p = f"layers.{l}.feed_forward.experts."
            for e in (0, NE - 1):
                blob = blobs[off + e * size:off + (e + 1) * size]
                tail = np.frombuffer(blob[-16:], "<f4")
                at = 0
                for i, (w, rows, cols, first) in enumerate((("gate_up_proj", FF, R, 0), ("gate_up_proj", FF, R, FF),
                                                            ("down_proj", R, FF, 0))):
                    codes, scales, g = self.fx.nv[p + w]
                    self.assertEqual(tail[i], g[e])
                    n = rows * S.nvfp4_row_bytes(cols)
                    got = basalt_values(np.frombuffer(blob[at:at + n], np.uint8), cols)
                    want = modelopt_values(codes[e, first:first + rows], scales[e, first:first + rows])
                    np.testing.assert_array_equal(got, want)
                    at += n

    def test_unknown_model_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            Fixture(Path(t), residual_type="plain")
            r = convert(Path(t))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("residual_type", r.stdout + r.stderr)
            self.assertFalse((Path(t) / "out.basalt").exists())


if __name__ == "__main__":
    unittest.main()
