"""A zonos3 pack (ZONOS3-Small) from Zyphra's NVFP4 checkpoint folder (`lm/zonos3`: model.safetensors, params.json,
wave_encoder.safetensors, tokenizer/) and the codec decoder's GGUF (`zac.gguf`).

  experts, experts.layout   each routed expert's NVFP4 gate | up | down rows moved into Basalt's blocks (codes and
                            block scales unchanged) with the FP32 tail {s_gate, s_up, s_down, 0}
  gguf                      every other language-model tensor, and the reference compressor as `refcomp.*`:
                            projections Q8_0, embeddings, routers and the compressor BF16, small tensors F32
  audio/encoder             the wave encoder's safetensors file as it is
  audio/decoder             the codec decoder's GGUF file as it is
  audio/teacher, audio/codec_encoder
                            with --codec-encoder: the two safetensors files of the codec's encoder as they are
  tokenizer/superbpe.json   the tokenizer file as it is

The router's rows are stored with its norm gain folded in. Value heads of the gated delta layers are stored in the
order the engine's kernels read (head h meets key head h % key heads).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import time

import numpy as np

import model_sections as S
from checkpoint_experts import nvfp4_rows
from checkpoint_file import TYPE_ID
from model_file import TENSOR_ALIGN

ARCH = "zonos3"
EXPERTS_PER_JOB = 16
CODEC_ENCODER = ("teacher", "codec_encoder")     # in the order they are added: the engine looks for the last one
METHODS = {
    "id": "as stored",
    "abs": "absolute value",
    "stack": "[2, rows, cols] split or joined along the first axis",
    "gain": "rows times the norm gain, rounded once to BF16",
    "gdn": "value heads in the engine's order",
    "negexp": "-exp(A_log), value heads in the engine's order",
}


class Source:
    """One safetensors file: BF16 or F32 tensors as float32 arrays."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        head, base = S.read_safetensors_header(path)
        self.meta = head.get("__metadata__", {})
        self.t = {k: (v["dtype"], list(v["shape"]), base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                  for k, v in head.items() if k != "__metadata__"}
        self.used: set[str] = set()

    def need(self, name, dtype, shape) -> int:
        if name not in self.t:
            raise S.ConvertError(f"{self.path.name} has no {name}")
        dt, sh, off, _ = self.t[name]
        if dt != dtype or sh != list(shape):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape)}")
        self.used.add(name)
        return off

    def values(self, name, *shape) -> np.ndarray:
        off = self.need(name, "BF16", shape)
        x = S._bf16_to_f32(np.fromfile(self.path, "<u2", count=self.t[name][3] // 2, offset=off)).reshape(shape)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return x


def bf16(x: np.ndarray) -> bytes:
    """Round to nearest, ties to even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def tensors(src: Source, m: dict):
    """(name, type, transform, values) of every dense tensor, in the order the pack stores them."""
    L, D, H = m["n_layers"], m["dim"], m["head_dim"]
    E, R = m["moe_n_experts"], int(m["dim"] * m["moe_alpha"])
    hv, hk = m["gdn_v_heads"], m["gdn_inner_dim"] // m["gdn_head_dim"]
    ff = int(D * m["ffn_dim_multiplier"])
    books, rows, text = m["n_codebooks"], m["codebook_size"] + 2, m["text_vocab"]
    v = src.values
    for c in range(m["context_codebooks"]):
        yield f"audio_embd.{c}.weight", "BF16", "id", v(f"multi_embedder.embedders.{c}.weight", rows, D)
    yield "token_embd.weight", "BF16", "id", v(f"multi_embedder.embedders.{m['context_codebooks']}.weight", text + 1, D)
    yield "attn_res_query.weight", "F32", "id", v("block_attnres_queries", 2 * L + 1, D)
    yield "output_norm.weight", "F32", "id", v("out_norm.weight", D)
    yield "output.weight", "Q8_0", "id", v("multi_output.weight", books * rows, D)
    yield "output_text.weight", "Q8_0", "id", v("multi_output_text.weight", text, D)
    heads = S.gdn_block_source(hv, hk)
    qk = 2 * hk * H
    channels = S.gdn_index(qk + hv * H, qk, hv, hk, H)
    values = S.gdn_index(hv * H, 0, hv, hk, H)
    for l in range(L):
        a, f, b = f"layers.{l}.attention.", f"layers.{l}.feed_forward.", f"blk.{l}."
        yield b + "attn_norm.weight", "F32", "id", v(f"layers.{l}.attention_norm.weight", D)
        yield b + "ffn_norm.weight", "F32", "id", v(f"layers.{l}.ffn_norm.weight", D)
        if l % 4 == 3:
            n, k = m["n_heads"], m["n_kv_heads"]
            kv = v(a + "wkv.weight", 2, k * H, D)
            yield b + "attn_qkv.weight", "Q8_0", "stack", np.concatenate([v(a + "wq.weight", n * H, D), kv[0], kv[1]])
            yield b + "attn_head_gate.weight", "BF16", "id", v(a + "gater.weight", n, D)
            yield b + "attn_q_scale", "F32", "abs", np.abs(v(a + "temp", 1, n, 1)).reshape(-1)
            yield b + "attn_output.weight", "Q8_0", "id", v(a + "wo.weight", D, n * H)
        else:
            p, ab = v(a + "in_proj.weight", channels.size + values.size, D), v(a + "ab_proj.weight", 2 * hv, D)
            yield b + "attn_qkv.weight", "Q8_0", "gdn", p[:channels.size][channels]
            yield b + "attn_gate.weight", "Q8_0", "gdn", p[channels.size:][values]
            yield b + "ssm_alpha.weight", "BF16", "gdn", ab[:hv][heads]
            yield b + "ssm_beta.weight", "BF16", "gdn", ab[hv:][heads]
            yield b + "ssm_dt.bias", "F32", "gdn", v(a + "dt_bias", hv)[heads]
            yield b + "ssm_a", "F32", "negexp", -np.exp(v(a + "A_log", hv)[heads].astype(np.float64)).astype(np.float32)
            yield b + "ssm_conv1d.weight", "F32", "gdn", v(a + "conv.weight", channels.size, 1, 4)[:, 0][channels]
            yield b + "ssm_norm.weight", "F32", "id", v(a + "out_weight", H)
            yield b + "ssm_out.weight", "Q8_0", "gdn", v(a + "wo.weight", D, hv * H)[:, values]
        if l < m["moe_start_from_layer"]:
            w = v(f + "w_in.weight", 2, ff, D)
            yield b + "ffn_gate.weight", "Q8_0", "stack", w[1]
            yield b + "ffn_up.weight", "Q8_0", "stack", w[0]
            yield b + "ffn_down.weight", "Q8_0", "id", v(f + "w_out.weight", D, ff)
            continue
        yield b + "ffn_latent_down.weight", "Q8_0", "id", v(f + "latent_down.weight", R, D)
        yield b + "ffn_latent_up.weight", "Q8_0", "id", v(f + "latent_up.weight", D, R)
        gain = v(f + "router.rmsnorm_eda.weight", D)
        yield b + "ffn_gate_inp.weight", "BF16", "gain", v(f + "router.router_linear.weight", E, D) * gain
        yield b + "exp_probs_b.bias", "F32", "id", v(f + "router.balancing_biases", E)
        src.used.add(f + "router.ent_denom")     # training only

    C, X, n = m["refcomp_enc_dim"], m["refcomp_x"], m["refcomp_enc_dim"] // m["refcomp_enc_head_dim"]
    p, Z = "refcomp_transformer.", m["refcomp_latent_dim"]
    yield "refcomp.in_norm.weight", "F32", "id", v(p + "in_norm.weight", C)
    yield "refcomp.in.weight", "BF16", "id", v(p + "w_in.weight", C, Z)
    for l in range(m["refcomp_enc_layers"]):
        s, b = f"{p}layers.{l}.", f"refcomp.blk.{l}."
        hidden = src.t[s + "w2.weight"][1][1] if s + "w2.weight" in src.t else 0
        yield b + "attn_norm.weight", "F32", "id", v(s + "attention_norm.weight", C)
        yield b + "ffn_norm.weight", "F32", "id", v(s + "ffn_norm.weight", C)
        yield b + "attn_q_scale", "F32", "abs", np.abs(v(s + "temp", 1, n, 1)).reshape(-1)
        yield b + "attn_qkv.weight", "BF16", "id", v(s + "wqkv.weight", 3 * C, C)
        yield b + "attn_output.weight", "BF16", "id", v(s + "wo.weight", C, C)
        yield b + "ffn_up_gate.weight", "BF16", "id", v(s + "w13.weight", 2 * hidden, C)
        yield b + "ffn_down.weight", "BF16", "id", v(s + "w2.weight", C, hidden)
    yield "refcomp.out_norm.weight", "F32", "id", v(p + "out_norm.weight", C)
    yield "refcomp.proj1.weight", "BF16", "id", v(p + "proj1.weight", D, X * C)
    yield "refcomp.proj2.weight", "BF16", "id", v(p + "proj2.weight", D, D)
    yield "refcomp.skip.weight", "BF16", "id", v("refcomp_projection.weight", D, X * Z)
    yield "refcomp.skip.bias", "F32", "id", v("refcomp_projection.bias", D)


class Experts:
    """The `experts` section: per layer the blobs of its routed experts."""

    def __init__(self, src: Source, m: dict):
        self.src, self.n = src, m["moe_n_experts"]
        self.h, self.ff = int(m["dim"] * m["moe_alpha"]), int(m["dim"] * m["moe_ffn_dim_multiplier"])
        h, ff, E = self.h, self.ff, self.n
        if h % 64 or ff % 64:
            raise S.ConvertError("NVFP4 experts need widths that are multiples of 64")
        self.blob = 2 * ff * S.nvfp4_row_bytes(h) + h * S.nvfp4_row_bytes(ff) + S.NVFP4_TAIL
        self.layers = []
        for l in range(m["moe_start_from_layer"], m["n_layers"]):
            p = f"layers.{l}.feed_forward.experts."
            off = [src.need(p + w + part, dt, (E, *shape))
                   for w, r, c in (("gate_up_proj", 2 * ff, h), ("down_proj", h, ff))
                   for part, dt, shape in (("_packed", "U8", (r, c // 2)), ("_block_scale", "F8_E4M3", (r, c // 16)),
                                           ("_global_scale", "F32", ()))]
            self.layers.append((l, off))
        self.total = self.blob * E * len(self.layers)

    def layout_text(self) -> bytes:
        step = self.blob * self.n
        head = ("# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); "
                "an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n" % (self.n, self.total))
        return (head + "".join("%d %d %d %d %d\n" % (l, S.NVFP4, S.NVFP4, i * step, self.blob)
                               for i, (l, _) in enumerate(self.layers))).encode()

    def chunks(self, pool, depth: int = 8):
        jobs = ((str(self.src.path), l, off, self.h, self.ff, e, min(EXPERTS_PER_JOB, self.n - e))
                for l, off in self.layers for e in range(0, self.n, EXPERTS_PER_JOB))
        for b in S.bounded_imap(pool, _expert_blobs, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


def _expert_blobs(args) -> bytes | str:
    path, layer, off, h, ff, e0, n = args

    def part(i, shape, dtype=np.uint8):
        count, size = int(np.prod(shape)), np.dtype(dtype).itemsize
        return np.fromfile(path, dtype=dtype, count=count * n, offset=off[i] + e0 * count * size).reshape(n, *shape)

    codes, scales, s_gu = part(0, (2 * ff, h // 2)), part(1, (2 * ff, h // 16)), part(2, (), "<f4")
    dcodes, dscales, s_d = part(3, (h, ff // 2)), part(4, (h, ff // 16)), part(5, (), "<f4")
    for s in (scales, dscales):
        if (s >= 0x7F).any():
            return f"layer {layer}, experts {e0}..: a block scale that is negative or NaN"
    out = []
    for e in range(n):
        tail = np.array([s_gu[e], s_gu[e], s_d[e], 0.0], dtype="<f4")
        if not (np.isfinite(tail).all() and (tail[:3] > 0).all()):
            return f"layer {layer}, expert {e0 + e}: a matrix scale that is not finite and positive"
        # rows [0, ff) are the gate's, [ff, 2 ff) the up projection's
        out += [nvfp4_rows(codes[e], scales[e]).tobytes(), nvfp4_rows(dcodes[e], dscales[e]).tobytes(), tail.tobytes()]
    return b"".join(out)


def check_params(m: dict) -> None:
    want = {"attention_pattern": "gdn3_global1", "residual_type": "block_attnres", "qwen_gating_style": "headwise",
            "qknorm": True, "embedding_norm": True, "gdn_split_ab": True, "moe_router_type": "linear",
            "refcomp_encoder": "transformer", "expert_format": "nvfp4", "chat_format": "v1", "sliding_window": -1}
    bad = [f"{k} = {m.get(k)!r}" for k, x in want.items() if m.get(k) != x]
    if bad:
        raise S.ConvertError("params.json: not a model this converter knows: " + ", ".join(bad))


def model_kv(m: dict, name: str) -> dict:
    A, t = ARCH + ".", m["text_tokenizer_spec"]
    return {
        "general.architecture": ARCH, "general.type": "model", "general.name": name,
        "general.file_type": 40, "general.quantization_version": 2,
        A + "block_count": m["n_layers"],
        A + "context_length": m["max_seqlen"],
        A + "embedding_length": m["dim"],
        A + "vocab_size": m["text_vocab"],
        A + "feed_forward_length": int(m["dim"] * m["ffn_dim_multiplier"]),
        A + "leading_dense_block_count": m["moe_start_from_layer"],
        A + "attention.head_count": m["n_heads"],
        A + "attention.head_count_kv": m["n_kv_heads"],
        A + "attention.key_length": m["head_dim"],
        A + "attention.layer_norm_rms_epsilon": m["norm_eps"],
        A + "attention.full_attention_interval": 4,
        A + "rope.freq_base": m["rope_theta"],
        A + "gdn.key_head_count": m["gdn_inner_dim"] // m["gdn_head_dim"],
        A + "gdn.value_head_count": m["gdn_v_heads"],
        A + "gdn.head_length": m["gdn_head_dim"],
        A + "attn_res.block_size": m["block_attnres_block_size"],
        A + "expert_count": m["moe_n_experts"],
        A + "expert_used_count": m["moe_router_topk"],
        A + "expert_latent_length": int(m["dim"] * m["moe_alpha"]),
        A + "expert_feed_forward_length": int(m["dim"] * m["moe_ffn_dim_multiplier"]),
        A + "final_logit_softcapping": m["loss_softcap"],
        A + "audio.codebook_count": m["n_codebooks"],
        A + "audio.codebook_size": m["codebook_size"],
        A + "audio.context_codebook_count": m["context_codebooks"],
        A + "audio.eoa_token_id": m["eoa_id"],
        A + "audio.padding_token_id": m["audio_pad_id"],
        A + "refcomp.block_count": m["refcomp_enc_layers"],
        A + "refcomp.embedding_length": m["refcomp_enc_dim"],
        A + "refcomp.latent_length": m["refcomp_latent_dim"],
        A + "refcomp.attention.key_length": m["refcomp_enc_head_dim"],
        A + "refcomp.group_max": m["refcomp_x"],
        A + "refcomp.group_tts": m["refcomp_x_tts"],
        A + "refcomp.group_asr": m["refcomp_x_asr"],
        "tokenizer.zonos3.vocab_size": t["vocab_size"],
        "tokenizer.zonos3.offset": t["offset"],
        "tokenizer.ggml.bos_token_id": t["bos"],
        "tokenizer.ggml.eos_token_id": t["eos"],
    }


def codec_encoder_files(folder) -> list[tuple[str, pathlib.Path]]:
    """(section, file) of the codec's encoder in `folder`; none without a folder."""
    files = [(f"audio/{name}", pathlib.Path(folder) / f"{name}.safetensors") for name in CODEC_ENCODER] if folder else []
    for _, path in files:
        S.read_safetensors_header(path)
    return files


def pack_meta(meta: dict) -> bytes:
    return json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def add_codec_encoder(a, source_record, die) -> None:
    """--codec-encoder with --into: the encoder joins a zonos3 pack, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    try:
        files = codec_encoder_files(a.codec_encoder)
        m = ModelFile(a.into)
        meta = json.loads(m.read("meta"))
        if meta.get("arch") != ARCH:
            die(f"{a.into} is no {ARCH} pack")
        if f"audio/{CODEC_ENCODER[-1]}" in m.names():
            die(f"{a.into} has a codec encoder already")
        undone = []
        for section, path in files:
            if section in m.names():           # of a run that was broken off
                continue
            meta.setdefault("sources", []).append(source_record(path))
            undo = pathlib.Path(a.undo_dir) / path.stem
            append_section(a.into, section, str(path), pack_meta(meta), str(undo))
            undone.insert(0, str(undo))
            m = ModelFile(a.into)
            if not m.verify(section) or not m.verify("meta"):
                die(f"{a.into}: {section} does not read back as written; --roll-back with --undo-dir {undo} takes it out")
    except (S.ConvertError, ValueError, OSError) as e:
        die(str(e))
    print(f"done: {a.into}, {len(m.names())} sections. --roll-back takes one --undo-dir at a time, in this order: {', '.join(undone)}")


def build(a, Job, fingerprint, die) -> None:
    d, out, decoder = pathlib.Path(a.checkpoint), pathlib.Path(a.out), pathlib.Path(a.decoder)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        extra = codec_encoder_files(a.codec_encoder)
        params = json.loads((d / "params.json").read_text(encoding="utf-8"))
        m = params["model"]
        check_params(m)
        src = Source(d / "model.safetensors")
        experts = Experts(src, m)
        tokenizer = d / m["text_tokenizer_spec"]["path"]
        if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != m["text_tokenizer_spec"]["sha256"]:
            raise S.ConvertError(f"{tokenizer.name}: not the tokenizer params.json names")
    except (S.ConvertError, OSError, KeyError) as e:
        die(f"{type(e).__name__}: {e}")
    encoder, name = d / m["wave_encoder"], a.name or "ZONOS3 Small"
    partial, w = S.stage_pack(out)
    job, ok = Job(w), False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            job.file("tokenizer/superbpe.json", tokenizer)
            job.chunks("experts", experts.chunks(pool))
            job.bytes("experts.layout", experts.layout_text())
            t0, parts, info = time.time(), [], {}
            for n, ty, how, x in tensors(src, m):
                x = np.ascontiguousarray(x, dtype=np.float32)
                raw = S.q8_0(x.reshape(-1)) if ty == "Q8_0" else bf16(x) if ty == "BF16" else x.astype("<f4").tobytes()
                info[n] = {"type": ty, "type_id": TYPE_ID[ty], "shape": [int(s) for s in reversed(x.shape)],
                           "bytes": len(raw), "how": how}
                parts.append(raw)
            unread = sorted(set(src.t) - src.used)
            if unread:
                raise S.ConvertError("checkpoint tensors nothing reads: " + ", ".join(unread[:8]))
            for n, off in zip(info, w.add_parts("gguf", parts, TENSOR_ALIGN)):
                info[n]["offset"] = off
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            job.file("audio/encoder", encoder)
            job.file("audio/decoder", decoder)
            for section, path in extra:
                job.file(section, path)
            used = sorted({t.pop("how") for t in info.values()})
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                            for p in (src.path, encoder, decoder, *(path for _, path in extra))],
                "gguf_kv": model_kv(m, name),
                "tensors": info,
                "checkpoint": {"source": params.get("source"),
                               "experts_nvfp4": "E2M1 codes, E4M3 block scales and FP32 matrix scales as stored",
                               "projections": "Q8_0 from BF16 (ggml reference rounding)",
                               "transforms": {k: METHODS[k] for k in used}},
            }
            job.bytes("meta", pack_meta(meta))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
