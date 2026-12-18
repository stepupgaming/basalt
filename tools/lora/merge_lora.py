"""Merge a PEFT LoRA for Qwen4-35B-A3B into side copies of a Basalt pack's dense_i8 and dense sections.

Reads the pack only. Writes <out>/dense_i8.bin and <out>/dense.bin, byte-identical to the pack's sections except the
LoRA's targets. Serve them with BASALT_VARIANT_DIR (docs/community/lora-switch.md).

  python merge_lora.py --pack PACK.basalt --lora lora-dir --out lora-dir/basalt
Row orders (GGUF value-head order) were measured against Qwen's BF16 weights on 2026-12-13: value heads are stored
grouped by key head in HF and tiled in the pack (perm below).
"""
import argparse, json, os, sys
import numpy as np, torch
from safetensors import safe_open

BASALT_TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')   # basalt's tools/ (model_file.py)
sys.path.insert(0, BASALT_TOOLS)
import model_file as mfmod

NV, NK, HD = 32, 16, 128          # value heads, key heads, linear-attn head dim
VH = np.array([2 * i + j for j in range(NV // NK) for i in range(NK)])   # pack head h <- HF head VH[h]
def vrows(width): return (VH[:, None] * width + np.arange(width)).ravel()
V_IDX = vrows(HD)                                                    # 4096 value channels
QKV_IDX = np.concatenate([np.arange(4096), 4096 + V_IDX])           # q,k as is; v reordered

# lora module -> (pack name, section, how)
MAP = {
    'self_attn.q_proj': ('attn_q', 'i8', None), 'self_attn.k_proj': ('attn_k', 'i8', None),
    'self_attn.v_proj': ('attn_v', 'i8', None), 'self_attn.o_proj': ('attn_output', 'i8', None),
    'mlp.shared_expert.gate_proj': ('ffn_gate_shexp', 'i8', None),
    'mlp.shared_expert.up_proj': ('ffn_up_shexp', 'i8', None),
    'mlp.shared_expert.down_proj': ('ffn_down_shexp', 'i8', None),
    'linear_attn.in_proj_qkv': ('attn_qkv', 'i8', ('rows', QKV_IDX)),
    'linear_attn.in_proj_z': ('attn_gate', 'i8', ('rows', V_IDX)),
    'linear_attn.out_proj': ('ssm_out', 'i8', ('cols', V_IDX)),
    'linear_attn.in_proj_a': ('ssm_alpha', 'bf16', ('rows', VH)),
    'linear_attn.in_proj_b': ('ssm_beta', 'bf16', ('rows', VH)),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True); ap.add_argument('--lora', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bf16', help='BF16 originals of the targets (fetch_bf16.py): round once from them, as the pack did')
    ap.add_argument('--check', action='store_true', help='with --bf16: no LoRA, must rebuild the pack bytes exactly')
    ap.add_argument('--edit-from', help='stock pack this --pack was edited from (e.g. abliterated): the int8 tensors that '
                    'differ are rebuilt from --bf16 plus the edit, kept within half a step of the pack codes')
    ap.add_argument('--scale', type=float, default=1.0,
                    help='extra strength on top of alpha/r (1.0 = as trained)')
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.lora, 'adapter_config.json')))
    s = cfg['lora_alpha'] / (cfg['r'] ** 0.5 if cfg.get('use_rslora') else cfg['r']) * a.scale
    mf = mfmod.ModelFile(a.pack); meta = json.loads(mf.read('meta'))
    T = meta['dense_i8']['tensors']
    i8 = bytearray(mf.read('dense_i8')); dn = bytearray(mf.read('dense'))
    dix = {}
    for line in mf.read('dense.index').decode().splitlines():
        if line.startswith('#'): continue
        p = line.split(); dix[p[0]] = (int(p[2]), int(p[3]), int(p[4]))   # type, offset, bytes
    if a.edit_from:
        mf0 = mfmod.ModelFile(a.edit_from); T0 = json.loads(mf0.read('meta'))['dense_i8']['tensors']
        i80 = mf0.read('dense_i8'); edits = 0
    lora = safe_open(os.path.join(a.lora, 'adapter_model.safetensors'), 'pt')
    keys = sorted(k[:-len('.lora_A.weight')] for k in lora.keys() if k.endswith('.lora_A.weight'))
    src = safe_open(a.bf16, 'pt') if a.bf16 else None
    n = 0; worst = 0.0; same = 0
    for k in keys:
        layer = int(k.split('.layers.')[1].split('.')[0]); mod = k.split(f'.layers.{layer}.')[1]
        pname, kind, how = MAP[mod]; name = f'blk.{layer}.{pname}.weight'
        A = lora.get_tensor(k + '.lora_A.weight').float(); B = lora.get_tensor(k + '.lora_B.weight').float()
        d = (B @ A).numpy() * s * (0 if a.check else 1)
        if how and how[0] == 'rows': d = d[how[1]]
        if how and how[0] == 'cols': d = d[:, how[1]]
        if kind == 'i8':
            t = T[name]; o, ni, no = t['offset'], t['in'], t['out']; so = t['scales_offset']
            c = np.frombuffer(i8, np.int8, no * ni, o).reshape(no, ni)
            sc = np.frombuffer(i8, np.float32, no, so)
            if src is not None:
                b = src.get_tensor('model.language_model.' + k.split('base_model.model.model.')[1] + '.weight').float().numpy()
                if how and how[0] == 'rows': b = b[how[1]]
                if how and how[0] == 'cols': b = b[:, how[1]]
                if a.edit_from:
                    t0 = T0[name]
                    c0 = np.frombuffer(i80, np.int8, no * ni, t0['offset']).reshape(no, ni)
                    s0 = np.frombuffer(i80, np.float32, no, t0['scales_offset'])
                    if not (np.array_equal(c0, c) and np.array_equal(s0, sc)):
                        e = c.astype(np.float32) * sc[:, None] - c0.astype(np.float32) * s0[:, None]
                        # the edited pack fixes each true weight to within half a step of its code: start from the
                        # BF16 original plus the measured edit, kept inside that range, so it rebuilds the pack exactly
                        top = 127 * sc[:, None]
                        b = np.clip(b + e, np.maximum((c - 0.49) * sc[:, None], -top), np.minimum((c + 0.49) * sc[:, None], top))
                        # each row's largest weight sets its scale: pin it to exactly 127 steps
                        j = np.abs(b).argmax(1); rws = np.arange(no)
                        b[rws, j] = np.sign(c[rws, j]) * top[:, 0]
                        edits += 1
                w = b + d
            else:
                w = c.astype(np.float32) * sc[:, None] + d
            ns = (np.abs(w).max(1) / 127).astype(np.float32); ns[ns == 0] = 1
            nc = np.clip(np.rint(w / ns[:, None]), -127, 127).astype(np.int8)
            same += int(np.array_equal(nc, c) and np.array_equal(ns, sc))
            if a.edit_from and not np.array_equal(nc, c): print("  codes off:", name, int((nc != c).sum()), "of", nc.size)
            elif a.edit_from and not np.array_equal(ns, sc): print("  scales off:", name, int((ns != sc).sum()), float(np.abs(ns - sc).max() / sc.max()))
            i8[o:o + no * ni] = nc.tobytes(); i8[so:so + 4 * no] = ns.tobytes()
            rel = np.linalg.norm(d) / np.linalg.norm(w)
        else:
            ty, o, nb = dix[name]; assert ty == 4 and nb == d.size * 2, (name, ty, nb)
            w = torch.frombuffer(dn, dtype=torch.bfloat16, count=d.size, offset=o).float().numpy().reshape(d.shape)
            nw = torch.from_numpy(w + d).to(torch.bfloat16)
            dn[o:o + nb] = nw.view(torch.int16).numpy().tobytes()
            rel = np.linalg.norm(d) / np.linalg.norm(w)
        worst = max(worst, rel); n += 1
    if a.edit_from: print(f'{edits} edited tensors taken from {a.pack}')
    if a.check:
        print(f'check: {same} of {sum(1 for k in keys if MAP[k.split(".layers.")[1].split(".",1)[1]][1]=="i8")} int8 tensors rebuilt byte for byte')
        return
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'dense_i8.bin'), 'wb').write(i8)
    open(os.path.join(a.out, 'dense.bin'), 'wb').write(dn)
    json.dump({'lora': a.lora, 'scale': a.scale, 'from_bf16': bool(a.bf16), 'alpha_over_r': s / a.scale, 'targets': n, 'pack': a.pack},
              open(os.path.join(a.out, 'merge.json'), 'w'), indent=1)
    print(f'merged {n} targets, largest change {worst:.3%} of a weight matrix -> {a.out}')

if __name__ == '__main__':
    main()
