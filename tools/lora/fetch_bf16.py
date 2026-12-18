"""Fetch only the BF16 tensors a LoRA touches from Qwen/Qwen4-35B-A3B (ranged HTTP reads, ~2.7 GB, not 67 GB).

  python fetch_bf16.py --lora lora-dir --out bf16/dense_bf16.safetensors
"""
import argparse, json, os, struct
from huggingface_hub import HfFileSystem, hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch

REPO = 'Qwen/Qwen4-35B-A3B'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--lora', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    wm = json.load(open(hf_hub_download(REPO, 'model.safetensors.index.json')))['weight_map']
    L = safe_open(os.path.join(a.lora, 'adapter_model.safetensors'), 'pt')
    want = sorted({'model.language_model.' + k.split('base_model.model.model.')[1][:-len('.lora_A.weight')] + '.weight'
                   for k in L.keys() if k.endswith('.lora_A.weight')})
    by = {}
    for w in want: by.setdefault(wm[w], []).append(w)
    fs = HfFileSystem(); out = {}
    for shard, names in sorted(by.items()):
        with fs.open(f'{REPO}/{shard}', 'rb', block_size=1 << 20) as f:
            n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
            for w in names:
                h = hdr[w]; assert h['dtype'] == 'BF16', (w, h['dtype'])
                s, e = h['data_offsets']; f.seek(base + s); raw = f.read(e - s)
                out[w] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(h['shape']).clone()
        print(shard, len(names), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save_file(out, a.out, metadata={'repo': REPO})
    print(len(out), 'tensors ->', a.out)

if __name__ == '__main__':
    main()
