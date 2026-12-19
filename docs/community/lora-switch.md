# LoRA switch: a LoRA per request, full speed, no second model copy

Basalt has no LoRA support, and applying a LoRA at run time costs speed. This branch merges a Qwen4-35B-A3B LoRA
offline into small side copies of the pack's sections, then lets the server swap those bytes on the card per request,
by model name. One loaded model serves both: ask for the LoRA's name and you get the LoRA, ask for anything else and
you get the normal weights.

Measured on Basalt 0.9.0 and an RTX 5060 Ti (16 GB) with `Qwen4-35B-A3B-Abliterated-NVFP4.basalt` and the Panda-1 creative-writing LoRA:

- switch in ~50 ms (the first one after a load ~1.5 s, see below); generation speed unchanged (about 150 tok/s on prose, with or without it)
- disk: +1.4 GB per pack for the merged sections; RAM: +2.7 GB pinned (both versions kept); VRAM: +0
- after switching back, the card holds the pack's bytes exactly (checked byte for byte at run time)

## Why it's cheap

A LoRA on attention, linear attention and the shared expert only changes two small pack sections: `dense_i8`
(int8 codes + FP32 row scales, 1.3 GiB) and `dense` (BF16, where `ssm_alpha` / `ssm_beta` live). The routed experts,
which are most of the 34 GB, are untouched. LoRAs that target routed experts (`mlp.experts.*`) do not work with this.

## Using your own LoRA

1. **Check it fits.** It must be a PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`) trained on
   `Qwen/Qwen4-35B-A3B`. Every entry in `target_modules` must be one of: `q_proj`, `k_proj`, `v_proj`, `o_proj`
   (full attention), `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` (linear attention), or the
   shared expert's `gate_proj` / `up_proj` / `down_proj`. LoRAs on the routed experts (`mlp.experts.*`) or on another
   base model won't merge (the script stops on an unknown module). rsLoRA (`use_rslora`) is handled.
2. **Build this branch** as the main README says for your platform (Windows: MSVC 19.44 / toolset 14.44; 14.50 and
   14.29 failed for us).
3. **Merge** with the three commands above, using your LoRA's folder. Run `--check` first.
4. **Pick a model name** for it and serve: `BASALT_VARIANT_DIR=<your lora>\basalt`, `BASALT_VARIANTS=<your-name>=1`.
   Clients that send `"model": "<your-name>"` get the LoRA; everything else gets the normal model.
5. **Check it worked:** the engine log shows `variant <dir>: ... kept twice in RAM` at load, `variant 1 in place in ...`
   on the first LoRA request, and `variant check: block 0 bytes differ ...` (must be 0). Answers should clearly differ
   between the two names. Use the LoRA card's recommended temperature.

One LoRA per process for now.

## Merging (tools/lora)

```
pip install torch safetensors huggingface_hub numpy
# 1. only the BF16 originals the LoRA touches (~2.7 GB of ranged reads, not 67 GB)
python tools/lora/fetch_bf16.py --lora <lora dir> --out bf16/dense_bf16.safetensors
# 2. prove the rounding path: with no LoRA it must rebuild the pack's int8 tensors byte for byte ("250 of 250")
python tools/lora/merge_lora.py --pack <pack.basalt> --lora <lora dir> --bf16 bf16/dense_bf16.safetensors --out x --check
# 3. merge, then list the BF16 tensors that changed
python tools/lora/merge_lora.py --pack <pack.basalt> --lora <lora dir> --bf16 bf16/dense_bf16.safetensors --out <lora dir>/basalt
python tools/lora/changed_list.py --pack <pack.basalt> --dir <lora dir>/basalt
```

- Always merge from the BF16 originals (`--bf16`). Merging into the already-rounded int8 weights and rounding again
  loses about half the LoRA (measured gain 0.33-0.65 instead of 1.0).
- `--scale 0.5` sets strength (1.0 = as trained).
- **Edited packs** (e.g. an abliterated pack made from the same base) add `--edit-from <stock pack>`: the int8 tensors
  that differ are rebuilt from the BF16 originals plus the measured edit, kept within half a rounding step of the
  edited pack's codes, so `--check` rebuilds the edited pack exactly too; then the LoRA goes on top, rounded once.
- Each pack needs its own merged folder. Folders for two packs have the same file sizes, so pairing them wrongly is
  not caught; `merge.json` records the pack.
- Row orders: the pack stores linear-attention value heads tiled (pack head h = HF head 2*(h%16)+h//16), measured on
  Qwen4-35B-A3B; `MAP` / `VH` in `merge_lora.py`. Another base model needs them re-measured.

## Serving

```
set BASALT_VARIANT_DIR=<lora dir>\basalt;<lora dir>\basalt-other-pack   # one merged folder per pack, ';' between
set BASALT_VARIANTS=qwen4-panda1=1                # model name(s) that get the LoRA
basalt serve --model <pack.basalt> ...
```

At each load Basalt takes the folder whose `merge.json` `"pack"` has the loaded pack's file name; with no match the
switch is off for that pack and LoRA requests get an error saying why, never another pack's weights.

Requests with `"model": "qwen4-panda1"` get the LoRA; any other name gets the normal weights. Before a switch the
server waits for running requests to finish, so clients on different weights take turns. A switch drops cached
conversations (their K/V came from the other weights), so the next turn of an older chat re-reads its history once.

## What the patch changes

The weights stay where Basalt placed them on the card; the switch only overwrites those bytes, so every device
pointer and captured CUDA graph stays valid and no VRAM is added.

Engine (C++):

| File | Change |
|---|---|
| `include/basalt/core/variant_hook.hpp` (new) | A small global hook (`select(int)`, `current()`) so the serve code can switch weights without knowing the model code. |
| `src/models/qwen4exp/load/variant.hpp/.cpp` (new) | `variant::prepare`, at load: picks the folder in `BASALT_VARIANT_DIR` whose `merge.json` names the loaded pack; two pinned host copies of the placed `dense_i8` device block (the pack's and the variant's), each tensor's codes and scales put where `DenseI8::place_plan` placed them; the changed BF16 tensors from `dense_changed.txt`, found with `WeightTable::find`. `select(n)`: sync, `cudaMemcpy` of the block and of each small tensor, sync. On the first switch it first copies the card's current bytes back as the "normal" copy (so switching back is exact, including bytes no tensor owns) and logs `variant check: N bytes differ` against the pack, which should be 0. That is the ~1.5 s first switch. |
| `src/models/qwen4exp/load/weights.cpp` | Calls `variant::prepare` after the `dense_i8` placement when `BASALT_VARIANT_DIR` is set; refused with several GPUs. |
| `CMakeLists.txt` | Builds `variant.cpp` into `model_qwen4exp`. |
| `src/program/serve/commands.cpp` | New engine command `VARIANT N` (0.8.0 removed PROBE): refused without the hook or while a batch slot decodes; if N changes, drops every kept conversation (slots, parked in RAM, the disk tier), then switches. Replies `VARIANT now=N`. |

Server (Python):

| File | Change |
|---|---|
| `serve/engine/process_control.py` | `variant(n)` sends `VARIANT N` and waits for the reply. |
| `serve/service_load.py` | `set_variant(n)` under the queue and control locks (an ended engine is started first); `reply_name()`, `variant_now()`. |
| `serve/router.py` | Reads `BASALT_VARIANTS`; each turn carries the variant it needs. A model's queued requests go in order up to the first that needs the other weights; once that model's running requests end, the worker switches it in place ("switching weights", no unload), then lets them go. Other loaded models are not held up. Variant names map to the model used last and are listed in `/v1/models` as copies of it. |
| `serve/handler.py` | Maps the requested model name to its variant and passes it to the router. |
| `serve/api/openai.py`, `serve/api/anthropic.py`, `serve/handler_chat.py`, `serve/handler_raw.py` | Replies carry the requested name (`svc.reply_name()`), e.g. `qwen4-panda1`. |

## Known gaps

- One LoRA at a time (variant 1).
- Tested on Windows with MSVC 19.44 (VS 2022 toolset 14.44) and CUDA 13.2, one GPU.
