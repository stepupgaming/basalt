# tests/models/zonos3/text/make_goldens.py - writes goldens.json next to it: expected values from ZONOS 3's Python.
#   python make_goldens.py <the Python's repository> <prompt_cases.json> <tokenizer.json>
# The case file comes from the reference C++ runtime's generator, which runs that Python; only what speech needs is kept.
# Tags are spelled by the
# repository itself. Mixed random text is added here, its token ids from the tokenizers library.
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

repo, cases_path, tokenizer_path = sys.argv[1:4]
sys.path.insert(0, repo)
from zonos3.tags import normalize  # noqa: E402

cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
out = {k: cases[k] for k in (
    "tokenizer_json", "rows", "rows_too_long", "shear", "tags", "pause_bucket", "pause_surface", "drop_short_pauses",
    "drop_enclosing_quote", "chunk_max_frames", "chat_ids", "tts", "voice_frames", "history_codes", "uniforms")}
out["programs"] = [p for p in cases["programs"] if p["kind"] != "text_once"]
out["sampler"] = {k: cases["sampler"][k] for k in ("audio", "column")}
out["real"] = {k: cases["chat"][k] for k in ("chat_ids", "tts", "voice_frames", "history_codes")}

rng = random.Random(3)
pieces = ["[laughs]", "<um>", "<laugh/>", "[Speaker 2]", "[speaker:1]", "(sighs)", "**", "*", "<b>", "</b>", "[", "]", "<", ">",
          "laughter", "LAUGHING", "Hésitation", "ǅ", "ß", "İ", "ſ", "ﬁ", "漢字", "かな", "한국", "[pause:0.5]", "[music]", "<|x|>",
          "\u200b", "\u00a0", "\x1c", "\r\n", "\t", " ", " ", " ", "12345", "٣", "½", "?!", "...", "—", "“", "”", "e\u0301", "👍🏽",
          "{laugh}", "|", "/", ":", "sound effects", "x", "The", "don't", "<s2>", "http://a.b/c", "&amp;", "\n\n"]
mixed = ["".join(rng.choice(pieces) for _ in range(rng.randint(1, 9))) for _ in range(250)]
tokenizer = Tokenizer.from_file(tokenizer_path)
out["tags"] = [[t, normalize(t)] for t in [c[0] for c in cases["tags"]] + mixed]
out["real"]["ids"] = [[t, tokenizer.encode(t, add_special_tokens=False).ids] for t in mixed]

target = Path(__file__).with_name("goldens.json")
target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8", newline="\n")
print(target, target.stat().st_size)
