import os
import json
from pathlib import Path
from transformers import AutoTokenizer

snap_root = Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit/snapshots"
snap = sorted(snap_root.iterdir())[0]
out_dir = Path(os.environ.get("YUZU_WORK", Path(__file__).resolve().parent.parent / "work")) / "test_tok_export"
out_dir.mkdir(parents=True, exist_ok=True)

slow = AutoTokenizer.from_pretrained(str(snap), use_fast=False)
fast = AutoTokenizer.from_pretrained(str(snap), use_fast=True)
fast.save_pretrained(str(out_dir))
reloaded = AutoTokenizer.from_pretrained(str(out_dir), use_fast=True)

test_strings = [
    "<|im_start|>assistant\nワタシの質問だけに、答えて下さい。<|im_end|>\n",
    "<|im_start|>user\n明るく元気よく話す<|im_end|>\n",
    "今日は2026年12月15日、気温は18.5℃！#テスト #123 1234567890",
    "……おはようのキス……したいな♪ ぷっ、あはははっ！",
    "明天上午9点半，我们去咖啡店把API v2.3.1的bug修一下吧。",
    "Hey! Let's check #42 and 2026-12-15 before 10:30 AM.",
]

diffs = []
for s in test_strings:
    a = slow.encode(s, add_special_tokens=False)
    b = reloaded.encode(s, add_special_tokens=False)
    if a != b:
        diffs.append({"text": s, "slow": a, "fast": b})

tok_json = out_dir / "tokenizer.json"
print(json.dumps({
    "snap": str(snap),
    "had_tokenizer_json_in_snap": (snap / "tokenizer.json").exists(),
    "exported_tokenizer_json_exists": tok_json.exists(),
    "exported_tokenizer_json_bytes": tok_json.stat().st_size if tok_json.exists() else 0,
    "tested_strings": len(test_strings),
    "slow_vs_fast_diffs": diffs,
}, ensure_ascii=False, indent=2))
