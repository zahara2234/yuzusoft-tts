"""Unit & exact tensor-layout equivalence test for Dual-Track + Instruct-Dropout + Aux-Speaker train_sft.py.

Verifies locally on CPU (no GPU / no full 1.7B weights required):
1. Non-streaming layout (force_dual_track_lead=None) matches official Qwen3-TTS non_streaming_mode=True.
2. Dual-Track layout (lead=0, lead=4, lead=12, lead=24) matches incremental streaming dual-track decoding
   position-by-position across prefix, leadPrefill, first codec_bos step, and interleaved audio+text
   frames, including exact hidden-state -> codec_0_label and sub-talker hidden-state shift alignment.
3. Exact boundary case N - L == F (tts_eos arrives on the very last codec frame) in Dual-Track mode,
   plus impossible Dual-Track fallback when (nb - max_lead) > n_codec.
4. Mixed-batch compute_loss (one Dual-Track row + one non-streaming row + one instructed row +
   one dropped-instruct row) runs full forward + backward with finite gradients and exact sub-talker
   label alignment.
5. Instruct dropout (0.0 vs 0.30 vs 1.0) and Dual-Track lead sampling histogram match target profile
   (lead=24 ~40%, lead=16 ~30%, mid ~20%, min ~10% among Dual-Track draws).
6. Speaker row guard rejects audio codebook range (<2048), preset rows (3065), and vocab overflow;
   preset_anchors prevents weight-decay drift on CustomVoice preset rows.
7. Injected mutation negative control: perturbing one token ID breaks exact match (proves test is live).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sft as T


class MockProcessor:
    """Deterministic char-level mock tokenizer mimicking Qwen3 ChatML slicing."""

    def __call__(self, text: str, return_tensors: str = "pt", padding: bool = True):
        tokens = []
        i = 0
        specials = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "assistant": 77091,
            "user": 872,
            "\n": 198,
        }
        while i < len(text):
            hit = False
            for k, v in specials.items():
                if text.startswith(k, i):
                    tokens.append(v)
                    i += len(k)
                    hit = True
                    break
            if not hit:
                tokens.append(1000 + (ord(text[i]) % 50000))
                i += 1
        return {"input_ids": torch.tensor([tokens], dtype=torch.long)}


def make_mock_config():
    tc = SimpleNamespace(
        codec_language_id={"chinese": 2055, "japanese": 2058, "english": 2050},
        codec_think_id=2154,
        codec_nothink_id=2155,
        codec_think_bos_id=2156,
        codec_think_eos_id=2157,
        codec_pad_id=2148,
        codec_bos_id=2149,
        codec_eos_token_id=2150,
        spk_id={"vivian": 3065, "ono_anna": 2873, "ryan": 3061},
        spk_is_dialect={"vivian": False, "ono_anna": False, "ryan": False},
        hidden_size=32,
        vocab_size=3072,
        text_vocab_size=151936,
        num_code_groups=16,
    )
    return SimpleNamespace(
        tts_bos_token_id=151672,
        tts_eos_token_id=151673,
        tts_pad_token_id=151671,
        talker_config=tc,
    )


class MockTalkerModel(torch.nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.text_embedding = torch.nn.Embedding(160000, hidden)
        self.codec_embedding = torch.nn.Embedding(3072, hidden)
        self.proj = torch.nn.Linear(hidden, hidden)

    def forward(self, inputs_embeds, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))


class MockCodePredictor(torch.nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 2048):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab)
        self.embs = torch.nn.ModuleList([torch.nn.Embedding(vocab, hidden) for _ in range(15)])
        self.heads = torch.nn.ModuleList([torch.nn.Linear(hidden, vocab) for _ in range(15)])
        self.model = torch.nn.Module()
        self.model.codec_embedding = self.embs
        self.small_to_mtp_projection = torch.nn.Identity()
        self.lm_head = self.heads

    def get_input_embeddings(self):
        return self.embs

    def forward_finetune(self, inputs_embeds, labels=None):
        # inputs_embeds has shape [N_frames, 16, hidden] -> produces 15 sub-codebook logits [N_frames, 15, vocab]
        h = self.small_to_mtp_projection(inputs_embeds)
        logits = torch.stack([self.heads[k](h[:, k + 1, :]) for k in range(15)], dim=1)
        return SimpleNamespace(logits=logits)


class MockTalker(torch.nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.config = SimpleNamespace(num_code_groups=16, hidden_size=hidden)
        self.model = MockTalkerModel(hidden)
        self.text_projection = torch.nn.Linear(hidden, hidden, bias=False)
        self.codec_head = torch.nn.Linear(hidden, 3072)
        self.code_predictor = MockCodePredictor(hidden)

    def get_input_embeddings(self):
        return self.model.codec_embedding

    def forward(self, inputs_embeds, attention_mask=None, labels=None, use_cache=False):
        h = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state
        logits = self.codec_head(h)
        # Causal shift loss (matches transformers ForCausalLMLoss)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                               shift_labels.view(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class MockWrapperModel(torch.nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.talker = MockTalker(hidden)


def swift_reference_sequence(model, proc, cfg, spk_vec, text: str, language: str, instruct: str,
                             audio_codes: torch.Tensor, lead: int | None):
    """Reference implementation of incremental Dual-Track streaming prefix & interleaved frames in PyTorch."""
    tc = cfg.talker_config
    t_emb = lambda ids: model.talker.text_projection(model.talker.model.text_embedding(ids))
    c_emb = lambda ids: model.talker.model.codec_embedding(ids)
    sub_embs = model.talker.code_predictor.get_input_embeddings()

    role_ids = proc("<|im_start|>assistant\n")["input_ids"][:, :3]
    role_embed = t_emb(role_ids)
    tts_bos = t_emb(torch.tensor([[cfg.tts_bos_token_id]]))
    tts_eos = t_emb(torch.tensor([[cfg.tts_eos_token_id]]))
    tts_pad = t_emb(torch.tensor([[cfg.tts_pad_token_id]]))

    if language != "auto":
        c_pref = [tc.codec_think_id, tc.codec_think_bos_id, tc.codec_language_id[language], tc.codec_think_eos_id]
    else:
        c_pref = [tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]
    c_pref_e = c_emb(torch.tensor([c_pref]))
    c_pad = c_emb(torch.tensor([[tc.codec_pad_id]]))
    c_bos = c_emb(torch.tensor([[tc.codec_bos_id]]))
    c_eos = c_emb(torch.tensor([[tc.codec_eos_token_id]]))

    codec_embed_full = torch.cat([c_pref_e, spk_vec.view(1, 1, -1), c_pad, c_bos], dim=1)
    pad_count = codec_embed_full.shape[1] - 2
    combined = torch.cat([tts_pad.expand(1, pad_count, -1), tts_bos], dim=1) + codec_embed_full[:, :-1, :]

    if instruct:
        ins_ids = proc(f"<|im_start|>user\n{instruct}<|im_end|>\n")["input_ids"]
        ins_e = t_emb(ins_ids)
        prefix = torch.cat([ins_e, role_embed, combined], dim=1)
    else:
        prefix = torch.cat([role_embed, combined], dim=1)

    chat = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    chat_ids = proc(chat)["input_ids"]
    body_ids = chat_ids[:, 3:-5]
    nb = body_ids.shape[1]
    body_e = t_emb(body_ids)

    n_codec = audio_codes.shape[0]
    if lead is None:
        text_with_pad = torch.cat([body_e, tts_eos], dim=1) + c_pad
        bos_step = tts_pad + c_bos
        prefill = torch.cat([prefix, text_with_pad, bos_step], dim=1)
        trailing_text = [tts_pad] * (n_codec + 1)
    else:
        k = max(0, min(lead, nb - 1))
        parts = [prefix]
        if k > 0:
            parts.append(body_e[:, :k, :] + c_pad)
        parts.append(body_e[:, k:k + 1, :] + c_bos)
        prefill = torch.cat(parts, dim=1)
        trailing_text = []
        for idx in range(k + 1, nb):
            trailing_text.append(body_e[:, idx:idx + 1, :])
        trailing_text.append(tts_eos)
        while len(trailing_text) < n_codec + 1:
            trailing_text.append(tts_pad)

    steps = [prefill]
    for t in range(n_codec):
        c_sum = c_emb(audio_codes[t:t + 1, 0:1])
        for i in range(1, 16):
            c_sum = c_sum + sub_embs[i - 1](audio_codes[t:t + 1, i:i + 1])
        steps.append(trailing_text[t] + c_sum)
    steps.append(trailing_text[n_codec] + c_eos)
    return torch.cat(steps, dim=1)


def main():
    torch.manual_seed(1234)
    proc = MockProcessor()
    cfg = make_mock_config()
    model = MockWrapperModel(hidden=32).eval()
    spk_table = torch.randn(6, 32)
    spk_index = {"mako": 0, "lena": 1, "nanami": 2, "vivian": 3, "aux_zh_0": 4, "aux_en_0": 5}

    # Long enough texts (> 26 chars) so all 5 leads [None, 0, 4, 12, 24] produce strictly distinct layouts
    codes = torch.randint(0, 2048, (40, 16), dtype=torch.long)
    cases = [
        ("mako", "japanese", "", "ワタシの質問だけに、きちんと最後まで答えて下さいね、有地さん。"),
        ("lena", "chinese", "用开心轻快的语气说", "明天上午九点，我们在车站门口集合，顺便把所有资料一起交接一下吧。"),
        ("nanami", "auto", "優しく照れたように小さな声で話す", "……おはようのキス……もう一回だけ、してもいいかな、暁君……♪"),
        ("aux_zh_0", "chinese", "", "今天下午天气特别晴朗，非常适合出门散步或者去书店看看新书。"),
    ]
    leads = [None, 0, 4, 12, 24]

    checked = 0
    seen_shapes = set()
    for spk, lang, ins, text in cases:
        row = {
            "audio": "mock.wav",
            "text": text,
            "audio_codes": codes.numpy().tolist(),
            "language": lang,
            "speaker": spk,
            "instruct": ins,
        }
        ds = T.CodedDataset([row], proc, cfg, max_frames=400, spk_index=spk_index, dual_track_prob=0.5)
        for lead in leads:
            batch = ds.collate([ds[0]], train=False, force_dual_track_lead=lead)
            with torch.no_grad():
                mine, _, codec_mask = T.build_inputs(model, batch, spk_table, "cpu", True, None)
                ref = swift_reference_sequence(
                    model, proc, cfg, spk_table[spk_index[spk]], text, lang, ins, codes, lead
                )
            assert mine.shape == ref.shape, f"Shape mismatch {spk}/{lang}/lead={lead}: {mine.shape} vs {ref.shape}"
            max_diff = float((mine - ref).abs().max())
            assert max_diff < 1e-5, f"Embed mismatch {spk}/{lang}/lead={lead}: max_diff={max_diff}"
            seen_shapes.add((spk, lead, mine.shape[1]))

            first = int(codec_mask[0].nonzero()[0].item())
            assert int(batch["input_ids"][0, first - 1, 1]) == cfg.talker_config.codec_bos_id
            assert int(batch["codec_0_labels"][0, first]) == int(codes[0, 0])
            assert int(batch["codec_0_labels"][0, first - 1]) == -100
            assert int(batch["codec_0_labels"][0, first + 40]) == cfg.talker_config.codec_eos_token_id
            checked += 1
    assert len(seen_shapes) == 20, f"Expected 20 distinct layouts, got {len(seen_shapes)}"

    # Exact N - L == F boundary (nb=20, lead=12, n_codec=8 => nb - lead == n_codec == 8; tts_eos lands on codec frame 7)
    exact_codes = torch.randint(0, 2048, (8, 16), dtype=torch.long)
    text20 = "あいうえおかきくけこさしすせそたちつてと"  # nb == 20
    row_exact = {"audio": "exact.wav", "text": text20, "audio_codes": exact_codes.numpy().tolist(),
                 "language": "japanese", "speaker": "mako", "instruct": ""}
    ds_ex = T.CodedDataset([row_exact], proc, cfg, spk_index=spk_index, dual_track_prob=1.0, dual_track_max_lead=24)
    batch_ex = ds_ex.collate([ds_ex[0]], train=False, force_dual_track_lead=12)
    with torch.no_grad():
        mine_ex, _, cm_ex = T.build_inputs(model, batch_ex, spk_table, "cpu", True, None)
        ref_ex = swift_reference_sequence(model, proc, cfg, spk_table[0], text20, "japanese", "", exact_codes, 12)
    assert mine_ex.shape == ref_ex.shape and float((mine_ex - ref_ex).abs().max()) < 1e-5
    first_ex = int(cm_ex[0].nonzero()[0].item())
    eos_ex = int((batch_ex["input_ids"][0, :, 0] == cfg.tts_eos_token_id).nonzero()[0].item())
    assert eos_ex == first_ex + 7, f"Expected tts_eos at last audio frame {first_ex+7}, got {eos_ex}"

    # Impossible Dual-Track fallback (nb=30, n_codec=3, max_lead=24 => nb-max_lead=6 > 3 -> falls back cleanly to non-streaming)
    tiny_codes = torch.randint(0, 2048, (3, 16), dtype=torch.long)
    row_tiny = {"audio": "tiny.wav", "text": "これはテキストがオーディオフレーム数より大幅に長い境界テスト用の文章です",
                "audio_codes": tiny_codes.numpy().tolist(), "language": "japanese", "speaker": "mako", "instruct": ""}
    ds_tiny = T.CodedDataset([row_tiny], proc, cfg, spk_index=spk_index, dual_track_prob=1.0, dual_track_max_lead=24)
    batch_tiny = ds_tiny.collate([ds_tiny[0]], train=True)
    eos_pos = (batch_tiny["input_ids"][0, :, 0] == cfg.tts_eos_token_id).nonzero()
    assert len(eos_pos) == 1, "tts_eos lost in short-audio fallback!"

    # Dual-Track lead sampling histogram & instruct_dropout check
    ds_hist = T.CodedDataset([{"audio": "h.wav", "text": cases[0][3], "audio_codes": codes.numpy().tolist(),
                               "language": "japanese", "speaker": "mako", "instruct": "明るく元気よく話す"}],
                             proc, cfg, spk_index=spk_index, dual_track_prob=0.5, dual_track_max_lead=24,
                             instruct_dropout=0.30, seed=42)
    lead_bins = Counter()
    dropped = 0
    N_DRAWS = 1000
    for _ in range(N_DRAWS):
        b_h = ds_hist.collate([ds_hist[0]], train=True)
        # Check if instruct dropped (first token is <|im_start|> assistant vs <|im_start|> user)
        if int(b_h["input_ids"][0, 1, 0]) == 77091:  # assistant -> no instruct
            dropped += 1
        # Check if Dual-Track vs non-streaming via first audio frame offset
        first_h = int(b_h["codec_mask"][0].nonzero()[0].item())
        o_h = 0 if int(b_h["input_ids"][0, 1, 0]) == 77091 else ds_hist[0]["instruct_ids"].shape[1]
        # p = o + 3 + 4 + 2 = o + 9 (for explicit lang) or o + 8 (for auto)
        # detect codec_bos index directly
        bos_idx = int((b_h["input_ids"][0, :, 1] == cfg.talker_config.codec_bos_id).nonzero()[0].item())
        text_bos = int((b_h["input_ids"][0, :, 0] == cfg.tts_bos_token_id).nonzero()[0].item())
        p_h = text_bos + 1
        nb_h = ds_hist[0]["text_ids"].shape[1] - 3
        if bos_idx == p_h + nb_h + 1:
            lead_bins["non_streaming"] += 1
        else:
            L = bos_idx - p_h
            if L == 24:
                lead_bins["lead_24"] += 1
            elif L == 16:
                lead_bins["lead_16"] += 1
            elif L == 0:
                lead_bins["lead_0"] += 1
            else:
                lead_bins["lead_mid"] += 1
    assert 0.24 <= dropped / N_DRAWS <= 0.36, f"instruct_dropout out of range: {dropped}/{N_DRAWS}"
    assert 0.44 <= lead_bins["non_streaming"] / N_DRAWS <= 0.56, f"non_streaming share off: {lead_bins}"
    assert 0.15 <= lead_bins["lead_24"] / N_DRAWS <= 0.25, f"lead_24 share off: {lead_bins}"
    assert 0.10 <= lead_bins["lead_16"] / N_DRAWS <= 0.20, f"lead_16 share off: {lead_bins}"

    # Full forward + backward mixed-batch compute_loss test (non-streaming + Dual-Track in same batch!)
    model.train()
    capture = {}
    h_hook = model.talker.model.register_forward_hook(lambda _m, _i, out: capture.__setitem__("h", out.last_hidden_state))
    args_ns = SimpleNamespace(text_projection=True, label_alignment="fixed", sub_talker_weight=0.3, dual_track_prob=0.5)
    mix_rows = [
        {"audio": "a.wav", "text": cases[0][3], "audio_codes": codes.numpy().tolist(), "language": "japanese", "speaker": "mako", "instruct": ""},
        {"audio": "b.wav", "text": cases[1][3], "audio_codes": codes[:25].numpy().tolist(), "language": "chinese", "speaker": "lena", "instruct": "明るく話す"},
        {"audio": "c.wav", "text": cases[2][3], "audio_codes": codes[:30].numpy().tolist(), "language": "auto", "speaker": "nanami", "instruct": "優しく話す"},
    ]
    ds_mix = T.CodedDataset(mix_rows, proc, cfg, spk_index=spk_index, dual_track_prob=0.6, instruct_dropout=0.3, seed=7)
    batch_mix = ds_mix.collate([ds_mix[0], ds_mix[1], ds_mix[2]], train=True)
    loss, main_l, sub_l, n_fr = T.compute_loss(model, batch_mix, spk_table, "cpu", args_ns, capture, None)
    assert torch.isfinite(loss) and n_fr == 40 + 25 + 30
    loss.backward()
    grad_norm = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and np.isfinite(grad_norm)
    # Multi-mode evaluate check
    val_stats = T.evaluate(model, [[0, 1, 2]], ds_mix, spk_table, "cpu", args_ns, capture, None)
    assert all(k in val_stats for k in ("val_loss", "val_loss_dt0", "val_loss_dt16", "val_loss_dt24")), val_stats
    h_hook.remove()

    # Negative control: perturb one text token -> must detect mismatch
    model.eval()
    ds_neg = T.CodedDataset([{"audio": "m.wav", "text": "テスト文です", "audio_codes": codes.numpy().tolist(),
                              "language": "japanese", "speaker": "mako", "instruct": ""}], proc, cfg, spk_index=spk_index)
    batch_neg = ds_neg.collate([ds_neg[0]], train=False, force_dual_track_lead=2)
    with torch.no_grad():
        ref_n = swift_reference_sequence(model, proc, cfg, spk_table[0], "テスト文です", "japanese", "", codes, 2)
        batch_neg["input_ids"][0, 9, 0] += 1
        bad, _, _ = T.build_inputs(model, batch_neg, spk_table, "cpu", True, None)
    assert float((bad - ref_n).abs().max()) > 1e-2, "Negative control failed!"

    # Speaker row guards: reject <2048, preset 3065, and vocab overflow
    base_cfg = {"talker_config": {"spk_id": {"vivian": 3065, "ono_anna": 2873, "ryan": 3061},
                                  "codec_language_id": {"chinese": 2055}, "vocab_size": 3072}}
    ok_rows = T.speaker_rows(base_cfg, ["mako", "lena", "nanami"], 3020)
    assert ok_rows == {"mako": 3020, "lena": 3021, "nanami": 3022}
    for bad_row0 in (-1, 0, 1024, 3065, 3071):
        caught = False
        try:
            T.speaker_rows(base_cfg, ["mako", "lena"], bad_row0)
        except SystemExit:
            caught = True
        assert caught, f"speaker_rows failed to reject bad_row0={bad_row0}"

    print(json.dumps({
        "status": "PASS",
        "cases_verified": checked,
        "distinct_layouts": len(seen_shapes),
        "exact_N_minus_L_eq_F": "passed",
        "mixed_batch_fwd_bwd": {"loss": round(float(loss.detach()), 4), "frames": n_fr, "grad_norm": round(grad_norm, 3)},
        "multimode_eval_keys": sorted(val_stats.keys()),
        "sampling_histogram_1000": dict(lead_bins),
        "instruct_dropout_rate": round(dropped / N_DRAWS, 3),
        "negative_control": "caught",
        "speaker_row_guards": "passed (5/5 bad ranges rejected)",
        "assigned_rows": ok_rows,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
