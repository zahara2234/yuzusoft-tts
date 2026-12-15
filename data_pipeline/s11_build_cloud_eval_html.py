import os
import json
from pathlib import Path

BASE = Path(os.environ.get("YUZU_EVAL", Path(__file__).resolve().parent.parent / "eval_cloud"))
EVAL = BASE / "eval"
SB = json.loads((EVAL / "scoreboard_6ckpts.json").read_text(encoding="utf-8"))

CKPTS = [
    ("arm_c1_checkpoint-step-364", "Arm C1 (无情绪标签) · Ep 1.0 (364)"),
    ("arm_c1_checkpoint-step-546", "Arm C1 (无情绪标签) · Ep 1.5 (546)"),
    ("arm_c1_checkpoint-step-728", "Arm C1 (无情绪标签) · Ep 2.0 (728)"),
    ("arm_c1_emo_checkpoint-step-364", "Arm C1+Emo (+397情绪) · Ep 1.0 (364)"),
    ("arm_c1_emo_checkpoint-step-546", "Arm C1+Emo (+397情绪) · Ep 1.5 (546)"),
    ("arm_c1_emo_checkpoint-step-728", "Arm C1+Emo (+397情绪) · Ep 2.0 (728)"),
]

data_by_ckpt = {}
for cid, _ in CKPTS:
    doc = json.loads((EVAL / cid / "eval_results_enriched.json").read_text(encoding="utf-8"))
    items = []
    for it in doc["items"]:
        wav_name = Path(it["wav"]).with_suffix(".ogg").name
        items.append({
            "cat": it["cat"],
            "spk": it["spk"],
            "lang": it["lang"],
            "text": it["text"],
            "instruct": it.get("instruct", ""),
            "cer": it.get("cer"),
            "sim": it.get("sim_target"),
            "top1": it.get("top1_spk"),
            "dur": it.get("dur"),
            "f0": it.get("prosody", {}).get("f0_med"),
            "rms": it.get("prosody", {}).get("rms_mean"),
            "hyp": it.get("asr_hyp", ""),
            "audio": f"eval/{cid}/wavs/{wav_name}",
        })
    data_by_ckpt[cid] = items

ref_items = data_by_ckpt[CKPTS[0][0]]
probes = []
for idx, r in enumerate(ref_items):
    row = {
        "idx": idx,
        "cat": r["cat"],
        "spk": r["spk"],
        "lang": r["lang"],
        "text": r["text"],
        "instruct": r["instruct"],
        "takes": {cid: data_by_ckpt[cid][idx] for cid, _ in CKPTS},
    }
    probes.append(row)

template = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Yuzusoft 3-Heroine Qwen3-TTS-1.7B 训练对比评测台</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif; background:#0f1117; color:#e6e8ef; margin:0; padding:20px; }
  h1, h3 { margin: 0 0 10px 0; }
  .wrap { max-width: 1540px; margin: 0 auto; }
  .sub { color:#9aa3b2; font-size:13px; margin-bottom:16px; }
  table { width:100%; border-collapse:collapse; margin-bottom:20px; font-size:13px; }
  th, td { border:1px solid #262c3a; padding:7px 9px; text-align:left; }
  th { background:#181c26; color:#b8c2d8; }
  tr.win { background:#142822; }
  .badge { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; }
  .b-mako { background:#22382b; color:#8ef0b5; }
  .b-lena { background:#3d2f18; color:#ffd479; }
  .b-nanami { background:#262947; color:#a9b8ff; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; margin:14px 0 18px 0; padding:12px; background:#161a24; border:1px solid #262c3a; border-radius:10px; align-items:center; }
  select { background:#0f1117; color:#e6e8ef; border:1px solid #323a4d; border-radius:6px; padding:6px 10px; font-size:13px; }
  .card { background:#161a24; border:1px solid #262c3a; border-radius:10px; padding:14px; margin-bottom:14px; }
  .meta { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; font-size:13px; }
  .text { font-size:15px; font-weight:500; margin-bottom:4px; }
  .inst { font-size:12px; color:#f2b866; margin-bottom:10px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:10px; }
  .take { background:#10131b; border:1px solid #252b3b; border-radius:8px; padding:9px; }
  .take.emo { border-color:#3b4d71; }
  .take-h { font-size:12px; font-weight:600; color:#c8d2e6; margin-bottom:5px; }
  .take-m { font-size:11px; color:#96a0b5; margin-top:4px; line-height:1.45; }
  audio { width:100%; height:32px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Yuzusoft 3-Heroine (常陆茉子 / 蕾娜 / 在原七海) Qwen3-TTS-1.7B 训练对比评测台</h1>
  <div class="sub">H800 Full-FT (fp32 master + bf16 autocast, Dual-Track 50% lead&le;24, Preset 零漂移 0.0) &middot; 6 Checkpoints &times; 102 探针 = 612 条实听音频</div>
  <h3>1. 六个 Checkpoint 量化总表（Arm C1 无情绪标签 vs Arm C1+Emo +397高纯度日文情绪）</h3>
  <table>
    <thead>
      <tr>
        <th>Checkpoint</th>
        <th>中文中性 CER &darr;</th>
        <th>中文情绪 CER &darr;</th>
        <th>日文情绪 CER &darr;</th>
        <th>英文混合 CER &darr;</th>
        <th>音色均值 (JA/ZH/EN) &uarr;</th>
        <th>3 角色 Top1 辨识率 &uarr;</th>
        <th>防失控</th>
        <th>日文情绪 F0 跨度 &uarr;</th>
        <th>中文情绪 F0 跨度 &uarr;</th>
      </tr>
    </thead>
    <tbody id="sbBody"></tbody>
  </table>
  <div class="controls">
    <label>类别:
      <select id="fCat">
        <option value="all">全部 (102)</option>
        <option value="emo_zh" selected>中文情绪指令 (emo_zh, 24)</option>
        <option value="emo_ja">日文情绪指令 (emo_ja, 27)</option>
        <option value="zh_neutral">中文日常中性 (zh_neutral, 18)</option>
        <option value="ja_heldout">日文留出原句 (ja_heldout, 18)</option>
        <option value="en_mix">英文 / 中英混合 (en_mix, 15)</option>
      </select>
    </label>
    <label>角色:
      <select id="fSpk">
        <option value="all">全部角色</option>
        <option value="mako">常陆茉子 (mako)</option>
        <option value="lena">蕾娜 (lena)</option>
        <option value="nanami">在原七海 (nanami)</option>
      </select>
    </label>
    <label>对比模式:
      <select id="fMode">
        <option value="top2" selected>精选对比：C1 Ep2 (728) vs C1+Emo Ep2 (728)</option>
        <option value="top4">四强对比：Ep1.0 (364) &amp; Ep2.0 (728) 双臂</option>
        <option value="all6">全部 6 个 Checkpoint 并排</option>
      </select>
    </label>
    <span id="cntInfo" style="color:#8fa0bf;font-size:12px;"></span>
  </div>
  <div id="list"></div>
</div>
<script>
const SB = __SB__;
const CKPTS = __CKPTS__;
const PROBES = __PROBES__;

const sbBody = document.getElementById("sbBody");
for (const [cid, label] of CKPTS) {
  const s = SB[cid];
  const simAvg = ((s.sim_ja + s.sim_zh + s.sim_en + s.sim_emo_ja + s.sim_emo_zh)/5).toFixed(4);
  const tr = document.createElement("tr");
  if (cid.endsWith("728")) tr.className = "win";
  tr.innerHTML =
    "<td><b>" + label + "</b></td>" +
    "<td>" + (s.zh_cer*100).toFixed(2) + "%</td>" +
    "<td>" + (s.emo_zh_cer*100).toFixed(2) + "%</td>" +
    "<td>" + (s.emo_ja_cer*100).toFixed(2) + "%</td>" +
    "<td>" + (s.en_cer*100).toFixed(2) + "%</td>" +
    "<td>" + simAvg + " (" + s.sim_ja.toFixed(3) + " / " + s.sim_zh.toFixed(3) + " / " + s.sim_en.toFixed(3) + ")</td>" +
    "<td>" + (s.id_acc_avg*100).toFixed(1) + "%</td>" +
    "<td>" + s.runaways + " / 102</td>" +
    "<td><b>" + s.emo_ja_f0_std + " Hz</b></td>" +
    "<td>" + s.emo_zh_f0_std + " Hz</td>";
  sbBody.appendChild(tr);
}

function esc(s) {
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function render() {
  const cat = document.getElementById("fCat").value;
  const spk = document.getElementById("fSpk").value;
  const mode = document.getElementById("fMode").value;
  const showIds = mode === "top2"
    ? ["arm_c1_checkpoint-step-728", "arm_c1_emo_checkpoint-step-728"]
    : mode === "top4"
      ? ["arm_c1_checkpoint-step-364", "arm_c1_checkpoint-step-728", "arm_c1_emo_checkpoint-step-364", "arm_c1_emo_checkpoint-step-728"]
      : CKPTS.map(x => x[0]);
  const labelMap = Object.fromEntries(CKPTS);
  const filtered = PROBES.filter(p => (cat === "all" || p.cat === cat) && (spk === "all" || p.spk === spk));
  document.getElementById("cntInfo").textContent = "当前显示 " + filtered.length + " 条探针";
  const list = document.getElementById("list");
  list.innerHTML = "";
  for (const p of filtered) {
    const card = document.createElement("div");
    card.className = "card";
    const spkCls = p.spk === "mako" ? "b-mako" : p.spk === "lena" ? "b-lena" : "b-nanami";
    let h = '<div class="meta"><span class="badge ' + spkCls + '">' + p.spk + '</span>' +
            '<span style="color:#8c98b0">' + p.cat + ' &middot; ' + p.lang + ' &middot; #' + (p.idx+1) + '</span></div>' +
            '<div class="text">' + esc(p.text) + '</div>' +
            '<div class="inst">' + (p.instruct ? "情绪指令: " + esc(p.instruct) : "情绪指令: （无 / 中性基准）") + '</div>' +
            '<div class="grid">';
    for (const cid of showIds) {
      const t = p.takes[cid];
      const emoCls = cid.includes("emo") ? "take emo" : "take";
      h += '<div class="' + emoCls + '">' +
           '<div class="take-h">' + esc(labelMap[cid]) + '</div>' +
           '<audio controls preload="none" src="' + t.audio + '"></audio>' +
           '<div class="take-m">sim=<b>' + t.sim + '</b> (top1=' + t.top1 + ') &middot; CER=' + (t.cer*100).toFixed(1) + '% &middot; ' + t.dur + 's &middot; F0=' + t.f0 + 'Hz<br/>ASR: ' + esc(t.hyp) + '</div>' +
           '</div>';
    }
    h += '</div>';
    card.innerHTML = h;
    list.appendChild(card);
  }
}

document.getElementById("fCat").onchange = render;
document.getElementById("fSpk").onchange = render;
document.getElementById("fMode").onchange = render;
render();
</script>
</body>
</html>
"""

html = (template
    .replace("__SB__", json.dumps(SB, ensure_ascii=False))
    .replace("__CKPTS__", json.dumps(CKPTS, ensure_ascii=False))
    .replace("__PROBES__", json.dumps(probes, ensure_ascii=False)))

out_html = BASE / "eval_compare.html"
out_html.write_text(html, encoding="utf-8")
print("WROTE", out_html, f"({out_html.stat().st_size/1024:.1f} KB)")
