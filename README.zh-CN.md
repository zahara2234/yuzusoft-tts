# 柚子社（Yuzusoft）角色语音合成：3 位女主，支持日语、普通话、英语与情绪指令（Qwen3-TTS）

[English](README.md) · **简体中文**

**非官方柚子社（ゆずソフト）角色语音合成（TTS）模型：收录《千恋*万花》的常陆茉子（`mako`）、蕾娜·列支敦瑙尔（`lena`）与《RIDDLE JOKER》的在原七海（`nanami`）共 3 位角色。按说话人 ID 直接合成，无需参考音频；支持日语、标准普通话、英语及中英混说，支持自然语言情绪指令（`instruct`），并针对 Dual-Track 低延迟流式合成做过训练对齐。基于 `Qwen3-TTS-12Hz-1.7B-CustomVoice` 纯全量 fp32 微调。粉丝自制，与柚子社官方、发行商及声优均无关。**

- **模型权重：** [teemola/yuzusoft-qwen3-tts-1.7b](https://huggingface.co/teemola/yuzusoft-qwen3-tts-1.7b)（同时收录单变量对照的 `arm_c1_emo_checkpoint-step-728` 默认推荐版与 `arm_c1_checkpoint-step-728` 无角色标签基线版）。
- **核心文档：** [评测报告](eval/EVAL_RESULTS.md) · [官方微调脚本 Bug 修复与 Dual-Track 改造说明](docs/qwen3-tts-finetuning-fixes.md) · [云端炼丹环境镜像备份与一键还原指南](docs/environment-backup.md)。
- **使用规则：** 生成音频均为 AI 合成，公开发布须明确标注“AI生成”（《人工智能生成合成内容标识办法》，2025-09-01 起施行）；禁止商用、禁止冒充声优或官方；权利方或声优要求时立即下架。详见[权利与合规声明](#权利与合规声明)。

## 声线与数据概览

三位女主各自占用独立的锁定说话人行（`3020–3022`），由筛净参考句经 `Qwen3-TTS-12Hz-1.7B-Base` 声纹编码器取均值初始化并在训练期冻结；底模原有 9 个 `CustomVoice` 预置音色（`vivian`、`serena`、`ono_anna`、`ryan` 等）权重零漂移保留（`preset_max_drift = 0.0`）。

| `speaker` | 行号 | 日文名 | 中文名 | 出处 | 清洗后日语净数据（总量 / 训练集） | 情绪标注训练句 |
|---|---:|---|---|---|---:|---:|
| `mako` | 3020 | 常陸茉子 | 常陆茉子 | 《千恋*万花》 | 2,792 句 · 3.62 h（训练 2,351） | 125 |
| `lena` | 3021 | レナ・リヒテナウアー | 蕾娜·列支敦瑙尔 | 《千恋*万花》 | 2,105 句 · 2.77 h（训练 1,756） | 154 |
| `nanami` | 3022 | 在原七海 | 在原七海 | 《RIDDLE JOKER》 | 2,360 句 · 3.34 h（训练 2,000） | 118 |
| **合计** | — | — | — | — | **7,257 句 · 9.73 h（训练 6,107）** | **397** |

> 完整数据清洗统计（含《千恋*万花》浴室/精神世界 134 句烤入混响剔除、电话/闷音 172 句、消音哔声 7 句、独白回声 94 句及双 ASR 校验）见 [`training_data/DATASET_SUMMARY.json`](training_data/DATASET_SUMMARY.json)；本仓库不分发任何游戏原始音频或逐句剧本台词。

## 快速使用

```python
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 中国大陆网络加速
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel  # pip install qwen-tts transformers==4.57.3

tts = Qwen3TTSModel.from_pretrained(
    "teemola/yuzusoft-qwen3-tts-1.7b",
    subfolder="arm_c1_emo_checkpoint-step-728",  # 推荐默认；也可换 "arm_c1_checkpoint-step-728"
    device_map="cuda",
    dtype=torch.bfloat16,
)

# 1. 日语 + 情绪指令
wavs, sr = tts.generate_custom_voice(
    text="そんなこと言われたら……ちょっと、照れてしまいますよ。",
    speaker="mako",                  # "mako" | "lena" | "nanami"
    language="Japanese",             # "Japanese" | "Chinese" | "English"
    instruct="少し照れながらも、嬉しさを隠せない柔らかな声で話す",
)
sf.write("mako_shy.wav", wavs[0], sr)

# 2. 标准普通话（无参考音频、去日语腔）
wavs, sr = tts.generate_custom_voice(
    text="如果你待会儿顺路经过便利店，帮我带一瓶热乌龙茶回来吧。",
    speaker="lena",
    language="Chinese",
    instruct="开心轻快地笑着说",
)
sf.write("lena_zh.wav", wavs[0], sr)
```

**使用要点：**
- **务必显式传入 `language`**：训练期 75% 样本带显式语种 ID（`p_auto_lang=0.25`），显式指定 `"Chinese"` 或 `"English"` 是保持无日语腔的关键。
- **不要关闭随机采样**：保持默认温度（0.75–0.9）与 top-k（50），贪心解码会让音频 Codec 语言模型复读卡死。
- **Mac 端侧（MLX 8-bit）**：两个权重目录已随模型导出完整的 `tokenizer.json` 与 `speech_tokenizer/`，可直接用 `mlx-audio` 量化到 8-bit（约 2.9 GB）并接入 Dual-Track（`lead=16/24`）实时流式管线。

## 情绪指令列表（`Arm C1+Emo`）

经两阶段高纯度筛选（Stage-2 概率 ≥ 0.65、跨场景保底、1× 自然频率不过采样、人工抽检），共 13 类情绪进入 `Arm C1+Emo` 训练集（其余 2 类候选 `angry_stern`、`solemn_determined` 未达纯度门槛，宁缺毋滥未强行灌水）：

| 类别 | 训练用日语 `instruct` | 句数（`mako` / `lena` / `nanami`） |
|---|---|---:|
| `cheerful`（开心轻快） | `明るく弾むように、笑みを浮かべて嬉しそうに話す` | 92（6 / 84 / 2） |
| `anxious_flustered`（焦急慌张） | `とても焦って慌てふためいたように、早口で必死に話す` | 77（33 / 13 / 31） |
| `shy_happy`（害羞欣喜） | `少し照れながらも、嬉しさを隠せない柔らかな声で話す` | 51（24 / 7 / 20） |
| `surprised_shocked`（吃惊惊讶） | `とても驚いて、びっくりした声で話す` | 38（7 / 18 / 13） |
| `teasing_smug`（调侃捉弄） | `少し意地悪にからかうように、楽しげな含み笑いで話す` | 37（16 / 7 / 14） |
| `gentle_intimate`（温柔贴近） | `優しく穏やかに寄り添うような、柔らかい声で話す` | 29（6 / 12 / 11） |
| `tense_serious`（紧张严肃） | `切迫した危機の中で声を張り詰め、緊張感たっぷりに話す` | 19（15 / 4 / 0） |
| `worried_concerned`（担忧关切） | `相手を気遣い、少し心配そうに話す` | 14（4 / 1 / 9） |
| `exasperated_tsukkomi`（无奈吐槽） | `呆れたように軽くため息をついて、ツッコむように話す` | 12（5 / 1 / 6） |
| `coquettish_clingy`（撒娇黏人） | `甘えてねだるように、甘い声で話す` | 8（3 / 4 / 1） |
| `curious_confused`（好奇疑惑） | `不思議そうに首を傾げながら、興味津々に尋ねる口調で話す` | 7（3 / 2 / 2） |
| `vulnerable_sad`（低落委屈） | `寂しそうに落ち込んで、今にも泣き出しそうな弱い声で話す` | 7（1 / 1 / 5） |
| `jealous_pouty`（吃醋赌气） | `ヤキモチを焼いて少し拗ねたように、ふくれっ面で話す` | 6（2 / 0 / 4） |

## 两组单变量对照与 6 轮评测结论

在单卡 NVIDIA H800 80 GB 上（峰值显存 31.0 GiB），使用完全相同的 8,717 条训练样本、627 条零场景泄露验证集与随机种子（`20261215`），各跑完 2 个 Epoch（每组仅 **7 分 42 秒**），并在全部 6 个 Checkpoint 上跑完 102 条中/日/英 + 情绪指令探针评测：

| Checkpoint | 验证 Loss ↓ | 中文日常 CER ↓ | 中英混/英 CER ↓ | 日文情绪 CER ↓ | 中文情绪 CER ↓ | 音色余弦 ↑ | 3 角色 Top-1 ↑ | 防失控 | 日文情绪 F0 跨度 ↑ | 预置漂移 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm C1 · Ep 1.0 (364) | 2.385 | **0.0044** | 0.0297 | 0.0116 | 0.0083 | 0.9854 | **100.0%** | 0/102 | 46.25 Hz | 0.0 |
| Arm C1 · Ep 1.5 (546) | 2.371 | 0.0068 | 0.0470 | 0.0229 | 0.0082 | 0.9849 | 97.9% | 0/102 | 41.47 Hz | 0.0 |
| **Arm C1 · Ep 2.0 (728)** | 2.364 | **0.0044** | 0.0368 | **0.0069** | 0.0124 | 0.9852 | **100.0%** | **0/102** | 45.26 Hz | **0.0** |
| Arm C1+Emo · Ep 1.0 (364) | 2.389 | 0.0154 | 0.0322 | 0.0190 | 0.0083 | 0.9854 | 98.9% | 0/102 | 39.49 Hz | 0.0 |
| Arm C1+Emo · Ep 1.5 (546) | 2.370 | 0.0181 | **0.0267** | 0.0129 | **0.0063** | 0.9847 | 99.3% | 0/102 | 40.99 Hz | 0.0 |
| **Arm C1+Emo · Ep 2.0 (728)** | **2.362** | 0.0137 | 0.0302 | 0.0183 | **0.0063** | 0.9843 | 98.1% | **0/102** | **54.59 Hz** | **0.0** |

- **怎么选**：想要更鲜明的情绪起伏（日文情绪 F0 跨度 +20.6%、验证集 Loss 与中文情绪 CER 最低）优先选 **`arm_c1_emo_checkpoint-step-728`**；想要最稳的 100% 三角色区分度与最低日常中文 CER（0.0044）可选 **`arm_c1_checkpoint-step-728`**。
- **详细逐角色拆分、验证曲线与 `ja_heldout` 字面 CER 说明**见 [`eval/EVAL_RESULTS.md`](eval/EVAL_RESULTS.md)。

## 炼丹环境备份与复现

本仓库已内置完整的云端环境固化方案（详见 [`docs/environment-backup.md`](docs/environment-backup.md)）：
- `docker/Dockerfile` + `docker/requirements-train.txt`：锁定 CUDA 12.4 + PyTorch 2.5.1 + `qwen-tts==0.1.1` + `transformers==4.57.3` + `faster-whisper` + `hf_xet`，可直接构建推送至 Docker Hub / GHCR / 阿里云 ACR（AutoDL 原生支持拉取自定义镜像）。
- `docker/bootstrap_autodl.sh`：在任意全新 AutoDL / RunPod 机器上 1 条命令约 90 秒完整还原环境并自动通过 20 项 Dual-Track 等价性单测。
- `docker/download_models_ms.py`：国内 ModelScope 多线程断点续传拉取底模（绕过 `hf-mirror` 大文件掉速）。
- `docker/upload_hf_lowmem.py`：专为 AutoDL 无卡模式 2 GiB 内存上限设计的低内存（<400 MB RSS）Hugging Face Xet 分块上传工具。

## 致谢与权利声明

### 致谢
本项目的 Qwen3-TTS 官方训练器 Bug 修复、多说话人锁表、语种 ID + 原生重放 + 本音色伪中文去口音配方，以及 CustomVoice 预置指令重放（R 集）方法，直接参考并基于 [starryark](https://github.com/starryark) 开源的 [makise-kurisu-tts](https://github.com/starryark/makise-kurisu-tts)、[tricolour-tts](https://github.com/starryark/tricolour-tts) 与 [bangdream-tts](https://github.com/starryark/bangdream-tts)。

### 权利与合规声明
- 本仓库代码采用 [Apache-2.0](LICENSE) 许可。
- 模型权重为非官方粉丝作品，与柚子社（ゆずソフト）、NekoNyan、Hikari Field 及相关声优无任何关联；角色、原始语音、剧本及相关商标权利均归原权利人所有。
- 本仓库不分发任何游戏音频或原始台词文本。
- 如权利方或声优本人要求下架，请联系 Hugging Face 仓库维护者（`teemola`），将第一时间处理。
