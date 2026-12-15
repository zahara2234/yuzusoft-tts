# 云端炼丹环境镜像备份与复用指南（AutoDL / RunPod / Docker）

本指南回答一个核心工程问题：**训练跑完销毁 GPU 机器后，如何把这次 H800 上验证通过的炼丹环境永久保存下来，下次开新卡几分钟内原样续炼（或加新角色、做 v2 迭代）？**

---

## 三种备份方案对比（按推荐优先级）

| 方案 | 适用场景 | 优点 | 注意事项 / 坑点 |
|---|---|---|---|
| **方案 A：Dockerfile + 镜像仓库（GHCR / 阿里云 ACR）** | 跨平台永久复用（AutoDL、RunPod、Vast.ai 通用） | 版本完全锁死、不绑定单家云厂商、可通过 GitHub Actions 免费云端构建 | AutoDL 拉取自定义镜像时优先用**阿里云容器镜像服务 ACR（个人版免费）**，拉取速度最快 |
| **方案 B：一键还原脚本 `docker/bootstrap_autodl.sh`** | 下次直接租 AutoDL 官方 `PyTorch 2.5.1 / CUDA 12.4` 基础镜像 | **最轻便零维护**：约 90 秒用 `uv` + 国内源装完所有依赖并跑通 20 项单测 | 每次开新实例执行 1 条命令；底模通过内置 ModelScope 多线程工具拉取 |
| **方案 C：云平台控制台「保存镜像」** | **仅当旧实例尚未销毁**，且以后只在同平台继续炼 | 控制台点两下即可把系统盘打包成私有镜像，下次租卡直接选「我的镜像」 | **只打包系统盘 `/`（不含数据盘）**，且若实例已销毁则无法回溯保存 |

---

## 方案 A：用本仓库的 Dockerfile 固化永久云端镜像

本仓库已提供验证通过的 `docker/Dockerfile` 与 `docker/requirements-train.txt`，精确锁定了本次 H800 成功训练的依赖组合：
- 基础镜像：`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel`
- 关键防踩坑约束：强制锁定 `torch==2.5.1+cu124` 与 `torchaudio==2.5.1+cu124`，防止安装 `qwen-tts==0.1.1` 时被 pip 偷偷升级到不兼容的 CUDA 13 wheel；锁定 `transformers==4.57.3` 与 `tokenizers==0.22.2`；预装 `sox`、`ffmpeg`、`faster-whisper`、`modelscope`、`hf_xet`。

### 方式 1：GitHub Actions 零本地流量自动构建推送到 GHCR
1. 将本仓库推到 GitHub。
2. 打开仓库页 **Actions → Build and push training Docker image (GHCR) → Run workflow**。
3. 构建完成后会得到 `ghcr.io/<你的用户名>/yuzusoft-tts-train:cu124-v1`，永久保存在 GitHub Packages。

### 方式 2：推送到阿里云 ACR（AutoDL 速度最快）
```bash
docker build -t registry.cn-hangzhou.aliyuncs.com/<你的命名空间>/yuzusoft-tts-train:cu124-v1 -f docker/Dockerfile .
docker push registry.cn-hangzhou.aliyuncs.com/<你的命名空间>/yuzusoft-tts-train:cu124-v1
```
在 AutoDL 控制台「镜像 → 添加自定义镜像」填入该地址即可直接开机使用。

---

## 方案 B：无自定义镜像时，90 秒一键还原 AutoDL 环境

即使不维护任何 Docker 镜像，下次在 AutoDL 随便租一台 **PyTorch 2.5.1 / Python 3.12 / CUDA 12.4** 官方镜像的 H800/A800，只需要：

```bash
git clone https://github.com/ChainFoxBot/yuzusoft-tts.git
cd yuzusoft-tts

# 1. 自动装系统工具 + 锁版本 uv 依赖 + 跑通 20 项等价性测试 + ModelScope 多线程拉齐 Qwen3-TTS 底模
bash docker/bootstrap_autodl.sh --work ./work
```

如只想安装依赖而不下载底模，加 `--skip-models`。

---

## 方案 C：AutoDL 控制台直接「保存镜像」（如果当前实例还在）

如果你刚刚只是**关机**而**还没点「销毁」**：
1. 进入 AutoDL 控制台 →「容器实例」。
2. 在该实例操作栏点 **「更多」→「保存镜像」**，命名为例如 `yuzusoft-qwen3-tts-cu124-v1`。
3. 等待 2–5 分钟镜像保存完成后，再彻底销毁实例即可。

**务必注意（云平台架构特性）：**
- 平台「保存镜像」**只会保存系统盘 `/`**（Python 环境和所有 pip 包在系统盘里，会被完整保留）。
- **不会保存挂载的数据盘**（底模权重、数据集、训练日志所在的工作目录，销毁实例后会被清空）。

---

## 数据与产物持久化分工（最省钱组合）

不需要把几十 GB 底模塞进 Docker 镜像里，按类型分三层存放最省钱、最快：

1. **代码、配方、锁死依赖、评测指标** → **GitHub 仓库**（免费、永久）
2. **训练产出模型权重与 `speaker_table.pt`** → **Hugging Face 仓库**（免费、低内存无卡实例用 `docker/upload_hf_lowmem.py` 即可在 2 GiB 内存上限内以 ~10–15 MB/s 稳传，不 OOM）
3. **清洗好的 24 kHz 角色音频包与 Replay 包** → **本地留存**（或上传到个人私有对象存储，切勿公开分发游戏原声）
4. **官方底模（Base / CustomVoice / Tokenizer）** → **不需自己备份**，直接用 `docker/download_models_ms.py` 走 ModelScope 国内 CDN 多线程断点续传拉取。
