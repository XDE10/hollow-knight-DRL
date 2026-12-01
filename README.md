<a name="english"></a>

# HKRL — Hollow Knight: Sisters of Battle

[English](#english) · [简体中文](#简体中文)

HKRL trains and runs a neural policy for Sisters of Battle using a C# Mod, PyTorch, and FlatBuffers. It extends [myouo/hk_Rl](https://github.com/myouo/hk_Rl) under the [MIT license](LICENSE).

## Install and play

Install Python 3.10 or later and the native Windows or Linux version of Hollow Knight `1.5.78.11833`. On Steam, select **Previous version** under Betas. Install [Modding API v77](https://github.com/hk-modding/api/releases/tag/1.5.78.11833-77) with [Lumafly](https://themulhima.github.io/Lumafly/). Use a save with Sisters of Battle unlocked in the Hall of Gods, then close the game.

Clone this repository and run the commands from `hollow-knight-DRL`. Replace slot `2` with your save slot.

### Windows PowerShell

```powershell
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ./python
& .\.venv\Scripts\python.exe scripts/install_mod.py
& .\.venv\Scripts\python.exe scripts/sisters/play.py --save-slot 2
```

The equivalent launcher is `.\scripts\windows\play_sisters.ps1 -SaveSlot 2`.

### Linux

```bash
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL
python3 -m venv .venv
.venv/bin/python -m pip install -e ./python
.venv/bin/python scripts/install_mod.py
.venv/bin/python scripts/sisters/play.py --save-slot 2
```

The installer verifies and installs HKRLEnvMod and the FlatBuffers runtime. Rerun it when updating to replace older Mod builds. The launcher downloads and verifies the champion from the [Release](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion). If Steam detection fails, pass the same `--game-root` to both scripts. Use `--preflight` to check launch prerequisites or `--output runs/episode.json` to save the result.

## Evaluation and training

Parallel evaluation uses the native Linux game. Run these commands from the repository root with your Python environment active:

```bash
python scripts/sisters/eval_parallel.py --mode eval \
  --game-root "/path/to/Hollow Knight" --save-slot 2 \
  --run-dir runs/eval --episodes 4 --workers 2 --nographics

python scripts/sisters/train_offline_wm_iql.py --help
python scripts/sisters/train_online_ppo.py --help
```

The pipeline uses offline IQL and a three-model world ensemble, followed by world-model-regularized PPO and GRPO-PPO. The Release provides the inference and world models. Reproducing training requires the original replay data, metadata, and initial checkpoints. The online trainer also uses the [world-model validation data](models/sisters_champion/world_model/validation.json).

Use `--output` for offline artifacts and `--work-dir` for online checkpoints. For online resume, reuse `--work-dir` with `--resume` and keep the associated `.pt` and `.bin` files together. Use a separate directory for each job.

The historical champion won 100 of 100 fights, including 65 without taking damage, at normal speed and nail damage. The evaluation used Mod SHA-256 `abf9f0ca1b109384c06ddcac40caa4c63c91b334f600e568f01b8db84abf474d`. [Historical receipts](models/sisters_champion/formal100_receipts.tar.gz)

[Contributing](.github/CONTRIBUTING.md) · [Code of conduct](.github/CODE_OF_CONDUCT.md) · [Security](.github/SECURITY.md)

---

<a name="简体中文"></a>

# HKRL · 空洞骑士战斗姐妹

[English](#english) · [简体中文](#简体中文)

HKRL 使用 C# Mod、PyTorch 和 FlatBuffers 训练并运行战斗姐妹神经网络策略。项目基于 [myouo/hk_Rl](https://github.com/myouo/hk_Rl)，采用 [MIT 许可证](LICENSE)。

## 安装与运行

准备 Python 3.10 或以上版本，以及 Windows 或 Linux 原生版《空洞骑士》`1.5.78.11833`。Steam 的「测试版」选项中选择 **Previous version**。用 [Lumafly](https://themulhima.github.io/Lumafly/) 安装 [Modding API v77](https://github.com/hk-modding/api/releases/tag/1.5.78.11833-77)。确认一个存档能在神居诸神堂进入战斗姐妹，然后退出游戏。

克隆后从 `hollow-knight-DRL` 执行命令。把槽号 `2` 换成自己的存档槽号。

### Windows PowerShell

```powershell
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ./python
& .\.venv\Scripts\python.exe scripts/install_mod.py
& .\.venv\Scripts\python.exe scripts/sisters/play.py --save-slot 2
```

也可使用 PowerShell 启动脚本 `.\scripts\windows\play_sisters.ps1 -SaveSlot 2`。

### Linux

```bash
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL
python3 -m venv .venv
.venv/bin/python -m pip install -e ./python
.venv/bin/python scripts/install_mod.py
.venv/bin/python scripts/sisters/play.py --save-slot 2
```

安装器会校验并安装 HKRLEnvMod 和 FlatBuffers 运行库。更新项目后请重新运行安装器，以替换旧版 Mod。启动器会从 [Release](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion) 下载并校验冠军模型。若无法自动定位游戏，为两个脚本传入同一个 `--game-root`。可加 `--preflight` 检查启动条件，或加 `--output runs/episode.json` 保存运行结果。

## 评估与训练

并行评估使用原生 Linux 游戏。在仓库根目录激活 Python 环境后执行：

```bash
python scripts/sisters/eval_parallel.py --mode eval \
  --game-root "/path/to/Hollow Knight" --save-slot 2 \
  --run-dir runs/eval --episodes 4 --workers 2 --nographics

python scripts/sisters/train_offline_wm_iql.py --help
python scripts/sisters/train_online_ppo.py --help
```

训练依次使用离线 IQL 与三个世界模型、世界模型正则 PPO、GRPO-PPO。Release 提供推理模型和世界模型。复现训练还需要原始回放数据、元数据和初始 checkpoint，在线训练还会读取[世界模型验证数据](models/sisters_champion/world_model/validation.json)。

离线产物写入 `--output`，在线训练写入 `--work-dir`。续跑时使用原来的 `--work-dir` 和 `--resume`，并保留配套的 `.pt` 和 `.bin`。每项任务单独使用一个目录。

历史冠军在原速、原骨钉伤害下取得 100 场全胜，其中 65 场无伤。该评估使用的 Mod SHA-256 为 `abf9f0ca1b109384c06ddcac40caa4c63c91b334f600e568f01b8db84abf474d`。[历史回执](models/sisters_champion/formal100_receipts.tar.gz)

[贡献指南](.github/CONTRIBUTING.md) · [行为准则](.github/CODE_OF_CONDUCT.md) · [安全政策](.github/SECURITY.md)
