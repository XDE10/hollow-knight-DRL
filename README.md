# HKRL — Hollow Knight: Sisters of Battle

**English** · [简体中文](README.zh-CN.md)

HKRL trains and runs a neural policy for Sisters of Battle using a C# Mod, PyTorch, and FlatBuffers. It extends [myouo/hk_Rl](https://github.com/myouo/hk_Rl) under the [MIT license](LICENSE).

## Install and play

Install Python 3.10 or later and the native Windows or Linux version of Hollow Knight `1.5.78.11833`. On Steam, select **Previous version** under Betas. Install [Modding API v77](https://github.com/hk-modding/api/releases/tag/1.5.78.11833-77) with [Lumafly](https://themulhima.github.io/Lumafly/). Use a save with Sisters of Battle unlocked in the Hall of Gods, then close the game.

Clone this repository and run the commands from `hollow-knight-DRL/src`. Replace slot `2` with your save slot.

### Windows PowerShell

```powershell
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL/src
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ./python
& .\.venv\Scripts\python.exe scripts/install_mod.py
& .\.venv\Scripts\python.exe scripts/sisters/play.py --save-slot 2
```

The equivalent launcher is `.\scripts\windows\play_sisters.ps1 -SaveSlot 2`.

### Linux

```bash
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL/src
python3 -m venv .venv
.venv/bin/python -m pip install -e ./python
.venv/bin/python scripts/install_mod.py
.venv/bin/python scripts/sisters/play.py --save-slot 2
```

The installer verifies and installs the Mod and FlatBuffers runtime. The launcher downloads and verifies the champion from the [Release](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion). If Steam detection fails, pass the same `--game-root` to both scripts. Use `--preflight` to check launch prerequisites or `--output runs/episode.json` to save the result.

## Evaluation and training

Parallel evaluation uses the native Linux game. Run these commands in `src/` with your Python environment active:

```bash
python scripts/sisters/eval_parallel.py --mode eval \
  --game-root "/path/to/Hollow Knight" --save-slot 2 \
  --run-dir runs/eval --episodes 4 --workers 2 --nographics

python scripts/sisters/train_offline_wm_iql.py --help
python scripts/sisters/train_online_ppo.py --help
```

The pipeline uses offline IQL and a three-model world ensemble, followed by world-model-regularized PPO and GRPO-PPO. The Release provides the inference and world models. Reproducing training requires the original replay data, metadata, and initial checkpoints. The online trainer also uses the [world-model validation data](src/models/sisters_champion/world_model/validation.json).

Use `--output` for offline artifacts and `--work-dir` for online checkpoints. For online resume, reuse `--work-dir` with `--resume` and keep the associated `.pt` and `.bin` files together. Use a separate directory for each job.

The historical champion won 100 of 100 fights, including 65 without taking damage, at normal speed and nail damage. The evaluation used Mod SHA-256 `abf9f0ca1b109384c06ddcac40caa4c63c91b334f600e568f01b8db84abf474d`. [Historical receipts](src/models/sisters_champion/formal100_receipts.tar.gz)

[Contributing](.github/CONTRIBUTING.md) · [Code of conduct](.github/CODE_OF_CONDUCT.md) · [Security](.github/SECURITY.md)
