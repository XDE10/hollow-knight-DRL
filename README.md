# HKRL — Hollow Knight 战斗姐妹深度强化学习项目

[![CI](https://github.com/XDE10/hollow-knight-DRL/actions/workflows/ci.yml/badge.svg)](https://github.com/XDE10/hollow-knight-DRL/actions/workflows/ci.yml)
[![C# Mod Build](https://github.com/XDE10/hollow-knight-DRL/actions/workflows/mod-build.yml/badge.svg)](https://github.com/XDE10/hollow-knight-DRL/actions/workflows/mod-build.yml)

基于《空洞骑士》（Hollow Knight）内部结构化状态环境 `HKRLEnvMod (C#)` + `PyTorch` + `FlatBuffers`，通过 **离线 IQL + 三集成世界模型 → 在线世界模型正则 PPO → 辐辉 1 伤早停 GRPO-PPO + 低温退火** 三阶段深度强化学习，训练出可直接部署于游戏内原速运行的**战斗姐妹（Sisters of Battle）纯神经网络策略**。

> 本项目基于开源框架 [myouo/hk_Rl](https://github.com/myouo/hk_Rl) 扩展，保留原 MIT 许可与提交历史。

---

## 核心实机战绩

在 **1.0× 原速、1× 骨钉伤害、9 格血、0 灵魂、零外挂推理服务** 的条件下，于 **100 个全新未见随机种子（`19900001..19900100`）** 上实机验收。冠军回执对应的历史 Mod SHA-256 为 `abf9f0ca…`。当前安装器下载 Mod `0.8.1`（SHA-256 `cc7591e8…`），沿用同一份冠军模型，百局成绩待重新验收。

| 训练阶段 | 100 场胜率 | 全场无伤 | 三姐妹阶段无伤 | 场均受伤 |
| :--- | :---: | :---: | :---: | :---: |
| 阶段 1 · 离线 IQL + AWR + 三集成世界模型 | 100%（30/30 验证） | 0% | 0% | 3.27 格 |
| 阶段 2 · 在线世界模型正则 PPO | **100 / 100 (100%)** | 31 / 100 (31%) | — | 1.33 格 |
| **阶段 3 · 辐辉 GRPO-PPO + 低温退火（最终冠军）** | **100 / 100 (100%)** | **65 / 100 (65%)** | **67 / 100 (67%)** | **0.47 格** |

* **项目全景说明文档（DreamerV3 思想演进 + 模型/训练图解 + 常见 Q&A）**：[`docs/project_guide.md`](docs/project_guide.md)
* 完整算法原理、世界模型血统与消融对比：[`docs/sisters_champion.md`](docs/sisters_champion.md)
* 详细环境配置与存档准备指南：[`docs/setup_guide.md`](docs/setup_guide.md)
* 百局逐场验收回执与校验和：[`models/sisters_champion/README.md`](models/sisters_champion/README.md)

---

## 3 步快速上手（无需安装 .NET / flatc）

### 第 1 步：克隆仓库并安装 Python 依赖

支持 Windows 和原生 Linux 版《空洞骑士》，需要 Python 3.10+。下面是 Windows PowerShell 命令：

```powershell
git clone --depth 1 https://github.com/XDE10/hollow-knight-DRL.git
cd hollow-knight-DRL
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ./python
```

Linux 在仓库根目录执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ./python
```

Python 绑定随包安装。开发者可把 `./python` 改成 `"./python[dev]"` 安装测试工具，也可用 `conda env create -f environment.yml` 和 `conda activate hkrl`。

### 第 2 步：安装 Mod（一键自动定位游戏目录）

1. 在 Steam 库右键《空洞骑士》，打开「属性 → 测试版」，选择 `1.5.78.11833`（Previous version）。等 Steam 下载完成，在游戏主菜单确认版本。切换游戏版本前建议备份现有存档。
2. 退出游戏，用 [Lumafly](https://themulhima.github.io/Lumafly/) 选中这份游戏并安装 Modding API。已实测 `1.5.78.11833` 搭配 [Modding API v77](https://github.com/hk-modding/api/releases/tag/1.5.78.11833-77)。
3. 在游戏中确认有一个存档能从神居诸神堂进入「战斗姐妹」，记下槽号并退出。新玩家需先解锁该挑战，或使用自己已有的兼容神居存档。Windows 的标准存档目录是 `%USERPROFILE%\AppData\LocalLow\Team Cherry\Hollow Knight`，其中 `user1.dat` 到 `user4.dat` 对应槽 1 到 4。如需对照本文成绩，请使用 9 格血、0 灵魂和纯粹骨钉。

安装器通过 Steam 注册表或 `libraryfolders.vdf` 查找游戏，校验并安装 GitHub Release 的 `HKRLEnvMod-0.8.1.dll` 和 NuGet 的 `Google.FlatBuffers.dll`。已有安装可再次运行同一命令更新。Windows 可使用刚建好的虚拟环境执行：

```powershell
& .\.venv\Scripts\python.exe scripts/install_mod.py

# 如需手动指定游戏目录：
& .\.venv\Scripts\python.exe scripts/install_mod.py --game-root "E:/SteamLibrary/steamapps/common/Hollow Knight"
```

Linux 将命令中的 Python 替换为 `.venv/bin/python`。已激活 Conda 或 venv 时也可直接使用 `python`。

### 第 3 步：运行一局战斗姐妹

首次运行会自动从 GitHub Release [`v1.0.0-sisters-champion`](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion) 下载 `sisters_champion.bin`（`17.38 MB`）并完成 SHA-256 校验，随后弹出 `1280×720` 游戏窗口实时演示：

```powershell
.\scripts\windows\play_sisters.ps1 -SaveSlot 2 -Output runs/first-episode.json
```

把 `2` 换成实际槽号。只有一个存档时可省略 `-SaveSlot`。第 2 步手动指定了游戏目录时，这里也加上同一个 `-GameRoot "游戏目录"`。PowerShell 阻止脚本执行时，可直接运行 Python：

```powershell
& .\.venv\Scripts\python.exe scripts/sisters/play.py --save-slot 2 --output runs/first-episode.json
```

```bash
.venv/bin/python scripts/sisters/play.py --output runs/first-episode.json
```

可在命令加 `--preflight`（PowerShell 用 `-Preflight`），检查正式启动会使用的存档、运行库、模型、端口和协议编码。预检确认存档文件存在，解锁状态请在游戏内确认。正式启动会在指定位置生成实机回执，记录胜负、Unity 种子及模型和 Mod 的 SHA-256。

---

## 百局并行评估与训练代码

所有战斗姐妹相关脚本统一收口在 `scripts/sisters/`：

```bash
# 多核原生 Linux，默认会自动下载冠军模型
python scripts/sisters/eval_parallel.py \
  --mode eval \
  --game-root "/path/to/Hollow Knight" \
  --run-dir runs/formal100 \
  --first-seed 19900001 --episodes 100 --workers 16 --nographics
```

建议先用 `--mode smoke --workers 1` 验证一局。多个并行批次应使用独立的 `--run-dir`。有多个存档时使用 `--save-slot N`。需要图形模式时安装 `xvfb-run`。

CPU 核数少时，可用 `--startup-stagger SECONDS` 错开各进程的首次启动，减少同时加载 Unity 和存档时的资源争用。

训练入口包含离线 IQL、世界模型训练和在线 PPO。重现历史训练需要原始回放、审计元数据及初始 checkpoint。当前 Release 提供推理模型和世界模型，尚未发布其余训练输入。命令行参数可通过以下命令查看：

```bash
python scripts/sisters/train_offline_wm_iql.py --help
python scripts/sisters/train_online_ppo.py --help
```

在线训练的 checkpoint、训练记录和评估回执都写到 `--work-dir`，离线训练的产物写到 `--output`。这两个参数都可以指向本地目录或已挂载的网盘目录。在 Colab 先挂载自己的 Google Drive，再指定例如 `--work-dir "/content/drive/MyDrive/HKRL/online-ppo"`。在线训练续跑时使用原来的 `--work-dir`，并加上 `--resume`。每个目录只运行一个训练任务。

续跑需要匹配的 `champion.pt` 和 `champion.bin`。使用 `--continuous` 时还需要匹配的 `latest.pt` 和 `latest.bin`。权重与轮次记录先写入 `.checkpoint-update/`，进程中断后可用同一个 `--work-dir` 和 `--resume` 完成已登记的更新。续跑会验证新旧格式的权重配对。文件缺失、为空或不匹配时会报错，请恢复配套文件或用新的 `--work-dir` 从头训练。

---

## 极简项目结构

```text
HKRL/
├── configs/
│   ├── sisters_train.yaml         # 扁平独立训练/通信配置（无嵌套继承）
│   ├── sisters_task.yaml          # 扁平独立战斗姐妹竞技场配置
│   └── sisters_acceptance.json    # 百局验收标准配置
├── docs/
│   ├── project_guide.md           # 项目全景说明（DreamerV3 演进 + 模型训练图解 + Q&A）
│   ├── setup_guide.md             # 环境配置与排障手册（Modding API / 存档 / 源码编译）
│   ├── sisters_champion.md        # 三阶段世界模型 + RL 算法原理与实验结果
│   └── diagrams/                  # 网络结构、系统闭环与实验结果配图
├── models/
│   └── sisters_champion/          # 冠军模型元数据、百局回执与自动下载落盘目录
├── mod/
│   ├── HKRLEnvMod/                # C# 环境服务端 + 原生 V2 注意力 GRU 推理内核
│   ├── ci-stubs/                  # CI 编译桩程序集
│   └── ci-tests/                  # C# 输入注入冒烟测试
├── python/
│   ├── hkrl/                      # Gymnasium 环境封装、FlatBuffers 协议与工具库
│   └── tests/                     # 精简核心单测（含配置完整性与零硬编码守护）
├── schema/
│   └── hkrl.fbs                   # C# 与 Python 共用的 FlatBuffers 唯一协议定义
└── scripts/
    ├── install_mod.py             # 一键自动查找 Steam 并安装预编译 HKRLEnvMod.dll
    ├── build_mod_ci.sh            # C# Mod CI 编译脚本
    ├── gen_schema.sh              # FlatBuffers 绑定生成脚本
    ├── windows/play_sisters.ps1   # Windows PowerShell 一键启动脚本
    └── sisters/                   # 演示、并行评估与三阶段训练流水线
```

---

## 本地质量检查（开发者 / CI）

```bash
# 用 flatc 23.5.26 生成协议绑定并运行 ruff、mypy、pytest
make check

# 验证 C# Mod CI 编译（需要 .NET 8 SDK 与 flatc 23.5.26）
bash scripts/build_mod_ci.sh
```

## License

MIT — 详见 [`LICENSE`](LICENSE)。

本项目通过 Modding API 与 Team Cherry 的《空洞骑士》交互。请使用合法取得的游戏副本，并遵守游戏及 Modding API 的使用条款。参与开发见 [贡献指南](CONTRIBUTING.md) 和 [社区行为准则](CODE_OF_CONDUCT.md)，安全问题见 [SECURITY.md](SECURITY.md)。
