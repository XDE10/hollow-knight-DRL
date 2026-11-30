# 环境配置与排障指南

本指南适用于 Windows 和原生 Linux 版《空洞骑士》。建议先按 [README 快速上手](../README.md) 创建并安装 Python 虚拟环境。

---

## 1. 前置条件

1. **正版《空洞骑士》`1.5.78.11833`**。在 Steam 库的「属性 → 测试版」选择这个旧版分支，下载完成后在游戏主菜单确认版本。
2. **安装 Modding API**：
   - 游戏退出后，用 [Lumafly](https://themulhima.github.io/Lumafly/) 安装 Modding API。已验证 [v77](https://github.com/hk-modding/api/releases/tag/1.5.78.11833-77)，安装后 `hollow_knight_Data/Managed/` 下会出现 `MMHOOK_Assembly-CSharp.dll`。
3. **准备一个可进入战斗姐妹的神居存档**：
   - 启动游戏确认任意存档槽（`1～4` 号均可）已进入神居诸神堂，解锁「战斗姐妹（Sisters of Battle）」，建议保持 9 格血、纯粹骨钉（1×）。
   - 只有一个非空存档时，脚本会使用它。存在多个存档时，通过 `--save-slot 2`（PowerShell 用 `-SaveSlot 2`）或环境变量 `HKRL_SAVE_SLOT` 指定已解锁的槽位。检查只能确认文件存在，解锁进度请在游戏里确认。

---

## 2. 安装 Python 依赖与 HKRLEnvMod

```bash
# 1. 安装 Python 包
python -m pip install -e ./python

# 2. 安装预编译 Mod 和 FlatBuffers 运行库
python scripts/install_mod.py
```

* `install_mod.py` 会通过 Windows 注册表 + Steam `libraryfolders.vdf`（或 Linux `~/.local/share/Steam`）自动查找游戏位置；
* 如果你的游戏安装在非 Steam 目录，可直接传参：
  ```bash
  python scripts/install_mod.py --game-root "/path/to/Hollow Knight"
  ```
* 也可以设置环境变量 `HKRL_GAME_ROOT` 省去每次传参。
* 安装器使用 GitHub Release 的主 DLL 和 NuGet 的 FlatBuffers 运行库，两份文件都会按固定 SHA-256 校验。

---

## 3. 启动演示

```bash
# Windows PowerShell
.\scripts\windows\play_sisters.ps1 -Output runs/first-episode.json

# 或直接使用 Python（跨平台）
python scripts/sisters/play.py --episodes 1 --output runs/first-episode.json
```

首次运行会自动从 GitHub Release 下载 `models/sisters_champion/sisters_champion.bin`（`17.38 MB`）并校验 SHA-256；如果因为网络原因下载慢，也可以手动从 [Releases 页面](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion) 下载 `sisters_champion.bin` 放到 `models/sisters_champion/` 目录后再运行。

使用 `--preflight` 或 `-Preflight` 可检查正式启动所用的存档、文件、端口和协议编码。两种模式均读取 Unity 的标准存档目录。`HKRL_SAVE_DIR` 只用于 Linux 并行评估，评估程序会把存档复制到各自的游戏进程环境。

---

## 4. 从源码自行编译 C# Mod（可选，仅修改 Mod 时需要）

如果不需要改 C# 代码，**直接用第 2 步的预编译 DLL 即可**。如需自行编译：

1. 安装 [.NET 8 SDK](https://dotnet.microsoft.com/download) 与 `flatc 23.5.26`（可用 `conda env create -f environment-mod-build.yml`）；
2. 生成 C# FlatBuffers 绑定并编译：
   ```bash
   flatc --csharp -o mod/HKRLEnvMod/Schema schema/hkrl.fbs
   dotnet build mod/HKRLEnvMod/HKRLEnvMod.csproj -c Release \
     -p:HollowKnightManaged="/path/to/Hollow Knight/hollow_knight_Data/Managed"
   ```
3. 安装刚编好的本地 DLL：
   ```bash
   python scripts/install_mod.py --dll mod/HKRLEnvMod/bin/Release/HKRLEnvMod.dll --force
   ```

---

## 5. 常见报错速查

- **`Could not auto-detect Hollow Knight via Steam`**：Steam 未安装在标准路径或非 Steam 版本，传 `--game-root "/path/to/Hollow Knight"` 即可。
- **`Hollow Knight did not listen on 127.0.0.1:5555`**：
  1. 确认游戏版本为 `1.5.78.11833`，并检查 `hollow_knight_Data/Managed/MMHOOK_Assembly-CSharp.dll` 是否存在。
  2. 查看标准存档目录中的 `ModLog.txt`，确认 `HKRL Environment Server` 已加载并监听指定端口。缺少运行库时，重新运行 `scripts/install_mod.py`。
  3. 若 5555 端口被占用，改用 `--port 5566`（PowerShell 用 `-Port 5566`）。
- **提示下载失败或超时**：模型放到 `models/sisters_champion/`。将 Release 的 `HKRLEnvMod.dll` 与 NuGet 包 `Google.FlatBuffers 23.5.26` 中的 `lib/net46/Google.FlatBuffers.dll` 放在同一下载目录，再运行 `python scripts/install_mod.py --dll "/path/to/HKRLEnvMod.dll"`。安装器会从该目录读取运行库。[GitHub Release](https://github.com/XDE10/hollow-knight-DRL/releases/tag/v1.0.0-sisters-champion) · [NuGet](https://www.nuget.org/packages/Google.FlatBuffers/23.5.26)
- **录制演示**：录制脚本需要 Windows 桌面、FFmpeg 和 `pywin32`。需要系统声音时也安装 `PyAudioWPatch`。安装后可调用 `scripts/windows/record_demo.ps1`。
