# Contributing · 贡献指南

Follow [English](https://github.com/XDE10/hollow-knight-DRL#english) or [简体中文](https://github.com/XDE10/hollow-knight-DRL#简体中文) to set up the project. From the repository root, run:

```bash
python -m pip install -e './python[dev]'
python -m pytest python/tests
```

For protocol or Mod changes, install .NET 8 SDK and `flatc 23.5.26`, then run `make check` and `bash scripts/build_mod_ci.sh`. To build against your game instead of the CI stubs:

```bash
make gen-schema-cs
dotnet build mod/HKRLEnvMod/HKRLEnvMod.csproj -c Release \
  -p:HollowKnightManaged="/path/to/Hollow Knight/hollow_knight_Data/Managed"
python scripts/install_mod.py --dll mod/HKRLEnvMod/bin/Release/HKRLEnvMod.dll
```

For issues and pull requests, include your environment, reproduction steps and relevant output. Remove secrets and personal paths before sharing. Report vulnerabilities privately using the [security policy](SECURITY.md).

上面的命令在仓库根目录执行。修改协议或 Mod 时请跑完整检查。提交议题或 PR 时说明环境、复现步骤与验证结果，分享日志前移除私人路径和凭据。安全问题请按 [安全政策](SECURITY.md) 私下报告。
