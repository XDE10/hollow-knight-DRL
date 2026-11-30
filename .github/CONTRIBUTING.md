# 参与 HKRL 开发

提交问题时，请写明操作系统、游戏和 Modding API 版本、仓库提交或 Release 版本、最短复现命令，以及相关日志片段。请先从日志中移除账号信息、访问令牌和本机私人路径。安全问题的报告方式见 [SECURITY.md](SECURITY.md)。

提交修改前，按 [安装手册](../src/docs/setup_guide.md) 配置环境，在 `src/` 目录运行以下检查：

```bash
python -m pip install -e './python[dev]'
python -m pytest python/tests
```

修改协议或 C# Mod 时，安装 `flatc 23.5.26` 和 .NET 8 SDK，在 Bash 中运行 `make check` 和 `bash scripts/build_mod_ci.sh`。

在 PR 中说明行为变更和验证方式。大型训练产物请通过独立存储分享，并说明数据来源与使用条件。
