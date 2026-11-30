# 参与 HKRL 开发

提交问题时，请写明操作系统、游戏和 Modding API 版本、仓库提交或 Release 版本、最短复现命令，以及相关日志片段。请先从日志中移除账号信息、访问令牌和本机私人路径。安全问题的报告方式见 [SECURITY.md](SECURITY.md)。

提交修改前，按 [安装手册](docs/setup_guide.md) 配置环境，在仓库根目录运行以下检查：

```bash
python -m pip install -e './python[dev]'
python -m pytest python/tests
```

修改协议或 C# Mod 时，请同步运行 README 的开发者检查。在 PR 中说明行为变更、验证命令和实际运行结果。仓库接受源码、测试、文档和小型复现数据。请用独立存储分享大型训练产物，并说明数据来源与使用条件。
