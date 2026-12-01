# 新增论文复现项目

选择唯一的小写 ID，在 `projects/<id>/` 创建主页与 `project.json`。以下是字段模板，需要替换 ID、标题和实际范围；不在实验完成前填写结果。

```json
{
  "schema_version": 1,
  "id": "paper-id",
  "title": "待选论文复现",
  "kind": "reproduction",
  "status": "planned",
  "summary": "待确认论文、源码和复现范围",
  "entrypoints": {},
  "tests": [],
  "evidence": [],
  "depends_on": []
}
```

收到开始工作的明确指令后，确认论文与官方实现，固定 `upstream` 的 `path`、`url` 和完整 `commit`，并在 Git 中记录子模块。按实际需要创建项目内的依赖清单、`docs/`、`configs/`、`scripts/`、`tests/`、`artifacts/`。独立 `.venv/` 中安装依赖；原始数据、权重和本地运行目录不提交 Git。

进入 `active` 后再登记真实存在的 Python 脚本，例如 `entrypoints: {"validate": "scripts/validate.py"}`，测试命令按参数数组登记，例如 `["-m", "pytest", "-q"]`。登记用于支撑状态的证据文件路径，并在根导航和 CI 中加入实际项目。

主页说明复现目标、四阶段安排、状态、来源许可、环境和入口。结果报告说明官方权重验证、重新训练和事后分析各自支持的结论。然后运行 `python3 tools/check_repository.py` 及对应测试。
