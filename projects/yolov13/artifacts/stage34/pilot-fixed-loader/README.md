# 固定采样种子的先导实验

预训练路线的三个种子产生相同曲线。正式实验将 seed 传入采样器和 worker 后重新运行，统计使用[正式训练汇总](../training-summary.json)。

[原始训练记录](training.tar.gz)包含 15 组先导运行的配置、逐轮指标、门控历史、运行记录和控制台日志，共 75 个文件。归档保留原目录结构。在本目录可直接读取一条曲线：

```bash
tar -xOzf training.tar.gz training/pretrained_seed42/results.csv
```

[评价指标](evaluation-metrics.json) · [训练选择记录](training-selection.json)
