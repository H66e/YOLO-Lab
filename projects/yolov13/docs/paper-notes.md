# 论文到代码：我需要验证的理解

来源：[论文 arXiv:2506.17733](https://arxiv.org/abs/2506.17733)、[官方源码固定版本](https://github.com/iMoonLab/yolov13/tree/73289949533efac82bb5f72ec19b746618656bd2)。本项目是基于作者实现的复现，不是独立重写。

## 结构对应

| 论文概念 | 源码入口（相对 third_party/yolov13） | 我的理解与检查点 |
| --- | --- | --- |
| 自适应超边 | `ultralytics/nn/modules/block.py::AdaHyperedgeGen` | 全局 mean/max 上下文调节可学习原型；检查 B×N×M 形状、沿 N 求和为 1 |
| 超图消息传播 | `block.py::AdaHGConv` | AᵀX 汇聚到超边，AX_edge 分发回节点；中间有投影和 GELU，末尾加残差 |
| HyperACE | `block.py::HyperACE` | 三尺度对齐后结合高阶分支与局部分支；检查输入通道和输出形状 |
| FullPAD | `block.py::FullPAD_Tunnel` | y=x+γh；验证零门控时的恒等性以及 gate 和 h 的梯度 |
| 轻量化 | `conv.py::DSConv`、`block.py::DSC3k2` | 分离空间和通道混合；参数减少不等于本机延迟按比例下降 |
| Nano 缩放 | `ultralytics/nn/tasks.py::parse_model` | 查看实际模型的超边数，不能只读 YAML 字面值 |
| 三尺度输出 | `ultralytics/cfg/models/v13/yolov13.yaml` | 检测头接收 stride 8/16/32 的特征 |

```mermaid
flowchart LR
  B[Backbone 三尺度特征] --> H[HyperACE 对齐与超图聚合]
  B --> N[Neck]
  H --> G[FullPAD 可学习门控]
  G --> N
  G --> D[三尺度 Detect]
  N --> D
```

这个图只表达信息流，不是完整网络拓扑。真实连接和层号以固定 YAML 为准。

论文中 Nano 在完整 COCO val2017 上报告 41.6 AP，延迟使用 T4 和 TensorRT FP16 测量。本项目的结构检查对应上表的固定上游版本，精度和本机延迟分别见[完整验证](results-round3.md)与[推理评测](results-round4-a.md)。
