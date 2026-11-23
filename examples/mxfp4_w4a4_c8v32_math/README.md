# Qwen3-4B · W4A4C8V32 · A100

本配方沿用 A100 上 [W4A4C4V16 实验](../mxfp4_fa_math/README.md) 的模型、线性层、数据、GRPO 设置和评测协议。注意力使用与 W16A16C8V32 对照相同的 MXFP8 Cube 和 FP32 Vector 数值规则。Megatron 训练和 SGLang 的预填充、解码、评测均使用这一配置。

| 路径 | 计算方式 |
| --- | --- |
| W4A4 | 注意力和 MLP 投影的权重、输入按 MXFP4 E2M1 量化，每 32 个元素共享一个 E8M0 scale。embedding、RMSNorm、LM head 保持原精度。 |
| C8 | Q、K 沿每个头的特征轴分组；P、V 沿逻辑 key 位置分组。每组 32 个值共享 E8M0 scale。非零组的 scale 指数为 floor(log2(amax)) − 8，限制在 [−127, 127]。E4M3FN 使用最近偶数舍入，幅度饱和到 448。V 的最后一个因果分组只用当前可见位置计算 scale。 |
| V32 | 分数、在线最大值、指数、求和、重缩放、分子和分母都使用 FP32。每块未归一化的 P 从 FP32 直接量化一次供 PV 使用；分母使用量化前的 P。最终层间输出和分页 KV 为 BF16。 |
| 反向 | 量化边界采用直通梯度，矩阵乘累加为 FP32，Adam 一、二阶矩为 FP32。 |

## 配置入口

使用与原 A100 实验相同的环境、Qwen3-4B BF16 权重及 MATH 数据目录。以下命令打印完整配置，运行时无需 GPU：

```bash
python -m examples.nvfp4_fa_math.run plan \
    --precision mxfp4-w4a4-c8v32 --gpus 2 \
    --model "$MODEL" --data "$DATA" --run-dir "$RUN"
```

在已分配 A100 的环境中，以相同参数将 `plan` 换成 `train` 即可启动。显式保留 `--precision mxfp4-w4a4-c8v32`。支持 2 卡或 8 卡，默认 2 卡。训练用 MATH-7500，每轮 5 题 × 8 回答，一轮一次 GRPO 更新，共 100 步；第 0 步及之后每 5 步评测 MATH-500，每 5 步保存模型和优化器状态。

## 数值检查

```bash
python -m unittest discover -s tests -p 'test_*fp4_fa_math.py' -v
```

测试包括共享 scale、E4M3 舍入与饱和、逐 query 参考前向、直通梯度、因果隔离、不同长度的分页解码，以及训练和采样的精度路由。发布前验证范围为本地 CPU；本配方的 A100 吞吐和训练准确率尚待实测。
