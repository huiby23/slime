# Qwen3-4B · W4A4C4V16 · A100

在 A100 上用软件模拟 MXFP4，训练原始 Qwen3-4B Dense。Megatron 训练、SGLang 采样和 MATH-500 评测使用同一种注意力。沿用原 [MATH 实验](../nvfp4_fa_math/README.md) 的数据、奖励和非思考模式。

| 路径 | 本配方的计算 |
| --- | --- |
| W4A4 | Q/K/V、输出投影和 MLP 的 gate/up/down 投影对权重和输入执行 MXFP4 转换。沿输入特征轴每 32 个值共享一个 E8M0 scale，尾组补零。有限非零组的 scale 指数为 floor(log2(amax)) − 2，限制在 [−127, 127]；E2M1 饱和、最近偶数舍入。 |
| C4 | Q、K 沿 head 特征轴分组；P、V 沿逻辑 key 位置分组。因果边界上 V 的末组只读取当前 query 可见的位置。QK 和 PV 用解码后的操作数与 FP32 累加。 |
| V16 | score、指数和在线 softmax 状态保留 BF16 舍入边界，块内归约用 FP32。未归一化的 P 在 BF16 舍入后进入一次 MXFP4 转换供 PV 使用，分母使用此次转换前的 P。 |
| 参数和反向 | 参数、KV 缓存和层接口为 BF16；embedding、RMSNorm、LM head 保留原精度。量化边界使用直通梯度，Adam 矩为 FP32。SGLang 每次使用当前投影权重计算，避免跨更新或卸载保留旧的量化副本。 |

## 运行入口

使用与 A100 MATH 基线相同的 Slime、Megatron、SGLang 和 Triton 环境；CUDA 版 PyTorch 需要支持 BF16 矩阵乘的 FP32 输出（`torch.mm(..., out_dtype=torch.float32)`）。模型为原始 Qwen3-4B BF16 HF 权重。数据目录使用基线的数据准备工具生成的 train.jsonl 和 validation.jsonl，训练前校验内容哈希。

下列命令只生成配置，不使用 GPU，也不会创建运行目录：

```bash
python -m examples.nvfp4_fa_math.run plan \
    --precision mxfp4-w4a4-c4v16 --gpus 2 \
    --model "$MODEL" --data "$DATA" --run-dir "$RUN"
```

正式运行时将 `plan` 改为 `train`。显式保留 `--precision mxfp4-w4a4-c4v16`；不传该选项时，已有启动器仍选原 NVFP4 W16A16C4V16。MXFP4 配方默认 2 张 A100，也可显式指定 8 张，采用 TP1、PP1 和多卡数据并行。

训练集 MATH-7500，验证集 MATH-500。每轮接受 5 道奖励有差异的题，每题 8 个回答，40 条轨迹做一次 GRPO 更新。共 100 次更新，Adam 恒定学习率 1e-6，生成上限 3,070 tokens。第 0 步及此后每 5 步评测；每 5 步保存 HF 权重和包含 Adam、调度器、RNG、数据游标的恢复点。恢复使用相同精度、相同卡数和新的运行目录。

## 检查

```bash
python -m unittest discover -s tests -p 'test_*fp4_fa_math.py' -v
```

数值测试包含 MXFP4 舍入中点、不同尺度和非整组输入、W4A4 前反向、权重变化、多长度解码，以及与逐 query 因果参考结果对齐。CPU 用例可独立运行；CUDA 可用时会运行对应设备用例。本分支发布前仅在本地验证，尚无本配方的整机训练或吞吐数据。
