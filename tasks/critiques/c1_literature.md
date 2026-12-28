# C1 文献核查：mgs（Muon Step Grafting）

只读核查，2026-12-27 18:16 EST。所有 arXiv 编号均经 alphaXiv 抓取原文确认；OpenReview 页面被验证码挡住，Bagai 等人的论文通过 NeurIPS 官网页面确认。

## 结论先行

1. **前提有混淆**：arXiv:2605.10468 正文没写辅助 AdamW 的学习率，但官方代码 `llama/utils.py` 里 `adamw_lr=learning_rate`，也就是辅助组与 Muon 共用同一 LR。数学任务上 Full-Muon 选中 5e-5、Full-Adam 选中 1e-5，所以 Muon 组的 embedding、LM head（Llama-2 为非共享权重）和 norm 用的是 **5 倍于 AdamW 臂的学习率**，β2 也不同（0.95 对 0.999）。61.66 对 57.37 的差距里有多少来自这里，原文没有拆开。
2. **(c) 已被做过**：Bagai、Geiping、Orvieto 在 NeurIPS 2026 OPT workshop 上报告，Qwen3-4B 全参微调时，默认辅助 LR 下 Muon 比 Adam 差 0.113 NLL，调好辅助 LR 后两者“indistinguishable (1.8745 versus 1.8714)”，四个数据集都成立。
3. **(a)(b) 未发现撞车**：12 个月内没有找到对 AdamW 预训练模型做跨阶段微调时，按矩阵把 AdamW 更新范数嫁接到 Muon 方向（或反向）、或按矩阵静态校准 Muon 学习率的工作。但“方向取 A、范数取 B”的嫁接机制本身是旧技术（Agarwal 等 2020；Distributed Shampoo 的逐层 Adam grafting），论文里不能把嫁接算子当作新贡献。
4. **(d)** “Spectral Momentum Steering”在 alphaXiv、Lacuna 和网页搜索中均无命中。
5. **Qwen3.5 是 AdamW**（Qwen 团队自己的 Qwen3.8-Next 报告间接确认），Qwen3.8 起改用 Muon。

## Q1：arXiv:2605.10468 训练配方（[arXiv](https://arxiv.org/abs/2605.10468)，[OpenReview](https://openreview.net/forum?id=NKKwTEYdAm)，代码 github.com/XingyuQu/muon-finetune）

- Muon 实现："We adopt the Moonlight variant"，即 `0.2η·sqrt(max(m,n))·NS(M)`，经典动量 `M=βM+G`，Nesterov，momentum 0.95，NS5 在 bf16 下计算。
- 辅助组："1D parameters (biases and layer normalization weights), embedding layers, and the LM head are optimized with Adam"，"β1 = 0.9, β2 = 0.95, ϵ = 1e-8, and no weight decay"。LR 只在代码里：`adamw_lr=learning_rate`，没有单独调。
- AdamW 臂：β=(0.9, 0.999)，wd 0，warmup 3%，cosine，batch 32，seq 1024，1 epoch，grad clip 1.0；Full-Adam 用 ZeRO-2，Muon 用 DDP。
- LR 网格（两臂相同）：{1e-6, 5e-6, 8e-6, 1e-5, 2e-5, 5e-5, 1e-4, 5e-4}。选中值：Math 上 Adam 1e-5、Muon 5e-5。3 个 seed。
- 遗忘（Table 5，ARC-c/ARC-e/HellaSwag/OBQA/PIQA 平均）：Pretrained 63.5，Full-Adam 56.8，Full-Muon 55.4，Full-Muon-PE 54.1，LoRA-Adam 57.7，LoRA-Muon 56.9。WinoGrande 和 BoolQ 微调后分数上升，被排除。
- 权重偏移（Table 17，Math）：Muon 的 L2 是 Adam 的 2.37×，余弦距离 5.61×。
- 没有做任何按层或按矩阵的 LR 或范数匹配。局限一节只提到“specialized initialization or warmup”和“regularization”。

## Q2：六篇指定论文

| 论文 | 做了什么 | 是否按矩阵匹配步长或嫁接 |
|---|---|---|
| [2610.22650](https://arxiv.org/abs/2610.22650) Zhao 等 | 1.2B 从头预训练，每步以概率 p 随机选 AdamW 或 Muon 更新，用 0.2 RMS 统一全局 LR；结论是几乎没有切换代价。Llama-2-7B 在 Tulu-3 SFT 上 Muon 41.19 对 AdamW 38.21；辅助组“at the same learning rate” | 否（全局） |
| [2611.03633](https://arxiv.org/abs/2611.03633) Li 等 | 30M–600M 预训练数据量越大，AdamW 预训练模型微调后反超；微调时辅助 LR 设为 Muon LR 的 0.25× | 否 |
| [2607.16169](https://arxiv.org/abs/2607.16169) Ruan 等 | ALFWorld 智能体 RL；高 LR 的 Muon 隐藏矩阵 RMS 是 AdamW 的 3.53×，换成 RMS-matched 约定后收益消失 | 只有全局约定控制 |
| [2605.07815](https://arxiv.org/abs/2605.07815) OrScale | 在 Muon 方向上加逐层 trust ratio `‖W‖/‖λW+sQ‖` 并做校准，仅用于预训练 | **逐层标量**，但不锚定 AdamW，也不涉及跨阶段 |
| [2608.24814](https://arxiv.org/abs/2608.24814) ELR collapse | 预训练中 `η/‖W‖` 决定损失轨迹，覆盖 AdamW 与 Muon | 否 |
| [2605.06654](https://arxiv.org/abs/2605.06654) Liu 等 | 用与预训练相同的优化器做微调遗忘更少（GPT-2、Llama-2-7B） | 否 |

## Q3：最接近的三项工作

| 工作 | 日期 | 与 mgs 的具体区别 |
|---|---|---|
| Bagai, Geiping, Orvieto, [OpenReview GPYH0UPouD](https://openreview.net/forum?id=GPYH0UPouD)（NeurIPS 2026 OPT） | 2026-12 | 只调 Muon LR 和辅助 LR 两个全局标量，指标是 NLL，没有按矩阵嫁接；但它说明，辅助 LR 调好以后残差可能直接为零 |
| Zhao 等 [2610.22650](https://arxiv.org/abs/2610.22650) | 2026-10 | 按全局 RMS 统一，每步随机二选一；没有同一 batch 上逐矩阵的范数嫁接 |
| OrScale [2605.07815](https://arxiv.org/abs/2605.07815)，ASM [2612.34357](https://arxiv.org/abs/2612.34357)（ICLR 2027） | 2026-05 / 2026-12 | 逐矩阵控制 `‖ΔW‖/‖W‖`，但都是从头预训练，目标来自权重范数或预设调度，不是同一 batch 上 AdamW 的更新范数 |

旧的机制先例：[2002.11803](https://arxiv.org/abs/2002.11803)（grafting），[2309.06497](https://arxiv.org/abs/2309.06497)（Shampoo 逐层 Adam grafting）。[2611.19419](https://arxiv.org/abs/2611.19419) 在蒸馏中用过 AdaGrad→Shampoo 范数嫁接，但不涉及 Muon。

## Q4：1–4B 底座的优化器出处

| 底座 | 优化器 | 依据 |
|---|---|---|
| Qwen2.5-1.5B | 未披露 | [2412.15115](https://arxiv.org/abs/2412.15115) 只写了 LR 和 batch 的 scaling law |
| Qwen3-1.7B-Base | 未披露 | [2505.09388](https://arxiv.org/abs/2505.09388) 同上 |
| Qwen3.5-2B-Base | AdamW（间接确认） | [2608.30320](https://arxiv.org/abs/2608.30320)："at least as stable as the previous Qwen3.5 structure with AdamW"。注意：GDN 混合结构、早融合多模态、共享嵌入、词表 248k |
| Llama-3.2-3B | 原文未写 | [2407.21783](https://arxiv.org/abs/2407.21783)："We pre-train Llama 3 405B using AdamW…similar recipes…8B and 70B"；3.2 的模型卡是 gated，无法读取 |
| SmolLM3-3B-Base | AdamW | HF blog smollm3："AdamW optimizer (beta1: 0.9, beta2: 0.95) with weight decay of 0.1" |
| OLMo-2-0425-1B | AdamW | [2501.00656](https://arxiv.org/abs/2501.00656)："ϵ in AdamW…10−8"；附录 B 是 1B 配方（4T tokens） |
| OLMo 3 | — | HF 上没有 1–4B 的 base |

Qwen3.8 起改用 Muon（2608.30320 §3.1），但最小的是 27B，base 仓库无法访问。

## Q5：可用于反向实验的 Muon 预训练权重（均已在 HF 核实）

| 仓库 | 规模 | 依据 |
|---|---|---|
| `EssentialAI/rnj-1` | 8.3B dense | 模型卡："We used the Muon optimizer throughout all phases" |
| `arcee-ai/Trinity-Nano-Base` | 6B MoE，1B 激活 | Arcee 博客："We train with Muon" |
| `moonshotai/Moonlight-16B-A3B` | 16B，3B 激活 | [2502.16982](https://arxiv.org/abs/2502.16982) |
| `moonshotai/Kimi-Linear-48B-A3B-Base` | 48B，3B 激活 | [2510.26692](https://arxiv.org/abs/2510.26692)："MuonClip optimizer" |
| `zai-org/GLM-4.5-Air-Base` | 106B，12B 激活 | [2508.06471](https://arxiv.org/abs/2508.06471)：Muon 用于除 embedding、bias、RMSNorm 外的全部参数（含 LM head） |
| `OptimizerStudy/muon_1.2b_8` 对 `adamw_1.2b_8`（另有 130m/300m/520m） | 1.2B，193B tokens | [2509.02046](https://arxiv.org/abs/2509.02046)，**配对模型**；Muon 预训练时 `muon_to_adam_lr 0.3` |
| `dmis-lab/OSP-1.4B-100B-Muon` 对 `OSP-1.4B-100B-Adam` | 1.4B | [2506.19697](https://arxiv.org/abs/2506.19697)，配对模型（1T 版本结构不同） |

## 核实记录：Bagai、Geiping、Orvieto（OpenReview GPYH0UPouD）（sv0 W4，2026-12-27 19:17 EST 补记）

- 18:16 EST 文献子代理没能打开 OpenReview 论坛页（被验证码挡住）。sv0 之后从 mmini 和 mmc 访问 OpenReview API 与 PDF，同样返回 403 验证页。
- 标题、作者和会场（NeurIPS 2026 OPT workshop）是从 NeurIPS 官网的 workshop 页面确认的，不是从 OpenReview 原文。
- 上文第 8 行引用的数字（默认辅助学习率下差 0.113 NLL；调好辅助学习率后 1.8745 对 1.8714，四个数据集都成立）来自子代理当时读到的页面摘要文字，尚未与论文 PDF 逐字核对。
- 在 STATUS、预注册之外的任何书面使用之前，必须先在 mmini 已登录的浏览器里（`authenticated-browser-fetch` 技能）打开论坛页和 PDF，逐字核对标题、作者、会场和上述数字。
