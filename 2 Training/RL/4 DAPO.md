[[2503.14476] DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)

# 背景、意义、贡献
rl是引出复杂推理的核心技术，它提高了自我验证和迭代改进等复杂的推理行为。

但o1和r1这些sota推理LLMs的关键细节在技术报告中被隐藏了，使得社区还在努力复现，复现GRPO达不到原文的效果，可见它们没有公布工业级别的大规模训练关键方法。

因此提出了sota方法 Decoupled Clip and Dynamic sAmpling Policy Optimization (DAPO)，解决GRPO的一系列问题。

开源：四项关键技术、基于verl的训练代码、一个数据集，提高可复制性，支持未来研究。

# 实验、结果
- base：Qwen2.5-32B
- metric: AIME 2024 scores
- result：使用一半的training-steps，超过了sota DeepSeek-R1-Zero-Qwen-32B

# 方法
- **移除 KL 散度**，加强探索
- rule-based reward，防止 reward model 的 hacking
- 数据处理：数学问题的结构中包含多种公式，难以用 rule 解析。因此结果包含根号的，让 LLM 把题目改成答案是整数的。

## Clip Higher
grpo 只用一个边界，往往导致exploitation token概率可以升的很高，exploration token 概率则上不去，因为上升比例一致，但基数太小。导致熵坍塌。

于是把剪裁范围上下解耦，用两个超参分别控制上下界，下界不变，调大上界。

## Dynamic Sampling
如果采样的一个 grop 都对/都错，就都没有相对优势，导致没有梯度，更新不动。

因此过滤掉。

## Token-Level Policy Gradient Loss
grpo 对整个序列取 reward 参与梯度计算，长序列中 token 的奖励信号被稀释了。

于是以 token 为单位进行损失计算。

## Overlong Reward Shaping
直接截断长序列的 loss 误伤了合理的长回答。

改成设置软惩罚区间，惩罚随长度增大，超过该区间再截断 loss。