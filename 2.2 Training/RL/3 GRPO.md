[[2402.03300] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)

[DeepSeek-GRPO_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1enQLYKEA5/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

# 改进方式
PPO的问题：
- 四个模型同时存在
	- 过程复杂
	- 显存占用多
	- 模型的误差累加得更多，整体误差更大
- reward不准确
	- 只对最后一个token打分，其他token的reward只是用于约束不能和原模型差别过大的KL散度，不能判断动作对整个trajectory带来的影响。
		- 因为大模型场景下，通常以整体回答作为评判标准，很难用reward模型给每个token生成reward值。
- 采用单条 response 进行优化，噪声大。

GRPO的改进点：
- 去除value model，在训练Reward Model时就是针对同一个prompt，对不同的completion:打出不同的分，根据一个completion和其他的对比来给分。
	- 原文说明优势估计的设计充分考虑了这一点：既然reward打分是对比化的，那我的优势估计就可以是针对同一个prompt，我计算我这个completion对比其他completion的分数高低。
- KL散度的位置不在reward计算中，直接挪到了目标函数中，简化计算。
- 采用群体相对优势，降低偏差，且样本利用率更高（一组样本可以提供多个优化信号）。

# PPO的问题
## reward不准确
![](images/Pasted%20image%2020250523111931.png)

reward模型只对整个序列的最后一个token打分，
**其他token**的reward只是用于约束不能和原模型差别过大的KL散度（这里应该是错的，还有value model给出的状态评分），**不能判断动作**对整个trajectory带来的影响。
**大模型场景下**，通常以整体回答作为评判标准，很难用reward模型给每个token生成reward值。
## reward很重要
![](images/Pasted%20image%2020250523112210.png)

训练状态价值网络和计算GAE优势值的**基础监督信号**都来自于**每个token**的reward。
# GRPO
整个trajectory只有一个状态（Prompt序列），一个action（输出序列）。

![](images/Pasted%20image%2020250523112915.png)


优点：
- 相比PPO，不用训练状态价值函数就可以直接得到优势值，简化了训练过程。
- 优势值的计算方式在大模型场景下更有意义。

# Loss函数对比
![](images/Pasted%20image%2020250527221058.png)

![](images/Pasted%20image%2020250523113128.png)
- KL：道路栅栏，路线约束，不要偏离正道（原有参数）
- clip：限速，不要为了奖励开的太快
- min的作用：安全阀，对加速（正的奖励）严格限制，对减速（负的奖励）不限制


![](images/b2f98c73-9738-4d87-b283-9930be0f02ca.jpeg)

PPO的GAE推导中，采样更多步V，会让方差变大，那为什么GRPO移除V，会让方差变大？
因为优势的来源变成了组内对比，而不是V的评价，而组的采样很容易导致大偏差，尤其是group size较小时。