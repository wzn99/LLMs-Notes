[DPO (Direct Preference Optimization) 算法讲解_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1GF4m1L7Nt/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

# RLHF流程
![](images/Pasted%20image%2020250521213411.png)
- RL、RLHF、PPO：通常为两阶段，训练课本准备答案（偏好数据）先教老师（Reward Model），老师再教学生（Policy Model， 即LLM）
	- 不过，理论上也可以单阶段，奖励模型不做对齐，直接用预训练模型judge
- DPO：学生做题，拿到分数，根据分数的反馈探索
- SFT：学生做题，直接抄答案

缺点：
- 如果Reward Model学习存在较大偏差，奖励并没有和人类偏好对齐的很好，那么后续的强化学习过程也会导致策略学习无法达到最优，引入额外模型带来了累积误差
- 引入了额外的模型，带来了额外的训练资源需求
# DPO流程
![](images/Pasted%20image%2020250521213819.png)


DPO不属于严格意义上的RLHF：
- DPO 并不使用强化学习中的“环境交互”“奖励函数”“策略值函数”等元素；
- 它没有优化期望累积奖励，也不使用 advantage、value function 等；
- 损失函数是 supervised（监督式）的 logistic 分类损失，不是 RL 损失；
- 因此，从算法范式上，它是 **监督学习**，不是 RL。

# KL散度
KL Divergence，用于计算不同分布的差异。
![](images/Pasted%20image%2020250521220715.png)
# Bradley-Terry模型
问题：B战胜C的概率有多大？
![](images/Pasted%20image%2020250522124551.png)
## 迁移到LLM的Loss函数
![](images/Pasted%20image%2020250522124703.png)

![](images/Pasted%20image%2020250522124756.png)

# **DPO的优化目标**
![](images/Pasted%20image%2020250522124913.png)
可以推导得到奖励函数的形式。

结合Loss的表达式：
![](images/Pasted%20image%2020250522125031.png)
可以推得DPO Loss：
# DPO Loss
![](images/Pasted%20image%2020250522125118.png)

# 流程总结
1. 应用Bradley-Terry模型（基于极大似然估计），得到了让 $y_w > y_l$ 的 Loss 表达式： $- \ln \sigma(r(x, y_w) - r(x, y_l))$
2. 最大化目标函数（奖励期望-β×KL散度），进行推导，得到奖励函数表达式
3. 代入 Loss 表达式，得到最终的Loss函数
- DPO与PPO的目标函数是一致的：期望函数-KL散度
		- PPO以强化学习的方式实现了这个目标的优化，用外部有奖励信号训练值函数网络，再用值函数网络得到reward，得到PPO的loss
		- DPO认为这个目标有一个解析解，所以把这个解析解推导了出来（ 将目标函数带入 建模出来的  loss），最后得到了DPO的loss

# 优劣势
- 优势：
	- 比起 rl：
		- 无需 rm，流程简单，显存占用少，训练稳定、收敛快。
		- 无需 rm，减少了中间环节引入的偏差。（多阶段级联架构各阶段优化目标不一致导致次优最终结果）
	- 比起 sft：很多时候获取好坏标签比获取正确答案标签简单。
- 劣势（反之为 rl 的优势）：
	- 相当于监督学习，依赖于数据，面对复杂问题时自主探索能力弱。
	- rl 则可以在训完 rm 后利用额外未标注的数据，dpo 则不行。
	- 无法显示控制奖励。rule-based rl适合需要精确控制策略偏好的场景，适用于明确的奖励函数。