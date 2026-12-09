[[1707.06347] Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

[零基础学习强化学习算法：ppo_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1iz421h7gb/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

# 强化学习基本概念
Reinforcement Learning （RL）

![](../images/Pasted%20image%2020250520223433.png)

![](../images/Pasted%20image%2020250520223856.png)

- action一般不是Greedy（选择最高概率），而是按概率采样，原因：
	- 训练时让模型探索各种动作的可能性，才能学到更好的策略
	- 推力时动作的多样性也有价值，不能每次都是同样的动作
- s状态转移可能确定也可能随机
	- 确定：LLM生成，s为已经生成的token序列，action后，$s_{t+1}$则确定。
	- 随机：游戏中开宝箱，做出了开宝箱action，但宝箱里的宝物是随机的。
- action的追求是return的期望最大而不是reward

# Return期望
![](../images/Pasted%20image%2020250520231146.png)

![](../images/Pasted%20image%2020250520234030.png)
注：
- $\theta$ 代表网络中的参数
- 近似化计算期望（上图中约等式部分）的方法：
	- 蒙特卡洛估计：通过对一个随机过程进行大量采样，利用样本的平均值近似期望值或积分等数学量。

![](../images/Pasted%20image%2020250520234545.png)

该梯度表达式的含义：
return期望对于的$\theta$的梯度，
用 该梯度 乘 学习率 更新神经网络中的参数，就是Policy Gradient 梯度策略算法。

## 目标函数
去掉求导，则化回了R的期望，即为要最大化的目标函数。
- 优化时将其取相反数作为Loss函数，然后用优化器通过梯度下降更新参数，最小化Loss函数，等价于最大化R的期望。

![](../images/Pasted%20image%2020250521000109.png)
更新策略On Policy：采集数据和训练的Policy相同。
问题：大部分时间在采集数据，训练非常慢，而SFT的训练数据一开始就完整，不用一个个样本跑出来，这是PPO算法要解决的问题。 

### 改进
该期望表达式的直观意义：R>0时就增大P，反之减小P，这里的R是整个trajectory得到的R，这有几个改进空间：
- 是否增大或减少在状态S下做动作A的概率，应该看做了A之后到游戏结束的累计reward，而不是整个trajectory的累计reward，因为一个动作只能影响它后面的reward。
- 一个动作应该只影响接下来的几步，而且影响会逐步衰减。
- 如果R都是正（负），则不应该都增加（降低）概率，应该选一个更合适的baseline。

![](../images/Pasted%20image%2020250521155848.png)

# 价值函数 & 优势函数
![](../images/Pasted%20image%2020250521155902.png)

## 优势函数推导
该优势函数考虑到了“改进”部分提到的几个问题。
![](../images/Pasted%20image%2020250521160018.png)
- γ为衰减系数

定义 $\delta_t^V$ 简化表达式：
![](../images/Pasted%20image%2020250521160101.png)
## GAE优势函数
给1、2...n步采样的优势函数分配衰减的权重，再用等比数列求和公式进行求和。
![](../images/Pasted%20image%2020250521160144.png)

# 状态价值网络
以上推导得到了3个表达式：
![](images/Pasted%20image%2020250522131734.png)

- 其中状态价值函数可以用神经网络拟合。
- 一般可以和策略函数共用网络参数，只是最后一层不同，改成单一的值，代表当前状态的价值。
- 训练价值网络：统计当前步到trajectory结束的系数衰减的累计reward。
![](../images/Pasted%20image%2020250521160352.png)
# PPO
Proximal Policy Optimization 邻近策略优化
![](../images/Pasted%20image%2020250521160809.png)
## 重要性采样
重要性采样：通过从一个**更容易采样的分布**中采样，并对结果加权，以近似原始分布下的期望或积分。
![](../images/Pasted%20image%2020250521160826.png)

用重要性采样更新目标函数的梯度公式，来把on-policy训练改成off-policy训练：
![](../images/Pasted%20image%2020250521160900.png)
# PPO Loss
![](../images/Pasted%20image%2020250521160932.png)

![](../images/Pasted%20image%2020250521161014.png)

训练的策略不能和参考的策略相差太大，有两种约束方式：
- KL散度约束
	- KL散度：描述两个概率分布相似程度的量化指标，相似程度越大，KL散度越小
- 截断函数
	- 限制概率不能相差过大

# 总结
1. 用 来自外部的奖励信号 训练 状态价值网络，它接在最后一层
2. 通过状态价值可以得到GAE优势函数
3. 结合策略相差的约束，进而可以得到完整的Loss函数