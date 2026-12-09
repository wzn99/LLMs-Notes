---
来源: Gemini 3 Pro
---
[[2506.13585] MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)

loss函数：[[3 GRPO]]

>梯度来源于重要性采样权重中的模型参数是吗？
>另外，给出GRPO和CISPO的公式对比。

这是一个非常敏锐且触及算法本质的问题。

简单回答：**对于 GRPO/PPO，是的；但对于 CISPO，不是。**

这正是 CISPO 能够解决“梯度消失”问题的核心原因。下面我将通过数学公式的拆解，为您详细对比两者的梯度来源和公式差异。

### 1. 梯度来源于哪里？

#### GRPO / PPO：梯度来源于 $r(\theta)$

在 GRPO（基于 PPO）中，目标函数直接优化**比率（Ratio）** $r_t(\theta)$。

- **公式形式：** 目标包含 $r_t(\theta) \cdot A_t$。
    
- **梯度来源：** 也就是 $\theta$ 在 $r_t(\theta) = \frac{\pi_\theta(x)}{\pi_{old}(x)}$ 这一项里面。
    
- **后果：** 当 $r_t(\theta)$ 被截断（Clip）成一个常数（例如 1.2）时，公式里就不含 $\theta$ 了（变成常数），导致**梯度直接变为 0**。
    

#### CISPO：梯度来源于 $\log \pi_\theta$

在 CISPO 中，算法显式地将比率作为**系数（权重）**，并切断了比率部分的梯度（Stop-Gradient），让梯度专门走 $\log \pi_\theta$ 这一项。

- **公式形式：** 目标包含 $sg(\text{Weight}) \cdot \log \pi_\theta(x)$。
    
- **梯度来源：** $\theta$ 在 $\log \pi_\theta(x)$ 里面。前面的权重只是一个控制“步长大小”的数字。
    
- **后果：** 即使权重被截断（例如被限制在 1.2），它依然是一个非零的系数，乘以 $\log \pi_\theta$ 后，**梯度依然存在**，只是更新的力度被限制了。
    

---

### 2. GRPO 与 CISPO 公式详细对比

根据论文中的定义，我们可以清晰地看到两者的区别。假设 $A_{i,t}$ 是优势（Advantage），$sg(\cdot)$ 表示停止梯度传导（stop-gradient）。

#### GRPO (基于 PPO 的目标函数) ：

GRPO 使用标准的 PPO 截断机制，取“未截断”和“截断”两者的最小值：

$$
\mathcal{L}_{GRPO}(\theta) = \mathbb{E} \left[ \min \left( r_{i,t}(\theta) \hat{A}_{i,t}, \underbrace{\text{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_{i,t}}_{\text{截断项}} \right) \right]
$$

- 其中 $r_{i,t}(\theta) = \frac{\pi_{\theta}(o_t|...)}{\pi_{old}(o_t|...)}$。
    
- **问题点：** 当触发截断项时，目标函数变为 $Const \times A$。对 $\theta$ 求导，$\nabla_\theta (Const) = 0$。
    

CISPO (MiniMax 提出的目标函数) ：

CISPO 采用了类似 REINFORCE 的形式，但对重要性采样权重进行了截断：

$$
\mathcal{J}_{CISPO}(\theta) = \mathbb{E} \left[ \underbrace{sg(\hat{r}_{i,t}(\theta))}_{\text{截断且不传梯度的权重}} \cdot \hat{A}_{i,t} \cdot \underbrace{\log \pi_{\theta}(o_{i,t} | o_{i,<t})}_{\text{梯度提供的来源}} \right]
$$

- 其中截断权重 $\hat{r}_{i,t}(\theta) = \text{clip}\left( \frac{\pi_{\theta}}{\pi_{old}}, 1-\epsilon_{low}, 1+\epsilon_{high} \right)$。
    
- **关键点：** 注意到公式中包含 $\log \pi_\theta$ 项。
    
- **为什么梯度不消失：** 即使 $\hat{r}$ 被截断固定为 $1+\epsilon$，整个式子变成了 $(1+\epsilon) \cdot A \cdot \log \pi_\theta$。对 $\theta$ 求导，结果是 $(1+\epsilon) A \nabla \log \pi_\theta \neq 0$。
    

### 3. 总结对比表

| **特性**               | **GRPO / PPO**                            | **CISPO**                                   |
| -------------------- | ----------------------------------------- | ------------------------------------------- |
| **数学公式核心**           | $\min(r \cdot A, \text{clip}(r) \cdot A)$ | $sg(\text{clip}(r)) \cdot A \cdot \log \pi$ |
| **梯度的数学来源**          | 来源于比率 $r(\theta)$ 本身                      | 来源于对数概率 $\log \pi_\theta$                   |
| **当 $r$ 很大时 (触发截断)** | 目标函数变成常数，**梯度消失 (变为0)**                   | 目标函数变成 (常数 $\times \log \pi$)，**保留梯度**      |
| **物理含义**             | “如果你跑太快，我就**不算**你的成绩。”                    | “如果你跑太快，我就按**限速**算你的成绩。”                    |

这就是为什么 MiniMax 团队在论文中强调 CISPO 能够利用**所有 Token**（包括那些概率突变的“顿悟” Token）进行更新，从而实现了比 GRPO 更高的训练效率。