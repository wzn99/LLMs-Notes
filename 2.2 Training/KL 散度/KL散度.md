# 为什么需要 KL？

想象你在教一个学生（Policy Model $\pi$）写作文。

- 没有 KL 的世界：
    
    你告诉学生：“只要写出包含‘开心’这个词的句子，就给满分（Reward）”。
    
    学生为了拿高分，会写：“开心开心开心开心……”
    
    这叫 Reward Hacking（奖励刷分）。虽然分数高，但句子已经不是人话了，模型“坍塌”了。
    
- 有 KL 的世界：
    
    你告诉学生：“你要写包含‘开心’的句子，但行文风格必须像正常的初中生（Reference Model $\pi_{ref}$）”。
    
    如果学生写“开心开心……”，这完全不像正常初中生说的话，KL 散度（差异）巨大，你会狠狠惩罚他（Loss 变大）。
    
    逼着学生写出：“今天天气真好，我很开心。” —— 既拿到了奖励，又保持了语言的流畅性。
    

**结论：KL 就是给模型戴上的“紧箍咒”，防止它为了拿奖励而胡言乱语。**


# 标准 KL 公式

KL 散度衡量的是**两个概率分布之间的距离**。在 RLHF 中，我们计算的是：**当前模型 $\pi$** 和 **参考模型 $\pi_{ref}$** 在生成同一个 Token 时的概率差异。

标准公式如下：

$$
D_{KL}(\pi || \pi_{ref}) = \mathbb{E}_{x \sim \pi} \left[ \log \frac{\pi(x)}{\pi_{ref}(x)} \right]
$$

在实际训练的一步（Step）中，我们通常简化为对当前生成的 Token 计算：

$$
KL \approx \log \left( \frac{\pi(\text{token})}{\pi_{ref}(\text{token})} \right) = \log(\pi(\text{token})) - \log(\pi_{ref}(\text{token}))
$$

#### 这里的核心是“概率比率” (Ratio)

令 $r = \frac{\pi(\text{token})}{\pi_{ref}(\text{token})}$

- **情况 A（乖孩子）**：
    
    - Ref 模型觉得生成 "apple" 的概率是 0.5。
        
    - 当前模型觉得生成 "apple" 的概率是 0.5。
        
    - $r = 1$，$\log(1) = 0$。**KL 惩罚为 0**。
        
- **情况 B（开始飘了）**：
    
    - Ref 模型觉得生成 "####" 乱码的概率是 0.0001。
        
    - 当前模型觉得生成 "####" 的概率是 0.8（因为它发现这样能拿高分）。
        
    - $r = \frac{0.8}{0.0001} = 8000$。
        
    - $\log(8000) \approx 9.0$。**KL 惩罚巨大**。


# 低方差估计器 Low Variance Estimator

标准的 $\log(r)$ 计算方式在深度学习优化中有一个致命弱点：**方差（Variance）太大，梯度不稳定。**

#### 标准估计器 (Standard Estimator) 的问题

我们通常用采样样本的平均值来估计 KL。

$$
\hat{KL}_{std} = \log r
$$

当模型初始化或训练初期，采样出的 Token 可能在 Ref 模型中概率极低（$\pi_{ref} \to 0$），导致 $r \to \infty$，$\log r$ 瞬间爆炸。这种剧烈的数值波动会让 Loss 忽大忽小，优化器（Adam）很难找到正确的方向。

#### 低方差估计器 (Low Variance Estimator)

`low_var_kl` 使用了 Schulman (PPO 作者) 推荐的一个近似公式，它是 KL 散度的一个**无偏估计（Unbiased Estimator）**，但在 $r \approx 1$ 附近更加平滑且方差更小。

公式通常如下（Verl 代码中的实现逻辑）：

$$
\hat{KL}_{low\_var} = (r - 1) - \log r
$$

或者在某些库中也被实现为：

$$
\hat{KL} \approx \frac{1}{2}(r - 1)^2
$$

(这是 $r \approx 1$ 时的泰勒展开近似)

我们看 $k = (r - 1) - \log r$ 这个公式的妙处：

它是非负的，且在 $r=1$ 时取极小值 0。它通过减去 $\log r$ 并加上线性项，抵消了部分 $\log$ 函数在极值处的剧烈波动。

标准 KL ($\log r$) 在 $r < 1$ 时（即当前模型比参考模型概率低）会变成负数。

在 Loss 中，Loss = -Reward + beta * KL。如果 KL 是负数，相当于在奖励模型！这在数学上虽然是对的（鼓励模型不要放弃 Ref 认为概率高的词），但在实际训练中，这种负数 KL 会导致方差极大，因为奖励和 KL 可能会相互抵消或放大。

low_var_kl ($(r-1) - \log r$) 的核心优势：

它永远是非负的（这是一个凸函数，最小值在 $r=1$ 时为 0）。

这意味着无论模型是概率偏高还是偏低，它都提供一个稳定的、正向的惩罚信号，防止参数乱飞。这大大降低了梯度的方差，让训练曲线像丝绸一样顺滑。


# 无偏估计器 Unbiased KL Estimate
[[../../2.5 Papers & Reports/18 DeepSeek-V3.2：Pushing the Frontier of OpenLarge Language Models|18 DeepSeek-V3.2：Pushing the Frontier of OpenLarge Language Models]]
给KL也加上重要性采样。