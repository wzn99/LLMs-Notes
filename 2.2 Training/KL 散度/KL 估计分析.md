
# denote

- $x$：一个随机样本。  
  在 LLM RL 里，$x$ 可以是：
  - 整条回答序列 $y_{1:T}$，也可以
  - 在固定前缀 $h_t = (\text{prompt}, y_{<t})$ 下的一个 token $y_t$。
- $q(x)$：**采样分布 / 行为分布 / 当前写在期望号下面的分布**。
- $p(x)$：和 $q$ 比较的另一个分布，通常是**参考分布**。
- $x \sim q$：表示“从分布 $q$ 中采样 $x$”。
- $\mathbb{E}_{x \sim q}[\cdot]$：对 $q$ 的期望。

# KL 估计公式

$$
D_{\mathrm{KL}}(q \| p) = \mathbb{E}_{x \sim q}\left[\log \frac{q(x)}{p(x)}\right].
$$

令

$$
r(x) = \frac{p(x)}{q(x)}, \qquad
\ell(x) = \log \frac{q(x)}{p(x)} = -\log r(x).
$$

那么常见的三个单样本估计器是：

$$
k_1 = \ell = -\log r
$$

$$
k_2 = \frac{1}{2}\ell^2 = \frac{1}{2}(\log r)^2
$$

$$
k_3 = (r - 1) - \log r = (r - 1) + \ell
$$


# 映射到 LLM RL 的 KL 公式

对一个 prompt $x$，设模型生成回答 $y_{1:T}$。

### sequence-level reverse KL

$$
D_{\mathrm{KL}}(\pi_\theta(\cdot \mid x) \| \pi_{\mathrm{ref}}(\cdot \mid x))
= \mathbb{E}_{y_{1:T} \sim \pi_\theta(\cdot \mid x)}
\left[
\log \frac{\pi_\theta(y_{1:T} \mid x)}{\pi_{\mathrm{ref}}(y_{1:T} \mid x)}
\right].
$$

因为自回归分解，

$$
\log \frac{\pi_\theta(y_{1:T} \mid x)}{\pi_{\mathrm{ref}}(y_{1:T} \mid x)}
= \sum_{t=1}^T \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\mathrm{ref}}(y_t \mid x, y_{<t})}.
$$

于是可以在每个 prefix $h_t = (x, y_{<t})$ 上定义：

$$
q_t(a) = \pi_\theta(a \mid h_t), \qquad
p_t(a) = \pi_{\mathrm{ref}}(a \mid h_t), \qquad
a = y_t \sim q_t.
$$

然后每个 token 的 estimator 就是

$$
k_{1,t} = \log \frac{q_t(y_t)}{p_t(y_t)}
$$

$$
k_{2,t} = \frac{1}{2}\left(\log \frac{q_t(y_t)}{p_t(y_t)}\right)^2
$$

$$
k_{3,t} = \frac{p_t(y_t)}{q_t(y_t)} - 1 + \log \frac{q_t(y_t)}{p_t(y_t)}
$$

把它们在 $t$ 上求和，就是 sequence-level 的 token 分解版本。  
近期分析指出，这种 token-level 分解可视为 sequence-level KL 的 Rao-Blackwellized 估计，通常会进一步降方差。


# 什么是 KL 的蒙特卡洛估计

真实的期望 $\mathbb{E}_{x \sim D}\mathbb{E}_{y \sim \pi(\cdot \mid x)}[f(x, y)]$ 真需要对数据分布中的 $x$ 和模型分布下的 $y \mid x$ 都求平均；实际训练时只用一个 batch 的 $x$ 和每个 $x$ rollout 出来的有限个 $y$，来近似这个期望。

# 方差大小对比

在 PPO / GRPO / KL 估计里，通常 policy 不会离 reference 太远，所以 $\Delta = \log r$ 大多数时候是个 **接近 0 的小量**。
这时：
- k1 是线性的：$\Delta$
- k2 是二次的：$\frac12\Delta^2$ ，所以小波动被压得更小了， 因此方差小于 k1。
- k3 代入泰勒展开：

$$
k_3 \approx \varepsilon - \left(\varepsilon - \frac{\varepsilon^2}{2} + \frac{\varepsilon^3}{3} - \cdots \right)
= \frac{\varepsilon^2}{2} - \frac{\varepsilon^3}{3} + \cdots
$$

- 主导波动项为二次，因此方差也小于 k1。


# 目标是否有偏

k1：最朴素、最“忠实”的 Monte Carlo 估计，所以无偏。

问题：
1. Monte Carlo 估计的 k1 可能为负，此时的梯度起到反作用。
2. 方差大，容易训崩。
	1. 为什么方差大不好：可以这么粗略地从直觉上理解：如果我们大脑的大量神经元，为了学习，一下往A 方向剧变，一下往 B 方向剧变，这很可能让我们变傻，这也就是高方差带来的不稳定，导致训练崩溃。

k2：显然它的期望是 $\frac{1}{2}\mathbb{E}[k_1^2]$，因此偏离了标准的 KL 散度，有偏。
但好处是非负、低方差。

k3：

$$
\mathbb{E}_{x \sim q}\left[\frac{p(x)}{q(x)}\right]
= \sum_x q(x)\frac{p(x)}{q(x)}
= \sum_x p(x)
= 1
$$

因此 $r - 1$ 的期望为 $0$，它不改期望，但会消掉 $k_1$ 里最主要的一阶波动。
目标无偏，并且也非负、低方差。


# 梯度是否有偏

省略长篇数学推导。
## 为什么k1的梯度会有偏
由于k1 的正确梯度应该是对一个关于 θ 的期望求导，而 LLM RL中是先把 y 采样出来（因为无法得出所有的 y）固定住，再只对样本值本身求导。由于 y 本身依赖θ，采样出来后依赖路径被截断（因为采样操作不可微），如果 k1 直接当 loss，就导致了有偏。
但可以用修正的估计器 k1​(y)∇θ​logπθ​(y∣x) 就可以实现有偏，如果把 k1 估计加入 reward，IS 就可以提供∇θ​logπθ​(y∣x)，修正该问题，实现无偏。
## 结论 
1. 以下三种情况梯度行为一致，均**无偏**且方差相同，可作为推荐策略：
	1. k1 作为奖励时
	2. k2 作为损失时（朴素同策略实现）
	3. k3 作为损失时（统一同/异策略实现）
2. k1 作为损失时（统一同/异策略实现），其梯度虽与上述情况一致（无偏），但**方差更高**（多出一项零偏差非零方差的项）。
3. 除以上列出的情况外，其他使用方式在梯度上均存在偏差，属于**错误方法**。

ps：
- **朴素同策略**：采样分布即为KL散度分子部分的分布。
- **统一同/异策略**：在异策略下，采样分布 μ 不必与目标分布 q 相同，只需在随机变量部分乘上重要性权重即可。
# DeepSeek-V3.2  无偏

![](images/Pasted%20image%2020260416185735.png)
即把 k3 加上重要性采样，从 off-policy 改成了统一同/异策略。