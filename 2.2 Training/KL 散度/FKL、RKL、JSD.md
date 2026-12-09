## 公式

设两个分布 $p,q$ 。

### 1\. Forward KL

$$
D_{\mathrm{KL}}(p\|q)=\sum_x p(x)\log\frac{p(x)}{q(x)}
$$

### 2\. Reverse KL

$$
D_{\mathrm{KL}}(q\|p)=\sum_x q(x)\log\frac{q(x)}{p(x)}
$$

### 3\. JSD

先定义中间分布

$$
m=\frac{p+q}{2}
$$

再定义

$$
\mathrm{JSD}(p,q)=\frac12 D_{\mathrm{KL}}(p\|m)+\frac12 D_{\mathrm{KL}}(q\|m)
$$

---

## 特点

### Forward KL

- 倾向 **mode-covering**
- 怕 **漏掉** $p$ 的高概率区域
- 常让分布更“宽”、更分散

### Reverse KL

- 倾向 **mode-seeking**
- 怕跑到 $p$ 的低概率区域
- 常让分布更“尖”、更集中，熵更低

rkl 的目标是把自己的概率放对地方，RL 的数据是自己rollout产生的，并且用 reward 在把当前策略的概率质量，**往“更对”的区域推**，虽然不是用另一个分布来对齐，但可以视为隐式地用 rkl 学习了一个隐含的 reward-induced 分布。

### JSD

- **对称**
- 比 KL **更温和、更稳定**
- 一般介于 forward 和 reverse 之间，不那么极端




# SFT 与 FKL

**SFT 是隐式 forward KL** ，这基本成立。  
设专家/数据分布是 $q(y\mid x)$ ，模型是 $\pi_\theta(y\mid x)$ 。SFT 做的是最小化负对数似然：

$$
\mathcal L_{\text{SFT}}
= \mathbb E_{(x,y)\sim q}\big[-\log \pi_\theta(y\mid x)\big]
$$

而

$$
\mathbb E_q[-\log \pi_\theta]
= H(q)+\mathrm{KL}(q\|\pi_\theta).
$$

直觉上也能这样记：

- **forward KL（SFT）** ：更在意“数据里有的模式都别漏掉”，所以更像 **覆盖数据分布**。
- **reverse-KL-like RL** ：更在意“把概率集中到高 reward 的那些模式上”，所以更像 **朝高分模式收缩** 。

设训练数据分布是 $q(x,y)$ ，模型分布是 $\pi_\theta(y\mid x)$ 。
## 1\. SFT 的 loss

SFT 通常做的是最大似然，也就是最小化负对数似然：

$$
\mathcal L_{\text{SFT}}
= \mathbb E_{(x,y)\sim q(x,y)}[-\log \pi_\theta(y\mid x)].
$$

如果写成数据集平均，就是

$$
\mathcal L_{\text{SFT}}
\approx \frac{1}{N}\sum_{i=1}^N -\log \pi_\theta(y_i\mid x_i).
$$

## 2\. forward KL 的公式

forward KL 是

$$
\mathrm{KL}(q(y\mid x)\|\pi_\theta(y\mid x))
= \mathbb E_{y\sim q(y\mid x)}
\left[
\log \frac{q(y\mid x)}{\pi_\theta(y\mid x)}
\right].
$$

展开一下：

$$
\mathrm{KL}(q\|\pi_\theta)
=
\mathbb E_q[\log q(y\mid x)]
-
\mathbb E_q[\log \pi_\theta(y\mid x)].
$$

改写成

$$
\mathrm{KL}(q\|\pi_\theta)
=
- H(q(\cdot\mid x))
+
\mathbb E_q[-\log \pi_\theta(y\mid x)].
$$

其中 $H(q)$ 是数据分布的熵，和模型参数 $\theta$ 无关。

---

## 3\. 和 SFT loss 对比

SFT loss 是

$$
\mathbb E_q[-\log \pi_\theta(y\mid x)].
$$

forward KL 是

$$
\mathrm{KL}(q\|\pi_\theta)
=
\mathbb E_q[-\log \pi_\theta(y\mid x)] - H(q).
$$

所以两者只差一个常数项：

$$
\mathcal L_{\text{SFT}}
=
\mathrm{KL}(q\|\pi_\theta) + H(q).
$$

因为 $H(q)$ 不依赖 $\theta$ ，所以：

$$
\arg\min_\theta \mathcal L_{\text{SFT}}
=
\arg\min_\theta \mathrm{KL}(q\|\pi_\theta).
$$

这就是为什么说：

> **SFT 本质上是在最小化 forward KL。**


