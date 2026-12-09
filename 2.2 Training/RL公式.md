

## 先复习：共同的背景与记号

- 我们关注的都是“基于策略的强化学习 / 在语言模型（LM）上的策略优化”背景。策略（policy）记为 $\pi_\theta(y\mid x)$ ，表示给定提示/状态 $x$ 生成序列 $y$ 的概率（或逐 token 的条件概率乘积）。
- 行为策略（或旧策略）记为 $\pi_{\text{old}}$ 或 $\pi_{\theta_{\text{old}}}$ 。重要性采样比（importance ratio）在 token 级常写作

  $$
  r_t(\theta)=\frac{\pi_\theta(o_t\mid \text{prefix})}{\pi_{\text{old}}(o_t\mid \text{prefix})},
  $$

	序列级的比则是把对数相加再 exponentiate（见后文）。
- 优势函数（advantage）写作 $\hat A_t$ ，可以由回报与价值函数差分估计或组内归一化得到（不同算法会用不同估计方式）。
- 目标通常是在“尽量提高期望回报（或满足人类偏好）”的同时避免策略走得太远（KL 或 clip 约束）。

---

## 1) DPO — Direct Preference Optimization（直接偏好优化）

核心想法（一句话）：把“从人类偏好学习（RLHF）”的两阶段：先学 reward 再用 RL 优化，替换为 **直接对策略做最大似然（classification）损失** ，利用 Bradley–Terry / Plackett–Luce 偏好模型把“奖励→最优策略”的关系解析出来，从而把 preference 数据直接变成策略上的二分类（交叉熵）损失，省去显式 reward 模型和复杂 RL 步骤。此方法由 Rafailov 等人在 2023 年提出并在 NeurIPS 上发表。

主要公式与推导要点（简化、手推思路）：

1. 假设人类偏好满足 Bradley–Terry（两序列比较）：

   $$
   p^*(y_1 \succ y_2 \mid x) = \frac{1}{1+\exp\big( r^*(x,y_2)-r^*(x,y_1)\big)},
   $$

	其中 $r^*(x,y)$ 是理想的（未知）评分函数。
2. 用“最优策略对应某个 reward 的关系”把 reward 用最优策略 $\pi^*$ 和参考策略 $\pi_{\text{ref}}$ 表示（论文推到的 reparam）：

   $$
   r(x,y) = \log \pi^*(y\mid x) - \log \pi_{\text{ref}}(y\mid x) + \text{(只与 }x\text{有关的常数)}.
   $$

	所以偏好概率可被写成只依赖于策略比值：

   $$
   p^*(y_w \succ y_\ell \mid x)
   = \frac{1}{1+\exp\big( \log\frac{\pi^*(y_\ell\mid x)}{\pi_{\text{ref}}(y_\ell\mid x)}
   -\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}\big)}.
   $$

	（公式见论文的推导，关键是 partition function 消去后只剩策略与参考策略的比值。）
3. 把上式作为“最大似然”目标，对参数化策略 $\pi_\theta$ 做最大似然（等价于最小化交叉熵 / 二元交叉熵）：

   $$
   L_{\text{DPO}}(\theta)
   = -\mathbb{E}_{(x,y_w,y_\ell)\sim D}\Big[\log \sigma\Big(\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
   -\log\frac{\pi_\theta(y_\ell\mid x)}{\pi_{\text{ref}}(y_\ell\mid x)}\Big)\Big],
   $$

	其中 $\sigma(\cdot)$ 是 sigmoid。论文里等价地把 $\log$ 写在外面得到一段等价表达（参见 Eq.7）。

直观理解（为什么有效）：

- 目标是在对比对中把“被人类偏好”的那个序列在相对于参考策略的 log-prob 上推高，同时把被否偏的序列压低，但权重是按 DPO 的隐式“分数错排程度”调整（见梯度表达中的权重项），从而避免 naive ratio 导致退化（语言模型概率崩坏）的问题。DPO 因而既避免了训练一个 reward model 的不稳定性，也避免了 RL采样 + value 函数带来的高方差与调参困难。

实现要点 / 超参：

- 需要一个参考策略 $\pi_{\text{ref}}$ ：通常用 SFT（supervised fine-tuned）模型或用初始化模型的 MLE 拟合来得到。
- 温度 / KL 强度参数（论文中通过 reparam 控制“KL约束强度”）会影响训练稳定性；实际实现常用对数概率差直接计算，训练如同标准监督微调（无需在训练中从模型采样）。
- DPO 在实践中被发现比基于 PPO 的 RLHF 更稳定、超参更少。论文与实现仓库均开源。

优点 / 缺点：

- 优点：训练简单（监督式交叉熵），省去 reward 模型与 RL 步骤；稳定；样本利用效率高。
- 缺点：依赖偏好数据的覆盖性；理论上约束类（Bradley–Terry）和 reparam 的假定需要注意；对广义多轮/长期奖励场景的扩展需谨慎（论文中有讨论）。

---

## 2) PPO — Proximal Policy Optimization（回顾基础，后面算法都基于此做改进）

（PPO 是 RL 中常用的稳定化策略梯度方法，为理解后面算法的 clip/ratio 设计奠定基础。）

关键公式（最常见的 clip 形式）：

- 定义重要性比（token 级） $r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}$ ，优势估计 $\hat A_t$ （可用 GAE）。
- PPO 的 **裁剪替代目标（clipped surrogate）** ：

  $$
  L^{\text{CLIP}}(\theta) = -\mathbb{E}_t\Big[\min\big(r_t(\theta)\hat A_t,\; \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big].
  $$

	直观：若 $r_t$ 在 $[1-\epsilon,1+\epsilon]$ 内，则使用原始 $r_t\hat A_t$ ；若超出区间则以裁剪值替代，以避免一次更新把策略推得太远（从而造成性能崩塌）。

优势估计（GAE）简要回顾：

- GAE 的核心是对未来 TD 残差做加权和：

  $$
  \hat A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^\infty (\gamma\lambda)^l \delta_{t+l},\quad
  \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t).
  $$

	这给出一种偏差-方差可以平衡的优势估计。

PPO 的直观优点：实现简单、样本高效、通常比 TRPO 更易调参。缺点在于对于长序列（LLM 的长 token chain-of-thought）和 token-by-token 的重要性比处理会带来方差/噪声问题，这促使后来的算法做序列/组级别聚合与归一化改进（见 GRPO、GSPO、DAPO 等）。

---

## 3) GRPO — Group Relative Policy Optimization

来源与动机：GRPO 最初被用于 DeepSeek / 长 CoT（chain-of-thought）场景，其核心是 **用一组候选生成（group）来计算相对优势** 而不是使用额外的 value 网络，从而避免 value 学习带来的不稳定。DAPO 的开源论文对 GRPO 有定义与分析，并指出了 GRPO 的优势与潜在问题（如熵崩溃）。

核心机制与公式（以 DAPO 文档的表述为例）：

1. 对于每个提示 $q$ ，行为策略 $\pi_{\text{old}}$ 抽取一组 $G$ 个响应 $\{o_i\}_{i=1}^G$ （一个 group）。
2. 计算每个生成的原始回报 $R_i$ （可以是任务级正确/错误或一个 reward），然后组内标准化得到优势估计（group-relative）：

   $$
   \hat A_{i} = \frac{R_i - \text{mean}(\{R_j\})}{\text{std}(\{R_j\})}.
   $$

	这个 $\hat A_i$ 既是“相对的好坏”又自然归一化，省去了对 value 函数的显式估计。
3. 改用 token 级或序列级的 importance ratio 与 $\hat A_i$ 做类似 PPO 的更新（有多种变体），例如把每个 token 的比值与该 token 的 $\hat A_i$ 相乘再做 clip/min 操作（DAPO/GRPO 的实现细节有差异，见下）。

优点/缺点（直观）：

- 优点：免去 value 网络、组内比对对短样本更稳健；适合有“多个候选生成再排序/打分”的场景（偏好学习或问答）。
- 缺点：若 group 中样本过于相似会导致“熵崩溃”（模型变得确定性，探索不足）；GRPO 在大规模训练中可能产生训练不稳定或 reward 噪声，需要额外技巧（这也是 DAPO 提出 Clip-Higher 等对策的原因）。

---

## 4) DAPO — Decoupled Clip and Dynamic sAmpling Policy Optimization（ByteDance 等，2025）

出处：一篇 2025 年公开的开源系统论文，提出了 DAPO 并阐述了为解决大规模长 CoT RL 训练而需要的一系列技巧（Clip-Higher、Dynamic Sampling、Token-Level PG Loss、Overlong Reward Shaping 等），并给出具体目标形式。

关键公式（来自论文，手推直观）：

- DAPO 在 group + token 级上把 PPO 的 clipped surrogate 做了\*\*“解耦裁剪（decoupled clip）”\*\*，即允许上/下裁剪阈不对称（ $\epsilon_{\text{low}},\epsilon_{\text{high}}$ ），并在 token 级把比值与组内归一化的优势相乘后再求和：

  $$
  J_{\text{DAPO}}(\theta)=\mathbb{E}_{(q,a),\{o_i\}\sim\pi_{\text{old}}}
  \Bigg[\frac{1}{P_G}\sum_{i=1}^G\sum_{t=1}^{|o_i|}
  \min\Big(r_{i,t}(\theta)\hat A_{i,t},\; \mathrm{clip}(r_{i,t}(\theta),1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})\hat A_{i,t}\Big)\Bigg],
  $$

	其中

  $$
  r_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\text{old}}(o_{i,t}\mid q,o_{i,<t})},
  $$

	$\hat A_{i,t}$ 是基于组内 reward 的归一化优势（论文中定义为 $(R_i-\text{mean})/\text{std}$ 并广播到 token 级）。上式即论文中 Eq.(8) 的 token-level 版。

几项核心技巧（直观解释）：

1. **Clip-Higher（Raise the Ceiling）** ：传统 PPO 的上裁剪 $1+\epsilon$ 会抑制把小概率“探索 token”变成高概率的能力，导致探索受限并出现熵崩溃。Clip-Higher 允许更高的上界（或上/下界不对称）来鼓励探索，防止 early-collapse。
2. **Dynamic Sampling（动态采样）** ：训练中动态选择哪些样本/组参与更新，以便在训练不同阶段重视不同类型样本，提高效率与稳定性。
3. **Token-Level Policy Gradient Loss** ：对长 CoT，把策略梯度放在 token 级别（而不是仅序列级），更精细地把奖励信号分配到每个 token 的概率调整上。
4. **Overlong Reward Shaping** ：对超长生成做奖励滤波/遮盖以减少噪声（长序列容易引入噪声回报），从而稳定训练。

效果与实务：

- DAPO 在其开源系统上声称能在大模型上以更少训练步骤达成强的数学推理任务表现（示例：AIME 比赛分数），并提供完整实现与超参建议（仓库开源）。但其复杂性高于 DPO。

---

## 5) GSPO — Group Sequence Policy Optimization（或 Group Sequence PO）

出处与动机：GSPO 是较新的论文（2025 年后期/2025-07）提出，用于训练大规模 LLM，目标是 **把重要性比从 token 级聚合到序列级（基于序列似然）并进行序列级裁剪/奖励** ，从而降低 token-级噪声并在 MoE（Mixture-of-Experts）或大模型上更稳定。GSPO 在 qwen3 的训练中被采用并报告了效果提升。

核心思想与公式（直观）：

- 序列级重要性比：对一个完整生成序列 $y$ ：

  $$
  r_{\text{seq}}(\theta)=\frac{\pi_\theta(y\mid x)}{\pi_{\text{old}}(y\mid x)}
  =\exp\Big(\sum_{t}\log\frac{\pi_\theta(y_t\mid y_{<t},x)}{\pi_{\text{old}}(y_t\mid y_{<t},x)}\Big).
  $$

- GSPO 直接对序列比 $r_{\text{seq}}$ 做裁剪（sequence-level clipping）、序列级奖励与优化（而非把每个 token 的比值分开裁剪并累加）。这样做的优势：
	- 方差更低（把 token 的对数比累积后在对序列做判断，会抑制 token 级的随机波动影响）。
	- 更适合序列整体质量评价的任务（例如长推理、长上下文一致性），并在 MoE 设置下更稳定（论文中有实验对比 GRPO 优势）。

实践要点：

- 序列级比值可能是一个非常大/小的数（因为是乘积/指数）；在数值上需要对数尺度处理并谨慎裁剪/归一化。
- GSPO 在实务中常配合序列级 reward 评估与混合采样策略，以兼顾训练稳定性与收敛速度。

---

## 6) CISPO — Clipped Importance Sampling Policy Optimization

出处与动机：CISPO 在 MiniMax-M1（2025）的技术报告中被提出，核心区别在于“裁剪 **重要性采样权重** 本身（weights）而不是直接裁剪 token 的更新项”，以提高 RL 的效率与数值稳定性，特别是在超长 context / hybrid-attention + MoE 的大模型训练中表现良好。

核心想法（直观）：

- 传统剪切（PPO-clip）是把 $r_t(\theta)\hat A_t$ 的乘积做 clip（或 clip r），而 CISPO 的思想是先计算 importance weight（例如序列级或 token-级权重），直接对该权重 $w$ 做裁剪（clip）：

  $$
  w = \frac{\pi_\theta(\text{sample})}{\pi_{\text{old}}(\text{sample})},\quad
  \tilde w = \text{clip}(w,\,1-\epsilon,\,1+\epsilon),
  $$

	然后用 $\tilde w$ 去加权梯度或回报，而不是对 token-梯度项逐个 clip。这样能更直接控制采样权重的方差并避免 token-级别的不连续调节，尤其在序列很长时数值更稳定。

优点/局限：

- 优点：数值稳定，适合极长上下文与大规模并行训练（MiniMax 报告里给出训练时间/成本的工程化优势案例）。
- 局限：具体裁剪策略、权重归一化方式与 reward shaping 都会显著影响学习，需要经验化的工程技巧来调优。

---

## 把这些算法放在一起比较（直观总结）

- **PPO** ：通用、稳健、但在 LLM 长序列/长 CoT 场景会遭遇 token-级噪声与 value 学习困难。
- **DPO** ：对于偏好数据场景（RLHF）非常简单高效——把偏好直接映射成策略上的监督式 loss，省去 reward learning + RL；适合“静态偏好数据、单回合/短序列”的场景。
- **GRPO** ：以“组（group）”为单位做相对归一化优势，不学 value；适合通过样本组比较获取信号的任务，但需防止熵崩溃（为 DAPO 提出的 Clip-Higher 引发）。
- **DAPO** ：在 GRPO 基础上做大量工程改进（Clip-Higher、Dynamic Sampling、Token-Level loss、Overlong Shaping），目标是把大规模长 CoT RL 变得可复制与高效。适合工业化训练与长推理任务。
- **GSPO** ：把 ratio/clipping 移到序列级（而非 token-级），用于稳定 MoE/大模型训练并减少 token 级噪声。
- **CISPO** ：把裁剪作用于 importance weight 本身，工程上在极长上下文与大规模训练场景中能带来数值与效率优势。

---

## 参考（我在解释中主要依赖的资料，便于你深读）

- DPO 原始论文（NeurIPS 2023）：Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* （含公式与推导）。
- PPO 综述 / Spinning Up 与 HuggingFace 教程（PPO 的 clip 目标与 GAE）。
- DAPO 论文（“Decoupled Clip and Dynamic sAmpling Policy Optimization”，2025，开源实现与详尽 engineering trick）。
- GSPO（Group Sequence Policy Optimization，arXiv 2025）：关于序列级 clipping 的详细说明与实验。
- MiniMax-M1 报告（包含 CISPO 介绍与工程结果）。

---

如果你愿意，我可以接着做下面两件事（任选其一或都做）：

1. 把上面每个算法 **用一步步数学推导** 更细地写出来（例如从 RLHF 的 constrained optimization 推导 DPO 的每一步变换，并把梯度详细展开）——我会把每一步都写清楚并标注关键公式来源；
2. 根据你要实现的场景（比如你是想在本地用 Hugging Face + Transformers 实现 DPO，或在分布式环境复现实验 DAPO/GSPO），给出 **可直接运行的伪代码 / 代码骨架与超参建议** （含数值稳定技巧）。

你想先要哪一个？或者直接告诉我你更关心哪部分（理论推导还是工程实现） — 我会直接给出对应内容，不用你再确认。