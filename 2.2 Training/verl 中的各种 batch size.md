![](../images/Pasted%20image%2020260410164327.png)
# Verl 中的 Batch Size 三层级

## 核心概念总览

```mermaid
flowchart TD
    A[DataLoader<br/>train_batch_size] --> B[Rollout<br/>Actor生成responses]
    B --> C[Compute Old Log Prob<br/>当前策略的log_prob]
    B --> D[Compute Ref Log Prob<br/>初始SFT模型的log_prob]
    C --> E[计算Advantage & KL]
    D --> E
    E --> F[Update Actor<br/>ppo_mini_batch_size]
    F --> G[梯度累积<br/>ppo_micro_batch_size_per_gpu]
    G --> H[Optimizer Step]
    H -->|下一轮| A
```

---

## 三层 Batch Size

| 层级 | 配置参数 | 含义 | 代码位置 |
|------|----------|------|----------|
| **Train Batch** | `data.train_batch_size` | 数据加载层级：每次从dataloader加载的prompt数量 | `ray_trainer.py:386` |
| **Mini Batch** | `actor.ppo_mini_batch_size` | 训练迭代层级：一次policy update循环中处理的样本数 | `dp_actor.py:388` |
| **Micro Batch** | `actor.ppo_micro_batch_size_per_gpu` | 前向/反向层级：单次前向/反向传播处理的样本数（per GPU，用于梯度累积） | `dp_actor.py:402` |

### 层级关系公式

```
train_batch_size × rollout.n = 总样本数（n是采样次数）
总样本数 ÷ ppo_mini_batch_size = mini-batch 数量
mini-batch ÷ ppo_micro_batch_size_per_gpu = micro-batch 数量（梯度累积步数）
```

### 代码体现

```python
# verl/workers/actor/dp_actor.py
# 1. 先按 mini_batch_size 分割
mini_batches = data.split(self.config.ppo_mini_batch_size)

# 2. 每个 mini_batch 再按 micro_batch_size_per_gpu 分割
micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

# 3. 逐个 micro_batch 进行前向/反向传播
for micro_batch in micro_batches:
    loss.backward()  # 梯度累积
```

---

## 四个关键角色

| 角色 | 本质 | 是否更新 | 作用 |
|------|------|----------|------|
| **Actor** | 当前训练的策略模型 | ✅ 每mini-batch更新 | 被优化的策略 |
| **Old Policy** | 本轮iteration开始时的Actor | ⏱️ 每轮iteration更新 | PPO重要性采样的基准 |
| **Ref Policy** | 初始SFT模型（冻结） | ❌ 永不更新 | KL散度的基准，防止偏离人类偏好太远 |
| **Rollout** | 生成过程 | - | 使用Actor生成responses |

### 关键区别：Ref vs Old

| 特性 | Ref | Old |
|------|-----|-----|
| 模型来源 | 初始SFT模型 | 本轮iteration开始时的Actor |
| 更新频率 | 永不更新 | 每轮iteration更新 |
| 主要用途 | 计算KL散度 | PPO重要性采样比率计算 |
| 代码标识 | `ref_log_prob` | `old_log_prob` |

### Ref 冻结的证据

```python
# verl/workers/fsdp_workers.py:823-838
self.ref_module_fsdp = self._build_model_optimizer(
    model_path=local_path,  # 加载初始SFT模型
    fsdp_config=...,
    optim_config=None,  # <-- 关键：没有optimizer！
    ...
)[0]  # 只取model，不取optimizer

# verl/workers/actor/dp_actor.py:62
role = "Ref" if actor_optimizer is None else "Actor"
```

---

## 完整数据流

```
Iteration t:
┌─────────────────────────────────────────────────────────────────┐
│ 1. Rollout (generate_sequences)                                  │
│    Input: train_batch_size (e.g., 1024) prompts                  │
│    Model: Actor(t) ← 这就是 "Old"                                │
│    Output: responses + rollout_log_probs (可选)                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Compute Old Log Probs (compute_log_prob)                      │
│    Batch: train_batch_size × n responses                         │
│    Micro Batch: rollout.log_prob_micro_batch_size_per_gpu        │
│    Output: old_log_probs (用于 PPO 重要性采样)                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Compute Ref Log Probs (compute_ref_log_prob)                  │
│    Batch: train_batch_size × n responses                         │
│    Micro Batch: ref.log_prob_micro_batch_size_per_gpu            │
│    Output: ref_log_probs (用于 KL 惩罚，ref 冻结)                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. Update Actor (update_policy)                                  │
│    Split by: ppo_mini_batch_size                                 │
│    Each mini batch split by: ppo_micro_batch_size_per_gpu        │
│    → 梯度累积 → optimizer.step()                                  │
│    Model: Actor(t) → Actor(t+1)                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Batch Size 配置详解

### Actor 训练相关

| 配置项 | 说明 |
|--------|------|
| `actor.ppo_mini_batch_size` | Actor更新时的mini batch大小 |
| `actor.ppo_micro_batch_size_per_gpu` | 每GPU的micro batch大小，用于梯度累积 |
| `actor.ppo_epochs` | 每个iteration中对同一份数据进行几次epoch训练 |

### Log Prob 计算相关

| 配置项 | 说明 |
|--------|------|
| `rollout.log_prob_micro_batch_size_per_gpu` | 计算old_log_probs时的forward batch大小 |
| `ref.log_prob_micro_batch_size_per_gpu` | 计算ref_log_probs时的forward batch大小 |

### 示例配置

```yaml
data:
  train_batch_size: 1024  # 每次加载1024个prompt

actor_rollout_ref:
  actor:
    ppo_mini_batch_size: 256
    ppo_micro_batch_size_per_gpu: 4
    ppo_epochs: 1

  rollout:
    n: 4  # 每个prompt生成4个response
    log_prob_micro_batch_size_per_gpu: 8

  ref:
    log_prob_micro_batch_size_per_gpu: 8
```

---

## PPO 核心算法公式

### 重要性采样比率

```python
ratio = torch.exp(log_prob - old_log_prob)  # 当前策略 vs 生成时的策略
```

### PPO 剪切损失

```python
pg_loss = -advantages * torch.clamp(ratio, 1 - clip, 1 + clip)
```

### KL 惩罚（用于reward计算）

```python
kl = old_log_prob - ref_log_prob  # 当前策略 vs 初始SFT模型
reward = token_level_score - kl * kl_ratio
```

---

## 常见问题澄清

### Q1: Old Policy 的更新频率？

**每个train batch一轮之后更新**。即每个iteration结束后，优化后的Actor成为新的Old Policy。

```
Iteration t:   Actor(t) → rollout → update → Actor(t+1)
Iteration t+1: Actor(t+1) → rollout → update → Actor(t+2)
                 ↑
               新的Old
```

### Q2: 为什么需要Ref？

Ref作为**锚点**，防止Actor在RL优化过程中偏离人类偏好太远。KL惩罚确保新策略不会离SFT模型太远。

### Q3: ppo_epochs > 1时会发生什么？

同一个batch的数据会被复用ppo_epochs次，但old_log_probs保持不变（用本轮开始时的Actor计算）。

```python
# dp_actor.py:390
on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1
```

---

## 关键源码位置

| 功能 | 文件路径 | 行号 |
|------|----------|------|
| Batch分割（mini/micro） | `verl/workers/actor/dp_actor.py` | 388-402 |
| 梯度累积 | `verl/workers/actor/dp_actor.py` | 404-506 |
| Old log prob计算 | `verl/workers/fsdp_workers.py` | 960-996 |
| Ref log prob计算 | `verl/workers/fsdp_workers.py` | 999-1031 |
| 训练循环 | `verl/trainer/ppo/ray_trainer.py` | 1305-1345 |
| Config验证 | `verl/utils/config.py` | 74-202 |

---

## 一句话总结

> **Rollout**和**Old log prob**计算用`train_batch_size`/`rollout.log_prob_micro_batch_size`，**Actor更新**用`ppo_mini_batch_size`/`ppo_micro_batch_size`，**Ref计算**用`ref.log_prob_micro_batch_size`，**Ref永不更新**，**Old每轮iteration更新**。
