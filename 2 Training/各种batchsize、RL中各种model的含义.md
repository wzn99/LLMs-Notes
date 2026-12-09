# 各种batchsize的含义

### 1. **各个批次的定义**
- **`global_batch_size`**: 一次参数更新所使用的总样本数(跨所有GPU)
- **`train_batch_size`**: PPO中一个step收集的总经验数(rollout buffer大小)
- **`micro_batch_size`**: 单个GPU上每次前向/反向传播处理的样本数,受GPU显存限制
- **`ppo_mini_batch_size`**: PPO更新时从train_batch中采样的子批次大小
### 2. **它们的关系**
```
gradient_accumulation_steps = global_batch_size / (micro_batch_size × num_gpus)

PPO updates per epoch = train_batch_size / ppo_mini_batch_size
```

**典型训练流程:**
```
1. 收集 train_batch_size 条经验 (例如: 512条)
2. 将这些经验分成若干 ppo_mini_batch (例如: 512/128 = 4个mini-batch)
3. 每个 mini_batch 再分成 micro_batch 进行实际计算
4. 重复多个 PPO epochs
```

# RL中各模型的角色和更新机制

|模型|作用|更新单位|更新频率|
|---|---|---|---|
|**Actor**|当前正在训练的策略模型|`ppo_mini_batch_size`|每个mini-batch都更新|
|**Critic**|价值函数,估计状态价值|`ppo_mini_batch_size`|每个mini-batch都更新|
|**Reference**|参考模型,计算KL散度|**不更新**|固定(或极少更新)|
|**Old/Start**|生成经验时的Actor快照|`train_batch_size`|每收集完一批经验后更新|
|**Reward Model**|提供奖励信号|**不更新**|在RLHF训练前已训练好|

**一个完整训练循环:**

```
1. Old_model = copy(Actor)
2. 用 Old_model 收集 512 条经验
3. 对这 512 条经验训练 4 个 epochs:
   Epoch 1-4: 每个epoch
     - Mini-batch 1 (128条): 更新 Actor & Critic
     - Mini-batch 2 (128条): 更新 Actor & Critic  
     - Mini-batch 3 (128条): 更新 Actor & Critic
     - Mini-batch 4 (128条): 更新 Actor & Critic
4. 回到步骤1

整个过程中:
- Reference Model: 始终不变
- Reward Model: 始终不变
```

## 关键要点

1. **梯度累积**: `micro_batch_size` 是显存约束,通过累积实现更大的有效batch
2. **PPO的on-policy特性**: 需要 old_model 来进行重要性采样修正
3. **KL正则化**: reference_model 防止过度优化导致模型崩溃
	1. 一个step中的第一个mini-batch，ref=old，此时KL=0
4. **多epoch训练**: PPO可以对同一批数据训练多轮(与传统RL不同)

这种设计平衡了样本效率、训练稳定性和计算资源的限制。





