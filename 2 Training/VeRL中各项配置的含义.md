### 1. 环境变量配置 (Environment Variables)
这些变量在 Python 脚本启动前设置，主要影响底层硬件通信和进程管理。

| **变量名**                                   | **含义与解释**                                                                                 |
| ----------------------------------------- | ----------------------------------------------------------------------------------------- |
| export VLLM_WORKER_MULTIPROC_METHOD=spawn | **vLLM 进程启动方式**。设置为 `spawn` 是为了避免与 PyTorch 的多进程上下文（如 CUDA 初始化）发生冲突，确保 vLLM 能够在一个干净的进程中启动。 |
| export TORCH_NCCL_BLOCKING_WAIT           | **NCCL 阻塞等待**。强制 PyTorch 在 NCCL 操作时阻塞等待，有助于在发生通信死锁或错误时更容易定位堆栈跟踪（Debug 用途）。                |

### 2. 核心算法与奖励配置 (Algorithm & Reward)
这部分定义了训练使用的核心算法（GRPO）以及如何计算奖励。

| **参数名**                               | **当前值**                  | **含义与解释**                                                                                     |
| ------------------------------------- | ------------------------ | --------------------------------------------------------------------------------------------- |
| `algorithm.adv_estimator`             | `grpo`                   | **优势估计器**。指定使用 **GRPO** 算法。GRPO 不使用传统的 Critic 模型，而是通过对同一个 Prompt 生成的一组输出计算相对优势。               |
| `reward_model.reward_manager`         | `batch`                  | **奖励管理器类型**。`batch` 表示批量计算奖励，通常用于离线或批处理式的自定义奖励函数。                                             |
| `custom_reward_function.path`         | `.../wx_reward_batch.py` | **自定义奖励函数脚本路径**。指定包含计算 Reward 逻辑的 Python 文件位置。                                                |
| `custom_reward_function.name`         | `compute_score`          | **奖励函数入口名**。指定上述脚本中被调用的具体函数名。                                                                 |
| `reward_model.launch_reward_fn_async` | `True`                   | **异步计算奖励**。开启后，奖励计算将异步执行，可以掩盖部分计算延迟，提高吞吐量。                                                    |
| `algorithm.use_kl_in_reward`          | `False`                  | **奖励中是否包含 KL 散度**。GRPO 通常在 Loss 中直接约束 KL，或者通过这种方式控制。这里设为 False，表示 Reward 纯粹来自环境/打分，不减去 KL 惩罚。 |

### 3. 数据配置 (Data Configuration)
定义训练数据来源、批次大小及序列长度限制。

| **参数名**                        | **当前值**                         | **含义与解释**                                                                                                                                                                                  |
| ------------------------------ | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `data.train_files`             | `.../train_v3_merged.parquet`   | **训练集路径**。Parquet 格式的数据文件。                                                                                                                                                                 |
| `data.val_files`               | `.../test_v3_merged_20.parquet` | **验证集路径**。用于评估模型性能的数据文件。                                                                                                                                                                   |
| `data.train_batch_size`        | `4`                             | **全局训练 Batch Size**。指每个训练步（Step）处理的 **Prompt 数量**。注意：实际处理的 Token 数 = Prompt数 × Rollout数 (`rollout.n`)。                                                                                     |
| `data.max_prompt_length`       | `6000`                          | **最大 Prompt 长度**。输入上下文的最大 Token 数，超过会被截断或过滤。LongCat 模型通常支持长文本。                                                                                                                             |
| `data.max_response_length`     | `512`                           | **最大生成长度**。模型生成的回答（Response）的最大 Token 数。                                                                                                                                                   |
| `data.filter_overlong_prompts` | `True`                          | **过滤过长 Prompt**。如果输入超过 `max_prompt_length`，直接丢弃该样本，而不是截断（避免截断导致语义丢失）。                                                                                                                      |
| `data.truncation`              | `'error'`                       | - **常规做法 (`truncation='right'` 或 `True`)**： 通常我们在做 SFT 时，如果数据太长，会直接把末尾切掉。这对普通文本分类影响不大。<br>    <br>- **当前设置 (`'error'`)**： **这里设置为报错，意味着“宁缺毋滥”。** 如果遇到超长数据，程序会直接抛出错误（或在预处理阶段跳过并报警），而不是悄悄切断。 |

### 4. Actor 模型与训练参数 (Actor Model & Training)
这是被训练的模型（Policy Model）的参数设置，主要涉及优化器、FSDP 和 Loss。

| **参数名**                                                 | **当前值**                | **含义与解释**                                                                                                                         |
| ------------------------------------------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `actor_rollout_ref.model.path`                          | `.../unify_checkpoint` | **模型权重路径**。加载预训练好的 SFT 模型（18B LongCat）作为初始权重。                                                                                     |
| `actor_rollout_ref.actor.optim.lr`                      | `1e-6`                 | **学习率**。设置为 $10^{-6}$，RL 阶段通常需要极小的学习率以防模型坍塌。                                                                                      |
| `actor_rollout_ref.actor.ppo_mini_batch_size`           | `4`                    | **PPO Mini-Batch**。在一次 PPO 更新迭代中，每次参数更新所使用的样本数。                                                                                   |
| `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`  | `1`                    | **梯度累积微批次**。单卡单次前向传播处理的样本数。配合 Gradient Checkpointing 节省显存。                                                                        |
| `actor_rollout_ref.actor.use_kl_loss`                   | `True`                 | **启用 KL Loss**。在 Loss 计算中加入与 Reference 模型的 KL 散度约束，防止模型偏离初始分布太远。                                                                  |
| `actor_rollout_ref.actor.kl_loss_coef`                  | `0.001`                | **KL 惩罚系数** ($\beta$)。控制 KL 散度在总 Loss 中的权重。                                                                                       |
| `actor_rollout_ref.actor.kl_loss_type`                  | `low_var_kl`           | **KL 计算方式**。使用低方差估计器（Low Variance KL estimator）来计算 KL 散度。                                                                         |
| `actor_rollout_ref.actor.entropy_coeff`                 | `0`                    | **熵正则化系数**。这里设为 0，表示不通过增加熵来鼓励探索（GRPO 依赖 Group 采样探索）。                                                                              |
| `actor_rollout_ref.model.enable_gradient_checkpointing` | `True`                 | **梯度检查点**。开启后在前向传播时，**不保存**中间层的激活值，只保存极少数的关键节点。当反向传播需要用到某层的激活值时，**重新计算（Re-compute）**一遍前向过程。以计算换显存，显著降低训练时的显存占用，允许训练更大的 Batch 或模型。 |
| `actor_rollout_ref.actor.fsdp_config.param_offload`     | `False`                | 模型参数是计算最高频使用的数据，如果把它们卸载到 CPU，每次前向/后向传播都要通过 PCIe 总线传输数据，速度会**极慢**。只要显存还能塞下，通常这里都设为 False。                                          |
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` | `True`                 | 这是**性价比最高**的省显存策略，因为优化器状态是模型参数的好几倍。优化器状态只在 `step()` 更新权重的那一瞬间用到。所以，把它们平时存在 CPU 内存里，只在更新权重时拷进 GPU，更新完立刻拷回 CPU。                     |
| `actor_rollout_ref.model.use_remove_padding`            | `True`                 | **去 Padding**。优化 Transformer 计算，去除序列中的 Padding Token 带来的无效计算。                                                                     |

### 5. 采样与生成配置 (Rollout)

使用 vLLM 进行数据生成（Rollout）的配置。

| **参数名**                                                       | **当前值**    | **含义与解释**                                                                                                |
| ------------------------------------------------------------- | ---------- | -------------------------------------------------------------------------------------------------------- |
| `actor_rollout_ref.rollout.name`                              | `vllm`     | **推理引擎**。指定使用 vLLM 引擎进行高性能生成。                                                                            |
| `actor_rollout_ref.rollout.n`                                 | `4`        | **Rollout 数量**。**GRPO 的核心参数**。对于每一个 Prompt，模型会生成 4 个不同的回答，用于计算组内相对优势。                                    |
| `actor_rollout_ref.rollout.tensor_model_parallel_size`        | `4`        | **TP 并行度**。vLLM 推理时的张量并行度。设置为 4，意味着模型被切分到 4 张卡上跑推理。由于你有 8 张卡，系统可能会启动 2 个 vLLM 实例（或按 verl 调度逻辑分配）。        |
| `actor_rollout_ref.rollout.gpu_memory_utilization`            | `0.4`      | **vLLM 显存占用率**。限制 vLLM 的 KV Cache 仅占用 40% 的显存。**必须设置得较低**，因为同一张 GPU 还要负责训练（Actor 权重 + 梯度），需要预留大量显存给训练过程。 |
| `actor_rollout_ref.rollout.dtype`                             | `bfloat16` | **推理精度**。使用 `bfloat16` 进行推理，兼顾精度和速度，且与训练精度匹配。                                                            |
| `actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu` | `1`        | **LogProb 计算批次**。在计算生成文本的对数概率时的微批次大小。                                                                    |

### 6. 参考模型配置 (Reference Model)
用于计算 KL 散度的冻结模型。

| **参数名**                                                   | **当前值** | **含义与解释**                                                                       |
| --------------------------------------------------------- | ------- | ------------------------------------------------------------------------------- |
| `actor_rollout_ref.ref.fsdp_config.param_offload`         | `False` | **Ref 模型参数卸载**。`False` 表示参考模型参数也在 GPU 上。_注意：这可能会导致显存压力很大，如果 OOM，可以考虑将其设为 True。_ |
| `actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu` | `1`     | **Ref 模型前向批次**。计算参考概率时的微批次大小。                                                   |

### 7. 训练器与日志配置 (Trainer & Logging)

|**参数名**|**当前值**|**含义与解释**|
|---|---|---|
|`trainer.critic_warmup`|`0`|**Critic 预热步数**。GRPO 没有传统 Critic，所以设为 0。|
|`trainer.logger`|`['console','hope']`|**日志后端**。打印到控制台，并发送到内部平台 'hope'（可能是公司内部的实验管理平台）。|
|`trainer.project_name`|`'verl_mt_grpo'`|**项目名称**。用于在实验面板上分组。|
|`trainer.experiment_name`|`'longcat_18b_grpo'`|**实验名称**。具体的实验标识。|
|`trainer.default_local_dir`|`.../longcat_sales...`|**Checkpoint 保存路径**。模型和训练状态将保存在此目录。|
|`trainer.n_gpus_per_node`|`$NUM_GPUS` (8)|**每节点 GPU 数**。告知 Trainer 使用 8 张卡。|
|`trainer.nnodes`|`$N_NODES` (1)|**节点总数**。|
|`trainer.save_freq`|`20`|**保存频率**。每 20 个 Step 保存一次 Checkpoint。|
|`trainer.test_freq`|`-1`|**测试频率**。设置为 -1 通常表示不进行周期性的测试（Evaluation），或者仅在最后测试。|
|`trainer.val_before_train`|`False`|**训练前验证**。是否在开始训练前先跑一次验证集。|
|`trainer.total_epochs`|`1`|**总 Epoch 数**。整个数据集只训练 1 个轮次。|

