# Kuaiyi_megatron.sh 训练脚本解读文档

  

## 📋 文档概述

  

本文档详细解读 `/mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl/Kuaiyi_megatron.sh` 训练脚本，帮助理解训练流程、需要修改的参数、数据与奖励函数位置，以及前置准备工作。

  

---

  

## 🎯 训练任务概览

  

这是一个基于 **VERL (Versatile Efficient RLHF Library)** 框架的 **DAPO (Direct Advantage Policy Optimization)** 训练脚本，用于快意的 46B 规模 MoE 模型的 RLHF 训练。

  

| 属性 | 值 |

|------|-----|

| **模型** | 快意 46B MoE 模型 |

| **训练算法** | DAPO (GRPO 变体) |

| **并行框架** | Megatron-LM |

| **推理引擎** | SGLang |

| **分布式训练** | 多机多卡 (8 GPUs/节点) |

  

---

  

## 🔄 训练流程详解

  

### 整体流程图

  

```

┌─────────────────────────────────────────────────────────────────────────────┐

│ DAPO 训练流程 │

├─────────────────────────────────────────────────────────────────────────────┤

│ │

│ 1. 初始化阶段 │

│ ├── 创建软链接 ln -s /mmu_mllm_hdd /mllm_hdd │

│ ├── 读取 hostfile 确定节点数 │

│ └── 设置各类环境变量 │

│ │

│ 2. 数据加载 │

│ ├── 加载训练数据: dapo-math-17k_clean_sys.json │

│ └── 加载验证数据: aime960_math_verify_sys.json │

│ │

│ 3. 模型初始化 (Actor + Reference) │

│ ├── 从 HF 格式加载模型权重 │

│ ├── 使用 Megatron 进行模型并行 (PP=8, TP=1, EP=8) │

│ └── 配置 Offload 策略 (参数/梯度/优化器) │

│ │

│ 4. Rollout 阶段 (SGLang 推理) │

│ ├── 生成响应 (n=16, 即每个 prompt 生成 16 个 response) │

│ ├── 异步模式生成 (async rollout) │

│ └── 使用 Tensor Parallel = 4 进行推理 │

│ │

│ 5. 奖励计算 (Reward Computation) │

│ ├── DAPO Reward Manager 处理 │

│ ├── 基于规则的奖励函数 (数学答案匹配) │

│ └── Filter Groups (过滤低质量样本) │

│ │

│ 6. 优势估计 (Advantage Estimation) │

│ ├── GRPO (Group Relative Policy Optimization) │

│ └── 组内归一化计算优势值 │

│ │

│ 7. 策略更新 (Policy Update) │

│ ├── PPO 训练 (mini-batch=32) │

│ ├── 使用 clip_ratio_low/high 进行裁剪 │

│ └── 动态 batch size 调整 │

│ │

│ 8. 验证与保存 │

│ ├── 每 5 步进行一次验证 │

│ └── 每 5000 步保存 checkpoint │

│ │

└─────────────────────────────────────────────────────────────────────────────┘

```

  

### 关键训练参数

  

| 参数 | 值 | 说明 |

|------|-----|------|

| `GEN_BATCH_SIZE` | 384 | 生成阶段 batch size |

| `PROMPT_BATCH_SIZE` | 128 | 训练 prompt batch size |

| `NUM_GENERATION` | 16 | 每个 prompt 生成响应数 |

| `PPO_MINI_BATCH_SIZE` | 32 | PPO 更新 mini-batch 大小 |

| `NUM_WORKER` | 8 | Rollout buffer worker 数量 |

| `ROLLOUT_BUFFER_CAPACITY` | 48 | Rollout 缓冲区容量 |

  

---

  

## ⚙️ 需要修改的关键参数

  

### 1. 模型路径 (必须修改)

  

```bash

# 当前配置

LLM="/mmu_nlp_hdd/juhengrui/46ckpt/hf_bin_fsdp"

DIST_CKPT_PATH="/mmu_nlp_hdd/juhengrui/46ckpt/46_sft_torch/dist/torch_dist/release"

  

# 修改为你自己的模型路径

LLM="/path/to/your/model/hf_format"

DIST_CKPT_PATH="/path/to/your/megatron_dist_ckpt"

```

  

### 2. 数据路径 (必须修改)

  

```bash

# 当前配置

data.train_files='["/mmu_nlp_hdd/niusiyuan/verl_0605_long_v0627/data_bx_short/dapo-math-17k_clean_sys.json"]'

data.val_files='["/mmu_nlp_hdd/niusiyuan/verl_0605_long_v0627/data/val/aime960_math_verify_sys.json"]'

  

# 修改为你自己的数据路径

data.train_files='["/path/to/your/train_data.json"]'

data.val_files='["/path/to/your/val_data.json"]'

```

  

### 3. 分布式配置 (根据硬件修改)

  

```bash

# 当前配置 (8节点，每节点8卡)

N_GPUS_PER_NODE=8

NODES=$(wc -l < $HOSTFILE) # 从 hostfile 自动读取

  

# 并行策略配置

TP=1 # Tensor Parallel (训练)

PP=8 # Pipeline Parallel

CP=1 # Context Parallel

EP=8 # Expert Parallel (MoE)

INFER_TP=4 # Tensor Parallel (推理)

  

# 根据你的硬件环境调整

```

  

### 4. 训练超参数 (可选修改)

  

```bash

# Batch Size 配置

GEN_BATCH_SIZE=384 # 根据显存调整

PROMPT_BATCH_SIZE=128 # 根据显存调整

PPO_MINI_BATCH_SIZE=32 # 根据显存调整

NUM_GENERATION=16 # 每个 prompt 生成数量

  

# 学习率与优化器

actor_rollout_ref.actor.optim.lr=1e-6

actor_rollout_ref.actor.optim.lr_warmup_steps=10

actor_rollout_ref.actor.optim.weight_decay=0.1

  

# 序列长度

data.max_prompt_length=4096

data.max_response_length=8192

  

# 训练轮数

trainer.total_epochs=10

```

  

### 5. 日志与保存 (建议修改)

  

```bash

# 项目名称与实验名称

project_name="Kuaiyi-46B-DAPO"

experiment_name='kuaiyi46b_megatron_sglang'

  

# 修改为你自己的项目名

project_name="Your-Project-Name"

experiment_name='your_experiment_name'

  

# Checkpoint 保存路径

CKPT_DIR="${HOME}/ckpts/${project_name}/${experiment_name}/"

  

# 保存频率

trainer.save_freq=5000 # 每5000步保存

trainer.test_freq=5 # 每5步验证

```

  

### 6. Weights & Biases 配置 (可选)

  

```bash

# 当前使用本地 WandB

++user_custom_env.WANDB_API_KEY=local-e7f5c4b994f551dce31a51b20daac7f1eb528d88

  

# 修改为官方 WandB 或使用其他 logger

trainer.logger=['console'] # 仅使用控制台日志

# 或

trainer.logger=['console','wandb']

```

  

---

  

## 📁 数据格式说明

  

### 训练数据格式

  

数据文件是 JSON 格式，每个样本包含以下字段：

  

```json

{

"prompt": [

{"role": "system", "content": "你是一个数学助手..."},

{"role": "user", "content": "计算 1+1="}

],

"ground_truth": "2",

"data_source": "math"

}

```

  

**关键字段:**

- `prompt`: 对话格式的提示词列表

- `ground_truth`: 标准答案 (用于奖励计算)

- `data_source`: 数据源标识 (用于选择奖励函数)

  

### 数据配置参数

  

```bash

data.prompt_key=prompt # prompt 字段名

data.truncation='left' # 超长截断方式: left/right/error

data.filter_overlong_prompts=True # 过滤超长 prompt

```

  

---

  

## 🎁 奖励函数 (Reward Function)

  

### 奖励函数位置

  

脚本使用 **DAPO Reward Manager**，奖励函数定义在以下位置：

  

| 文件路径 | 说明 |

|---------|------|

| `/mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl/verl/utils/reward_score/math_reward.py` | 数学奖励函数 (默认) |

| `/mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl/verl/workers/reward_manager/dapo.py` | DAPO Reward Manager |

| `/mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl/verl/trainer/ppo/reward.py` | 奖励加载逻辑 |

  

### 数学奖励函数详解

  

**math_reward.py** 中的核心函数：

  

```python

def compute_score(solution_str, ground_truth) -> float:

"""

计算模型输出的奖励分数

Args:

solution_str: 模型生成的答案文本

ground_truth: 标准答案

Returns:

1.0: 答案正确

0.0: 答案错误

"""

# 1. 提取 \boxed{} 中的答案

string_in_last_boxed = last_boxed_only_string(solution_str)

# 2. 标准化答案格式

answer = remove_boxed(string_in_last_boxed)

# 3. 比较答案是否等价

if is_equiv(answer, ground_truth):

return 1.0

return 0.0

```

  

### 自定义奖励函数

  

如果需要使用自定义奖励函数，可以通过以下方式：

  

```bash

# 方式1: 通过配置文件指定

custom_reward_function.path=/path/to/your/reward.py

custom_reward_function.name=compute_score

  

# 方式2: 修改 reward_manager 配置

reward_model.reward_manager=your_custom_manager

```

  

### 当前脚本的奖励配置

  

```bash

# 使用 DAPO Reward Manager

reward_model.reward_manager=dapo

  

# 禁用奖励模型 (使用规则奖励)

++reward_model.enable_reward_workers=False

  

# 禁用超长惩罚

+reward_model.reward_kwargs.overlong_buffer_cfg.enable=False

  

# 奖励计算相关参数

+reward_model.reward_kwargs.max_resp_len=8192

```

  

### Filter Groups 配置 (DAPO 特性)

  

```bash

# 启用组过滤 (过滤掉正确率=0或=1的组)

algorithm.filter_groups.enable=True

algorithm.filter_groups.metric=acc

algorithm.filter_groups.max_num_gen_batches=1

```

  

---

  

## 🚀 前置步骤与启动流程

  

### 前置依赖

  

1. **环境准备**

```bash

# 安装依赖

pip install -r requirements.txt

pip install -r requirements_sglang.txt

# 如果使用 Megatron

pip install megatron-lm

```

  

2. **Ray 集群启动** ⚠️ **重要**

  

这是必须的前置步骤！脚本依赖 Ray 进行分布式调度。

  

```bash

# 方法1: 使用项目自带的启动脚本

bash /mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl/start_ray_cluster.sh

# 方法2: 手动启动 Ray

# 在 head 节点

ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265 --port=6379

# 在 worker 节点

ray start --address="<head-node-ip>:6379" --disable-usage-stats

```

  

3. **Hostfile 配置**

  

确保 `/etc/mpi/hostfile` 存在且格式正确：

```

10.0.0.1

10.0.0.2

10.0.0.3

...

```

  

4. **模型文件准备**

  

- 确保模型路径存在且包含 HuggingFace 格式的模型文件

- 如果使用 Megatron 分布式 checkpoint，确保 `DIST_CKPT_PATH` 有效

  

5. **数据文件准备**

  

确保训练和验证数据文件存在且格式正确。

  

### 启动训练

  

```bash

# 进入项目目录

cd /mmu_nlp_hdd/lvminxuan/for_junmin/kai-verl

  

# 方式1: 直接运行 (使用默认 hostfile)

bash Kuaiyi_megatron.sh

  

# 方式2: 指定 hostfile

bash Kuaiyi_megatron.sh /path/to/your/hostfile

  

# 方式3: 使用 mpi 启动 (多机)

mpirun --allow-run-as-root -hostfile /etc/mpi/hostfile bash Kuaiyi_megatron.sh

```

  

---

  

## 📊 关键配置详解

  

### Megatron 并行配置

  

```bash

# Actor 模型并行配置

actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=8 # PP=8

actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 # TP=1

actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 # EP=8 (MoE)

actor_rollout_ref.actor.megatron.context_parallel_size=1 # CP=1

  

# Offload 配置 (节省显存)

actor_rollout_ref.actor.megatron.param_offload=True

actor_rollout_ref.actor.megatron.optimizer_offload=True

actor_rollout_ref.actor.megatron.grad_offload=True

  

# 重计算配置 (节省显存，增加计算)

+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform

+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full

```

  

### Rollout (SGLang) 配置

  

```bash

# 使用异步 rollout 模式

rollout_mode="async"

rollout_name="sglang"

  

# SGLang 引擎参数

+actor_rollout_ref.rollout.engine_kwargs.sglang.disable_radix_cache=False

+actor_rollout_ref.rollout.engine_kwargs.sglang.chunked_prefill_size=2048

+actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_max_bs=384

  

# 推理并行度

actor_rollout_ref.rollout.tensor_model_parallel_size=4 # INFER_TP=4

```

  

### 算法配置 (DAPO)

  

```bash

# 使用 GRPO 优势估计

algorithm.adv_estimator=grpo

  

# 不使用 KL 惩罚

algorithm.kl_ctrl.kl_coef=0.0

actor_rollout_ref.actor.use_kl_loss=False

  

# GSPO 损失模式

actor_rollout_ref.actor.policy_loss.loss_mode=gspo

  

# Clip 参数 (DAPO 特点: 使用很小的 clip 范围)

actor_rollout_ref.actor.clip_ratio_low=0.0003

actor_rollout_ref.actor.clip_ratio_high=0.0004

actor_rollout_ref.actor.clip_ratio_c=10.0

  

# 损失聚合方式

data.return_raw_chat="True"

actor_rollout_ref.actor.loss_agg_mode="token-mean"

```

  

---

  

## 🔧 常见问题排查

  

### 1. Ray 连接问题

  

```bash

# 检查 Ray 是否启动

ray status

  

# 如果 Ray 未启动，先启动 Ray

bash start_ray_cluster.sh

```

  

### 2. NCCL 通信问题

  

脚本已配置了 NCCL 环境变量：

```bash

++user_custom_env.NCCL_IB_DISABLE=0

++user_custom_env.NCCL_IB_GID_INDEX=3

++user_custom_env.NCCL_SOCKET_IFNAME="bond0"

++user_custom_env.NCCL_IB_HCA="mlx5"

```

  

如果遇到通信问题，可能需要根据你的网络环境调整这些参数。

  

### 3. 显存不足 (OOM)

  

调整以下参数减少显存使用：

```bash

# 减少 batch size

GEN_BATCH_SIZE=256

PROMPT_BATCH_SIZE=64

PPO_MINI_BATCH_SIZE=16

  

# 启用 offload

ALL_OFFLOAD=True

  

# 减少序列长度

data.max_prompt_length=2048

data.max_response_length=4096

  

# 启用重计算

+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full

```

  

### 4. 模型加载失败

  

确保模型路径正确，且包含以下文件：

- `config.json`

- `pytorch_model.bin` 或 `model.safetensors`

- `tokenizer.json`

  

---

  

## 📚 相关文件索引

  

| 文件路径 | 用途 |

|---------|------|

| `verl/trainer/main_dapo.py` | DAPO 训练主入口 |

| `verl/trainer/config/ppo_megatron_trainer.yaml` | 主配置文件 |

| `recipe/dapo/config/dapo_megatron_trainer.yaml` | DAPO 专用配置 |

| `verl/utils/reward_score/math_reward.py` | 数学奖励函数 |

| `verl/workers/reward_manager/dapo.py` | DAPO Reward Manager |

| `start_ray_cluster.sh` | Ray 集群启动脚本 |

  

---

  

## 📝 总结

  

运行此脚本需要：

  

1. ✅ **启动 Ray 集群** (必须)

2. ✅ **修改模型路径** (必须)

3. ✅ **修改数据路径** (必须)

4. ✅ **根据硬件调整并行配置** (可选)

5. ✅ **配置日志与保存路径** (建议)

6. ✅ **准备数据文件** (必须)

  

奖励函数默认使用 `math_reward.py` 中的数学答案匹配逻辑，如需自定义请修改对应文件或通过配置指定。