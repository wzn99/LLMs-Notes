# VERL 奖励函数设计文档

  

## 📚 文档概述

  

本文档详细介绍 VERL (Versatile Efficient RLHF Library) 框架中的奖励函数设计架构，包括奖励计算模块、奖励管理器的实现原理以及各类任务的评分逻辑。

  

---

  

## 🏗️ 整体架构

  

```

┌─────────────────────────────────────────────────────────────────────────────┐

│ 奖励函数整体架构 │

├─────────────────────────────────────────────────────────────────────────────┤

│ │

│ ┌─────────────────────────────────────────────────────────────────────┐ │

│ │ Reward Manager 层 │ │

│ │ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────┐ │ │

│ │ │ DAPO │ │ Naive │ │ PRIME │ │ KeyE │ │ │

│ │ │ (默认) │ │ (基础版) │ │ │ │ │ │ │

│ │ └─────────────┘ └─────────────┘ └─────────────┘ └───────────┘ │ │

│ │ │ │

│ │ 功能：管理奖励计算流程、处理并发、超时控制、日志记录 │ │

│ └─────────────────────────────────────────────────────────────────────┘ │

│ │

│ ┌─────────────────────────────────────────────────────────────────────┐ │

│ │ Reward Score 计算层 │ │

│ │ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────┐ │ │

│ │ │ Math │ │ Code │ │ QA/EM │ │ Other │ │ │

│ │ │ 数学任务 │ │ 代码任务 │ │ 问答任务 │ │ 其他任务 │ │ │

│ │ └─────────────┘ └─────────────┘ └─────────────┘ └───────────┘ │ │

│ │ │ │

│ │ 功能：具体评分逻辑实现、答案解析、正确性验证 │ │

│ └─────────────────────────────────────────────────────────────────────┘ │

│ │

│ ┌─────────────────────────────────────────────────────────────────────┐ │

│ │ 注册与配置层 │ │

│ │ - Registry: 奖励管理器注册表 │ │

│ │ - ScoringConfig: 分数配置 (正确/错误/格式错误等) │ │

│ │ - RewardTypes: 输入输出数据类型定义 │ │

│ └─────────────────────────────────────────────────────────────────────┘ │

│ │

└─────────────────────────────────────────────────────────────────────────────┘

```

  

---

  

## 📂 核心文件目录结构

  

```

verl/

├── utils/reward_score/ # 奖励计算实现

│ ├── __init__.py # 统一入口: default_compute_score, dapo_wi_rllm_compute_score

│ ├── reward_config.py # ScoringConfig: 分数配置

│ ├── reward_types.py # 数据类型定义: RewardInput, RewardOutput, RewardType

│ ├── math_reward.py # MATH数据集评分

│ ├── math_dapo.py # DAPO数学评分 (支持math-verify)

│ ├── math_verify.py # Math-Verify库包装

│ ├── gsm8k.py # GSM8K数据集评分

│ ├── code_r1_compute.py # Code-R1代码评分

│ ├── rllm_code_reward.py # 多代码数据集评分 (LCB, HumanEval, etc.)

│ ├── search_r1_like_qa_em.py # 搜索问答任务评分

│ └── ... # 其他任务评分模块

│

└── workers/reward_manager/ # 奖励管理器

├── __init__.py

├── registry.py # 注册表: register, get_reward_manager_cls

├── abstract.py # 抽象基类: AbstractRewardManager

├── dapo.py # DAPO奖励管理器 (默认)

├── naive.py # 基础奖励管理器

├── prime.py # PRIME奖励管理器

└── batch.py # 批处理奖励管理器

```

  

---

  

## 🔧 核心组件详解

  

### 1. 注册表机制 (Registry)

  

**文件**: `verl/workers/reward_manager/registry.py`

  

```python

# 装饰器注册方式

@register("dapo")

class DAPORewardManager(AbstractRewardManager):

...

  

# 获取管理器类

reward_manager_cls = get_reward_manager_cls("dapo")

```

  

**已注册的奖励管理器**:

| 名称 | 类 | 特点 |

|------|-----|------|

| `dapo` | `DAPORewardManager` | 默认，支持超时控制、多进程、超长惩罚 |

| `naive` | `NaiveRewardManager` | 基础版，单线程顺序处理 |

| `prime` | `PRIMERewardManager` | PRIME算法专用 |

| `batch` | `BatchRewardManager` | 批处理优化版 |

  

---

  

### 2. 抽象基类 (AbstractRewardManager)

  

**文件**: `verl/workers/reward_manager/abstract.py`

  

```python

class AbstractRewardManager(ABC):

@abstractmethod

def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key="data_source", **kwargs):

pass

@abstractmethod

def __call__(self, data: DataProto, return_dict: bool = False):

"""返回奖励张量或字典"""

pass

```

  

**关键参数**:

- `tokenizer`: 用于解码 token IDs 为文本

- `num_examine`: 打印到控制台调试的样本数量

- `compute_score`: 具体的评分函数

- `reward_fn_key`: 数据集中用于路由奖励函数的字段 (默认: "data_source")

  

---

  

### 3. DAPO 奖励管理器 (默认)

  

**文件**: `verl/workers/reward_manager/dapo.py`

  

#### 特点

1. **多进程并行处理**: 使用 `ProcessPool` 并发计算奖励

2. **超时控制**: 每个任务 50 秒超时，防止卡住

3. **超长惩罚**: 支持对超长响应进行惩罚

4. **日志记录**: 详细的处理日志

  

#### 核心流程

```python

def __call__(self, data: DataProto, return_dict: bool = False):

# 1. 准备数据

items_data = [self._prepare_item_data(data[i]) for i in range(len(data))]

# 2. 使用进程池并行计算

with ProcessPool(max_workers=8) as pool:

futures = [pool.schedule(compute_func, args=(item,), timeout=50)

for item in items_data]

# 处理结果，处理超时异常

# 3. 组装奖励张量

reward_tensor[idx, valid_response_length - 1] = score

# 4. 返回结果

return reward_tensor # 或 dict

```

  

#### 配置参数

```python

# 超长缓冲区配置

overlong_buffer_cfg = {

"enable": True, # 是否启用

"len": 1024, # 缓冲区长度

"penalty_factor": 1.0, # 惩罚系数

"log": True # 是否记录日志

}

max_resp_len = 8192 # 最大响应长度

```

  

---

  

### 4. 分数配置 (ScoringConfig)

  

**文件**: `verl/utils/reward_score/reward_config.py`

  

```python

@dataclass

class ScoringConfig:

correct_score: float = 1.0 # 正确答案分数

incorrect_score: float = 0.0 # 错误答案分数

format_error_score: float = 0.0 # 格式错误分数

wo_bos_think: float = 0.0 # 缺少 <think> 标签

wo_eos_think: float = 0.0 # 缺少 </think> 标签

```

  

---

  

## 🎯 评分函数详解

  

### 1. 统一入口

  

**文件**: `verl/utils/reward_score/__init__.py`

  

#### default_compute_score

根据 `data_source` 路由到不同的评分函数:

  

```python

def default_compute_score(data_source, solution_str, ground_truth, ...):

if data_source == "openai/gsm8k":

return gsm8k.compute_score(solution_str, ground_truth)

elif data_source in ["lighteval/MATH", "DigitalLearningGmbH/MATH-lighteval"]:

return math_reward.compute_score(solution_str, ground_truth)

elif data_source in ["codecontests", "apps", "codeforces", "taco"]:

return code_r1_compute.compute_score(solution_str, ground_truth)

# ... 更多数据源

```

  

#### dapo_wi_rllm_compute_score

DAPO 专用评分入口，支持 think 标签验证:

  

```python

def dapo_wi_rllm_compute_score(data_source, solution_str, ground_truth, ...):

# 1. 格式检查

if "<think>" in solution_str and "</think>" not in solution_str:

return 0.0 # 格式不遵循

if solution_str.count("<think>") > 1:

return 0.0 # 格式不遵循

# 2. 根据 data_source 路由

if data_source.startswith("MATH##") or data_source.startswith("aime"):

return math_verify.compute_score(solution_str, ground_truth)

elif data_source == "coder1":

return code_r1_compute.compute_score(solution_str, ground_truth)

# ... 更多数据源

```

  

---

  

### 2. 数学任务评分

  

#### 2.1 math_reward.py (基础 MATH)

  

**核心逻辑**: 提取 `\boxed{}` 中的答案进行匹配

  

```python

def compute_score(solution_str, ground_truth) -> float:

# 1. 提取最后一个 \boxed{...}

string_in_last_boxed = last_boxed_only_string(solution_str)

# 2. 移除 \boxed{} 包装

answer = remove_boxed(string_in_last_boxed)

# 3. 标准化比较

if is_equiv(answer, ground_truth):

return 1.0

return 0.0

```

  

**标准化流程** (`strip_string`):

1. 移除换行符、反斜杠空格

2. 替换 `tfrac`/`dfrac` 为 `frac`

3. 移除 `\left`, `\right`, `^{\circ}`

4. 处理 `\sqrt` 简写形式

5. 分数规范化 (e.g., `\frac12` → `\frac{1}{2}`)

  

#### 2.2 math_dapo.py (DAPO 数学评分)

  

**增强功能**:

- 支持 `math-verify` 库进行语义验证

- 支持长 CoT (Chain-of-Thought) 格式验证

- 支持严格框选验证

  

```python

def compute_score(solution_str, ground_truth,

strict_box_verify=False, # 严格框选验证

is_longcot=False, # 长CoT模式

is_use_math_verify=False): # 使用math-verify

if is_use_math_verify:

return math_verify_from_sky(solution_str, ground_truth)

else:

correct, pred = verify(solution_str, ground_truth, strict_box_verify)

return 1.0 if correct else 0.0

```

  

**Math-Verify 流程**:

```python

def math_verify_from_sky(solution_str, ground_truth):

# 1. 解析答案

math_verify_parsed = parse(solution_str, parsing_timeout=5)

# 2. 快速字符串匹配

if math_verify_parsed[1] in ground_truth:

return 1.0

# 3. 语义验证

for gt in ground_truth:

if m_verify(parse(f"\\boxed{{{gt}}}"), math_verify_parsed):

return 1.0

return 0.0

```

  

#### 2.3 gsm8k.py

  

**特点**: 提取 `#### ` 后的数字作为答案

  

```python

def extract_solution(solution_str, method="strict"):

if method == "strict":

# 严格模式: 必须包含 #### 前缀

solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)

elif method == "flexible":

# 宽松模式: 提取最后一个数字

answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)

```

  

---

  

### 3. 代码任务评分

  

#### 3.1 code_r1_compute.py (基础代码评分)

  

**核心逻辑**:

```python

def compute_score(solution, ground_truth, is_longcot=False):

# 1. 长CoT格式检查

if is_longcot and "</think>" not in solution:

return scoring_config.wo_eos_think

# 2. 提取代码

solution_code = extract_code(solution) # 从 ```python ... ``` 提取

# 3. 执行测试

if "functional" in ground_truth:

# 函数式测试

return run_functional_tests(solution_code, test_cases)

elif "inputs" in ground_truth:

# 标准输入输出测试

return run_stdio_tests(solution_code, inputs, outputs)

```

  

#### 3.2 rllm_code_reward.py (多数据集代码评分)

  

**支持的数据集**:

| 数据集 | 测试方式 |

|--------|---------|

| `taco`, `apps`, `code_contests` | `taco_run_test` |

| `codeforces` | `codeforces_run_test` |

| `livecodebench` | `lcb_run_test` |

| `leetcode` | `lc_code_exec` |

| `humanevalplus` | `humanevalplus_run_test` |

| `ifeval` | 指令遵循测试 |

| `primeintellect` | PrimeIntellect格式 |

| `kodcode` | Kodcode格式 |

  

**并发测试框架**:

```python

def check_correctness(tests, code, test_fn, timeout_per_test=7, max_tests=32):

# 1. 限制测试用例数量

if total_tests > max_tests:

selected_indices = sorted(range(total_tests),

key=lambda i: len(tests[i]['input']))[:max_tests]

# 2. 多进程执行

process = multiprocessing.Process(target=evaluate_code, ...)

process.start()

process.join(timeout=...)

if process.is_alive():

process.kill()

return all(test_results)

```

  

---

  

### 4. 数据类型定义

  

**文件**: `verl/utils/reward_score/reward_types.py`

  

```python

class RewardType(Enum):

MATH = 'MATH'

CODE = 'CODE'

UNK = 'UNK'

  

@dataclass

class RewardInput:

problem: str # 原始问题

problem_type: RewardType

data_source: str # 数据源标识

model_response: str # 模型响应

metadata: dict # 额外信息 (ground_truth, tests等)

  

@dataclass

class RewardOutput:

reward: float

is_correct: bool

  

class RewardFn(ABC):

def __init__(self, config: RewardConfig):

self.config = config

def __call__(self, input: RewardInput) -> RewardOutput:

raise NotImplementedError

```

  

---

  

## 📊 Data Source 路由表

  

| data_source | 评分模块 | 说明 |

|-------------|---------|------|

| `openai/gsm8k` | gsm8k | GSM8K 数学数据集 |

| `lighteval/MATH` | math_reward | MATH 数据集 |

| `math_dapo` | math_dapo | DAPO 数学评分 |

| `math_dapo_math_verify` | math_dapo + math-verify | 使用 math-verify |

| `aime2024`, `aime2025` | math_verify | AIME 竞赛题 |

| `coder1` | code_r1_compute | Code-R1 代码 |

| `coder1_longcot` | code_r1_compute | Code-R1 长CoT |

| `livecodebench` | rllm_code_reward | LiveCodeBench |

| `humanevalplus` | rllm_code_reward | HumanEval+ |

| `apps`, `taco`, `code_contests` | rllm_code_reward | 代码竞赛数据集 |

| `searchR1_nq`, `searchR1_triviaqa` | search_r1_like_qa_em | 搜索问答 |

| `longbench_pro` | long_bench_pro | 长文本基准 |

| `retrieval_calculate` | retrieval_calculate | 检索计算 |

| `selection` | multi_choices | 多选题 |

| `EM` | EM_judge | 精确匹配 |

| `model_verify`, `model_judge` | genrm_remote | 模型验证 |

  

---

  

## 🔌 使用示例

  

### 1. 配置奖励管理器

  

```python

# 在训练脚本中

reward_model:

reward_manager: dapo # 使用 DAPO 奖励管理器

enable_reward_workers: false # 不使用独立奖励 worker

reward_kwargs:

max_resp_len: 8192 # 最大响应长度

  

# 超长惩罚配置 (可选)

reward_model:

reward_kwargs:

overlong_buffer_cfg:

enable: true

len: 1024

penalty_factor: 1.0

```

  

### 2. 数据格式

  

```json

{

"prompt": [

{"role": "system", "content": "你是数学助手..."},

{"role": "user", "content": "计算 1+1="}

],

"ground_truth": "2",

"data_source": "math_dapo"

}

```

  

### 3. 自定义评分函数

  

```python

# 1. 创建评分模块 verl/utils/reward_score/my_task.py

def compute_score(solution_str, ground_truth):

# 自定义评分逻辑

return 1.0 if is_correct else 0.0

  

# 2. 在 __init__.py 中注册

def default_compute_score(data_source, solution_str, ground_truth, ...):

elif data_source == "my_task":

from . import my_task

return my_task.compute_score(solution_str, ground_truth)

  

# 3. 数据中指定 data_source

{"data_source": "my_task", "ground_truth": "..."}

```

  

---

  

## ⚙️ 最佳实践

  

### 1. 超时控制

- DAPO 管理器默认每个任务 50 秒超时

- 代码任务建议设置合理的 `timeout_per_test`

- 复杂验证任务考虑增加超时时间

  

### 2. 并发设置

- `MAX_WORKERS` 默认为 8

- 根据 CPU 核心数调整

- 给 Ray 等进程留足够资源

  

### 3. 测试用例采样

- 代码任务限制 `max_tests=32` 避免过慢

- 按输入长度排序采样，优先短用例

  

### 4. 格式惩罚

- 使用 `is_longcot=True` 时检查 think 标签

- 格式错误可配置惩罚分数

- 建议在 `ScoringConfig` 中统一配置

  

---

  

## 📝 总结

  

```

奖励函数设计要点:

├── 分层架构: Manager → Score Function → Task-specific Logic

├── 注册机制: 通过装饰器注册自定义管理器

├── 路由分发: 根据 data_source 自动选择评分函数

├── 并发处理: ProcessPool + 超时控制

├── 格式验证: 支持长CoT、think标签等格式检查

└── 可扩展性: 易于添加新的数据源和评分逻辑

```

  

**推荐配置**:

- 数学任务: 使用 `dapo` + `math_dapo` / `math_verify`

- 代码任务: 使用 `dapo` + `rllm_code_reward`

- 自定义任务: 继承 `AbstractRewardManager` 或复用 `DAPORewardManager`