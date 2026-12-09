---
来源: Qwen3-Max
---

分析大语言模型（Large Language Model, LLM）输出的多样性是评估其生成能力、创造力和鲁棒性的重要方面。多样性过高可能导致内容不一致或偏离主题，过低则可能显得重复、模板化。以下是分析LLM输出多样性的常用方法和指标：

---

### 一、基于文本统计的多样性指标

#### 1\. n-gram 多样性（n-gram Diversity）

- **定义** ：计算生成文本中不同 n-gram（如 unigram、bigram、trigram）的数量占总 n-gram 数量的比例。
- **公式** （以 unigram 为例）：

  $$
  \text{Distinct-1} = \frac{\text{Unique unigrams}}{\text{Total unigrams}}
  $$

	类似地有 Distinct-2（bigram）、Distinct-3 等。
- **优点** ：简单、直观。
- **缺点** ：对长度敏感（长文本天然有更高 distinct 值），不能反映语义多样性。

#### 2\. Self-BLEU / Self-ROUGE

- **定义** ：计算一组生成文本中每条文本与其他文本之间的 BLEU 或 ROUGE 分数，然后取平均。分数越低，多样性越高。
- **用途** ：衡量生成结果之间的重复程度。
- **注意** ：Self-BLEU 低 → 多样性高。

#### 3\. Entropy-based Metrics（基于熵的指标）

- **Token-level entropy** ：对每个位置的 token 概率分布计算熵，再平均。

$$
H = -\sum_{t} p(t) \log p(t)
$$

- 可用于 beam search 或 sampling 过程中分析模型的不确定性。

---

### 二、基于嵌入（Embedding）的语义多样性

#### 1\. Embedding-based Diversity（如 BERTScore Diversity）

- 使用预训练模型（如 BERT、Sentence-BERT）将每条生成文本映射为向量。
- 计算向量之间的平均成对余弦距离（或相似度）：

  $$
  \text{Diversity} = 1 - \frac{1}{N(N-1)} \sum_{i \neq j} \text{cosine\_sim}(e_i, e_j)
  $$

- **优点** ：捕捉语义层面的差异，而非表面词汇。
- **缺点** ：依赖嵌入质量，计算成本较高。

#### 2\. PCA / t-SNE 可视化

- 将生成文本的嵌入降维可视化，观察聚类程度：越分散，多样性越高。

---

### 三、任务特定的多样性评估

#### 1\. 对话系统

- **Response Variety** ：在相同上下文下多次采样，看回复是否多样。
- **人工评估** ：让标注者对“多样性”“新颖性”打分（如 1–5 分）。

#### 2\. 故事生成 / 创意写作

- 检查生成内容是否包含不同的情节、角色、结局。
- 可结合主题模型（如 LDA）分析主题分布的广度。

#### 3\. 代码生成

- 多样性体现在算法思路、变量命名、控制结构等，可用 AST（抽象语法树）距离衡量。

---

### 四、控制多样性的生成策略对比

通过改变解码策略，观察多样性变化：

| 解码策略 | 多样性 | 一致性 |
| --- | --- | --- |
| Greedy Search | 低 | 高 |
| Beam Search | 低 | 高 |
| Top-k Sampling | 中 | 中 |
| Nucleus (Top-p) | 可调 | 可调 |
| Temperature ↑ | ↑ | ↓ |

可通过固定 prompt，多次采样不同策略的输出，比较上述指标。

---

### 五、综合

1. **不要只看单一指标** ：结合 Distinct-n、Self-BLEU、嵌入多样性等多角度分析。
2. **控制长度偏差** ：对不同长度的文本进行归一化处理（如 per-token distinct）。
3. **结合人工评估** ：自动指标有时与人类感知不一致，尤其在创意任务中。
4. **考虑任务目标** ：问答任务需要一致性，而头脑风暴任务需要高多样性。

