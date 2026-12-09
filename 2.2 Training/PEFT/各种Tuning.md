# Prompt Tuning
prompt tuning其实是一个比较范围比较广的概念，通过**调整prompt模板**来实现对模型的微调。不同的任务可以定义自己的Prompt,然后拼接到数据上作为输入，但**只在输入层加入prompt tokens**,并且**不需要加入到后续的模型层MLP中进行调整**来解决难训练的问题。**固定整个预训练模型参数**，**只允许将每个下游任务的额外k个可更新的tokns**前置到输入文本中，也没有使用额外的编码层或任务特定的输出层。

Model Tuning VS Prompt Tuning：
- Model Tuning:需要为每个下游任务都搞一个预训练模型，并且推理必须在单独的batch中进行；
- Prompt Tuning:只需要为每个任务存储一个小的特定任务的prompt,并能够使用原始预训练模型进行混合任务推理。

分类：
![](../images/Pasted%20image%2020250725024050.png)

# P-Tuning
对于每个下游任务：
通过LLM反向传播训练一个Prompt Encoder（MLP+LSTM架构，用于学习Embedding的最佳组合方式）和一组virtual token，把virtual token输入Prompt Encoder，
把 Prompt Encoder的输出 和 输入token拼接 给 LLM。
## 主要改进
- **考虑伪标记间的相互依赖关系：**  
    在传统的离散提示中，像“首都”和“英国”这样的词是独立的。P-tuning 认为这些提示词之间应该存在关联（例如，“英国”的“首都”是“伦敦”）。为了捕捉这种关联，它引入了一个 **Prompt Encoder**（提示编码器），通常采用RNN（循环神经网络）或LSTM（长短期记忆网络）来实现，来学习这些虚拟标记之间的关系。
- **指定上下文：**  
    如果模板中的提示完全是随机初始化的伪标记，模型在训练时很难朝着正确的方向优化。因此，P-tuning 会选择一些与当前句子语义相关的词（例如图中提到的 "capital", "Britain"）作为这些伪标记的初始化，为模型提供一个更好的起点。
- **重参数化 (Reparameterization)：**  
    这是一个关键的技术点。P-tuning 通过 Prompt Encoder 学习到了最优的虚拟标记表示。一旦训练完成，这些新学习到的、最优的表示（embeddings）会直接覆盖掉模型嵌入层（embedding table）中对应的部分。这意味着 **Prompt Encoder 只在训练阶段使用**，而在最终的推理（使用）阶段则不再需要，从而使得推理过程和原始的预训练模型一样高效，不会增加额外的计算负担。
- **混合提示 (Hybrid Prompting)：**  
    P-tuning 允许将通过学习得到的连续虚拟提示（Continuous Prompt）与人工设计的离散提示词（Discrete Token）结合起来使用，取长补短。
- **如何选择需要被 MASK 的 token：**  
    在一些任务中，需要模型预测被遮盖（MASK）的词。P-tuning 可以通过 MLP（多层感知机）或者 LSTM 来选择哪些 token 需要被 MASK。
- **需要微调的参数量级：**  
    P-tuning 的一大优势是它需要微调的参数量非常少。它仅仅更新嵌入层（embedding a）中与虚拟标记相关的部分参数，而模型的主体部分保持不变。这使得训练过程非常高效。
**为什么 P-tuning 要先经过 MLP 或者 LSTM 选择 virtual token？**
预训练语言模型（LM）的词嵌入空间通常是高度离散的。如果随机初始化虚拟标记（virtual token），优化过程很容易陷入局部最优解，找不到真正好的提示。

# Prefix Tuning
Prefix-Tuning是一种针对自注意力机制的微调方法，它通过向输入序列添加一组可训练的前缀（prefix）向量来引导模型的注意力。这些前缀向量与模型的键（keys）和值（values）拼接，形成新的输入表示。Prefix-Tuning的优势在于其灵活性，允许不同的任务使用不同的前缀，且不需要更改原始模型的架构或参数。
	为了防止直接更新Prefi>ⅸ的参数导致训练不稳定和性能下降的情况，在Prefiⅸ层前面加了MLP结构，训练完成后，只保留Prefix的参数。除此之外，通过消融实验证实，只调整embedding层的表现力不够，将导致性能显著下降，因此，在**每层**都加了prompt的参数，改动较大。

对比Prompt Tuning和Prefix Tuning：
- Prompt Tuning: 将可训练的张量添加到输入embedding
- Prefix Tuning: 将可训练张量添加到所有Transformer Block

# P-Tuning V2
![](../images/Pasted%20image%2020250725022915.png)

![](../images/Pasted%20image%2020250725022949.png)

# Adapter Tuning
核心思想：通过**引入一些额外的模块**来适配下游任务。
通过在每一层的transformer layer中加入额外的Adapter的模块来在下游任务微调，特点是微调**训练和推理的时候都额外增加了成本**，因为Adapter是**线性的加入**transformer结构中的。
## LLaMA-adapter
Adapter和Prefiⅸtuningl的问题是结合了随机初始化的张量可能会损害预训练的语义学知识，导致微调不稳定和性能损失，而LLaMA~adapteri通过下面两个改进实现稳定训练：
- 引入零初始化的门控机制。
	- 在训练开始时，这个“音量旋钮”被**强制设置为 0**。这意味着，所有的“适配提示”虽然存在，但它们对模型完全没有影响，模型跑起来和原始的 LLaMA 一模一样。这保证了训练的稳定开局。
- 只修改深层的L个Transformer层。
