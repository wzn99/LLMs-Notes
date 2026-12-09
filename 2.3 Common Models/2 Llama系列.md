[大模型修炼之道(三): Llama系列讲解 Llama1，Llama2, Llama3_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1Ds421c7JP/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)
# LLaMA1
LLaMA:Open and Efficient Foundation Language Models
## Open and Efficient
- 完全开源数据
- 媲美GPT3
- 社区研究开源
- 不能商用
## 数据>参数量
在同样训练计算花费下，更大的模型Loss下降更快，且收敛值较低，性能较好。
但Llama认为推理花费比训练花费重要，因此Llama系列一直认为增加训练数据比扩大模型参数更有效。
## 模型架构修改
Transformer Decoder架构，做了以下修改：
1. 和GPT3一样将Normalization从每个子层的输出位置移动到了输入位置。
2. 将Layer Norm改为RMS Norm。
	- ![](../2.1%20Architecture/images/Pasted%20image%2020250527201548.png)
3. 采用旋转位置编码ROPE。
4. 采用SwiGLU激活函数。
	- ![](../2.1%20Architecture/images/Pasted%20image%2020250527201702.png)
	- 比起ReLU，在0值附近更光滑

![](../2.1%20Architecture/images/Pasted%20image%2020250527205226.png)
# Llama2
- More Open，可以商用
- 加大数据量
	- 贯彻 增加训练数据比扩大模型参数更有效 的观念
	- 增强40%，达到2T token
- 通过微调训练了Chat Model，对标ChatGPT
## 训练流程
![](../2.1%20Architecture/images/Pasted%20image%2020250527202501.png)
## 结果
2T token的训练后，仍然还有增长空间，数据量还可以更大。
![](../2.1%20Architecture/images/Pasted%20image%2020250527203515.png)
## 模型架构修改
- 70B版本采用GQA [[../2.1 Architecture/MQA、GQA、MLA|MQA、GQA、MLA]]
- FFN模块矩阵维度扩充，增强泛化能力，整体参数量增加
# Llama3
- 目标：最好的开源模型，可以与最好的商业大模型媲美。
- 微调后的模型改叫Llama3-Instruct，而非沿用Llama2-Chat，LLM不光能用在聊天了，而是可以完全指令跟随，在智能应用里完成各种任务。
## 模型架构修改
- 字典从3万2000个Token扩充4倍，达到了12万8千。提高推理效率。原来一个中文被编码为多个token，现在只需要一个token。
- 所有模型，包括8B模型也用GQA。
- 序列长度从4096到了8192。
## 训练数据
- 15T的训练Token，全部来自 公开数据。是Llama2的7 倍大小。代码数据多了4倍。5%高质量非英语数据，涵盖30多种语言。
- 对数据进行了清洗过滤，Llama2生成训练数据来帮助训练文本质量分类器。
- 微调阶段除了开源数据集，还人工标注了1000万样本。 
## 训练技能
![](../2.1%20Architecture/images/Pasted%20image%2020250527204214.png)
