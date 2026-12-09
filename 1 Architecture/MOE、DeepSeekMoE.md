[DeepSeek-MOE原理讲解_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1uUPieDEK1/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

Mixture of Experts 混合专家模型
# 作用
- 增大Dense模型的参数量，可以在**更少训练花费**的情况下，达到同样的效果。但更关键的问题是大参数Dense模型的推理花费变多了，训练只有一次而推理有无数次。
- 而改用MOE架构，则可以**减少推理花费**。

![](images/Pasted%20image%2020251125182620.png)
# 架构对比
## 传统Dense架构
![](images/Pasted%20image%2020251125182721.png)
## MOE架构
![](images/Pasted%20image%2020251125182733.png)
# MOE的特点
- 相同计算代价下，可以增大网络参数规模，性能更好。
- 基本可以达到相同参数规模的稠密网络性能。
- 相比同等参数规模的稠密网络，计算代价变小。
- 相比同等参数规模的稠密网络，显存占用不变。
- 可能有专家负载不均衡问题，训练难度增大。
# 专家负载均衡
- 训练时对每个token:最少选择2个专家。选择Top1专家和在剩余专家里按概率再选择一个。
- 给每个专家设置token:容量，达到容量后，则跳过处理，输出为全0。通过残差连接后边。
- 设置一个负载均衡的辅助损失。
## 负载均衡损失
![](images/Pasted%20image%2020251125182757.png)

![](images/Pasted%20image%2020251125182829.png)
# DeepSeekMoE
论文：DeepSeekMoE:Towards Ultimate Expert Specialization in
Mixture-of-Experts Language Models
	DeepSeekMoE:迈向让专家更加专精的MOE语言模型

![](images/Pasted%20image%2020251125182845.png)

- 专家更加细分、专精：
	- 每个专家的参数量减少
	- 增加专家数量，增加每次选择的专家数。相当于把内外科拆分为更细致的科室医生
		- 增加了专家组合数
- 设置共享专家，每次都被激活，负责通用处理
	- 相当于把验血科室单独出来共享