# GPT1
Transformer decoder-only12层，具体细节跟transformer一样，但是：
- 位置编码是可训练的。
- 只用了mask multi-head attention。
	- 原transformer的decoder1包含2个attention:cross-attention(k,v来自encoder,q来自decoder),mask multi-head attention。
# GPT2
- 架构：改用pre-norm
- 训练数据：从Reddit中爬取出的800万个优质文档，共40G
# GPT3
- 架构：Sparse Attention：每个token只与其他token的一个子集计算Attention，复杂度由n2变为nlogn。
- 数据：CommonCrawl为主 ![](images/Pasted%20image%2020250724001858.png)