[DeepSeek-v2 MLA 原理讲解_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1BYXRYWEMj/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

Multi-Head Latent Attention 多头潜在注意力机制
# KV Cache的问题
KV Cache减少了推理时的计算量，加快推理速度。
但随着序列越来越长，KV Cachei越来越大，占用大量显存。

为了减少KV Cache带来的显存占用，诞生了各种Attention。
![](images/Pasted%20image%2020250517195632.png)
# MQA、GQA
MQA、GQA通过不同的head共享KV：
- 减少了KV数量，降低了KV Cache显存占用
- 但显著影响了模型的性能
# MLA
既降低显存占用，又不显著影响模型性能。有的，兄弟有的。

![](images/Pasted%20image%2020250517202526.png)
## 压缩KV向量
做法：
- 先压缩token特征向量
- 仅缓存该压缩向量
- 从压缩向量中解压得到KV向量

![](images/Pasted%20image%2020250517200953.png)
- U：up， D：down
## 矩阵融合
**分别将K、V的升维矩阵和WQ、WO进行融合。**

MLA引入了额外计算：
- 原先特征矩阵乘一次就能得到K/V
- MLA先压缩后解压，要乘两次
对矩阵提前进行融合，就可以规避MLA因解压带来的额外计算。

![](images/Pasted%20image%2020250517201358.png)

![](images/Pasted%20image%2020250517201717.png)
## 旋转位置编码
![](images/Pasted%20image%2020250517201828.png)

给Q、K额外增加一些维度表示位置信息。
- 对于Q，为每个头生成额外的特征，通过RoPe生成位置信息，再把位置信息特征拼接到对应注意力头的Q向量。
- 对于K，生成一个所有头共享的特征，通过RoPE转换成一份位置信息，再把位置信息复制到所有头共享位置信息。
	- 这里多头共享的带位置编码的向量也需要被缓存。

![](images/Pasted%20image%2020250517202246.png)
将两部分的值相加，就相当于对拼接了位置信息的完整的Q、K进行点积操作的值。