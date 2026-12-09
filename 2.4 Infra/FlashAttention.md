[Flash Attention 为什么那么快？原理讲解_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1UT421k7rA/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)
# 作用
- 加快训练速度
- 减少显存占用
- 不改变标准Attention得到的结果
	- 着眼于减少IO量，而非减少计算量，没有改变模型结构
# 原始Attention实现
![](../2.2%20Training/images/Pasted%20image%2020250517202941.png)

中间结果需要保存，因为反向传播时需要它们计算梯度。
# 训练速度的瓶颈
![](../2.2%20Training/images/Pasted%20image%2020250517203607.png)
# FlashAttention：分块运算
![](../2.2%20Training/images/Pasted%20image%2020250517203744.png)
## 矩阵相乘分块运算
将QKV分块后相乘，然后再进行加和。
- 中间没有把QK乘积结果S存入HBM，减少了IO量，节省了时间。
- 而原有做法中 ，SRAM难以保存多个完整的S，因此要用HBM存取。

![](../2.2%20Training/images/Pasted%20image%2020250517203906.png) 
## softmax分块运算
### safe softmax
防止溢出。
![](../2.2%20Training/images/Pasted%20image%2020250517204554.png)

![](../2.2%20Training/images/Pasted%20image%2020250517204725.png)保存m，l，则可以实现softmax的分块计算，而它们对于softmax每行只各占一个数字，存储占用很小。
分块的计算合并增加了计算量 ，但相对于减少的IO时间非常划算。

![](../2.2%20Training/images/Pasted%20image%2020250517205145.png)
# FlashAttention2
思想和FlashAttention1类似，增加了工程上的优化。
![](../2.2%20Training/images/Pasted%20image%2020250517205229.png)
-  FlashAttention2 把大部分操作都转成了“矩阵乘法”，这种计算 GPU 很擅长，尤其是 NVIDIA 的 TensorCore（专门为深度学习优化的硬件）可以更快地处理它们。
- 通过调整计算顺序，让 Q 在外层处理，K/V 在内层循环中使用，这样可以减少对显存的读写次数，从而提升效率。