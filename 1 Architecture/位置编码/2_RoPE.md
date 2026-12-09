[你还不懂旋转位置编码吗？_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1F1421B7iv/?spm_id_from=333.1245.0.0)

[避开复数推导，我们还可以怎么理解RoPE](https://zhuanlan.zhihu.com/p/863378538)

# 旋转矩阵
右乘旋转矩阵R(α)，等于把原向量`逆时针旋转α`

![](../images/Pasted%20image%2020250517191429.png)

![](../images/Pasted%20image%2020250517193709.png)

## 性质
![](../images/Pasted%20image%2020250517193841.png)

![](../images/Pasted%20image%2020250517193915.png)

# 相对位置编码
![](../images/Pasted%20image%2020250517193959.png)

## 扩展到高维
将Q、K向量的维度两两一组（任意分组）进行旋转。

![](../images/Pasted%20image%2020250517194144.png)
- m：位置，即第几个token
- f：频率
- i：频率子空间的序号，0，1，2...

## 计算
![](../images/Pasted%20image%2020250517194521.png)
