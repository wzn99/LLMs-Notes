为了最大化资源，随时算这两个东西：
- Memory (GB)
- Compute (FLOPs)
 
# Memory
Tensors! 存储万物（参数、梯度、优化器状态、数据和激活值）的 basic building block，实际表示为一个多维的矩阵。又因为这些数据存储为浮点数，所以这里讲了各种浮点数格式。
1. float32。又称单精度，默认设置。每个数据用 32 个 bit 存储，也就是 4 个 byte
2. float16。又称半精度，存储的 memory 更少，但是 dynamic range 太低，如果用 16 位表示 1e-8，结果为 0（下溢），使用该精度会导致模型的训练不稳定
3. bfloat16。和 float16 一样的 memory，和 float32 一样的 dynamic range。虽然 resolution 更低，但在深度学习中并不重要
4. fp8。H100s 支持两种 FP8: E4M3 和 E5M2
![](../../../images/Pasted%20image%2020251006152019.png)

目前很多工作在做混合精度训练，比如：bfloat16, fp8 用作前向传播，在计算梯度和模型参数的时候用 float32 存储，结合两者的优点。甚至 NVIDIA's Transformer⁺ Engine 在线性模型中能够支持 FP8。

# Compute
讲了如何把 tensor 从 CPU 转移到 GPU，关于 tensor 的一些常规运算，主要是矩阵乘法等。
注意：
- 为了精细控制计算，应该在各处计算时检查 tensor 所在的设备
- 从 tensor 变换而来的是 view，不是新tensor，它们只是对相同内存空间的不同看法，如转置
- 不可以为非内存连续的张量创建视图，因此.view 前先做.continuous
- 如果原张量不连续，continuous/reshape 操作会创建副本
- element-wise 操作都会创建新的 tensor，因为需要找个其他地方保存新值，如x.sqrt()
- triu 可以用来创建 causal attention mask
- 可以使用 einops，维度操作不需要自己设计过程，并且可读性更好
- 为了保险起见，可以在随机时设定种子，便于debug

首先澄清一个基本概念：FLOP/s 是每秒的（floating-point operations），用来评估硬件的运算速度。那其中训练 GPT-3 花费了 3.14e23 FLOPs，训练 GPT-4 推测花费了近 2e25 FLOPs。

通过一个最简单的线性模型作为计算示例：假设我们有 n 个神经元，每个神经元有 d 维，线性模型将 d 维向量映射为 k 个输出（可以把 n 看作数据，(D K)为模型参数）。那实际的总 flops = 2 * b * d * k（2 表示 d 次乘法和 d 次加法相加）。假设数据以 float32 的格式存储，那么计算这样的矩阵乘法一块 H100 就可以在 0.16 秒完成。那对于反向传播来说，每个矩阵的参数都要计算梯度更新一次，所以多一次矩阵乘法，每一层的输入（activation）也要被回传梯度，再加一次矩阵乘法，所以总结如下：

总共需要计算的 FLOPs (data points) (parameters) = 前向传播 (2) + 反向传播 (4) = 6 * b * d * k。
# Model
比较基础，为了完整性而讲的。包括怎么定义模型、怎么自定义优化器、怎么加载数据（对于大规模数据，先用memmap预加载到文件中，而不是一次都放入内存）、怎么训练，基本在李沐的 pytorch 课程学过了。