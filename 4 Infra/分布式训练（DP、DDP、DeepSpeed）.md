https://www.bilibili.com/video/BV1LM4m127wn/?spm_id_from=333.1245.top_right_bar_window_history.content.click

模型分布式训练有多种方式：
- 数据并行（应用最广，本篇讨论对象）
	- 模型副本相同，数据不同
	- 简单易实现，适用于大多数训练任务
- 模型并行
	- 模型结构按层或模块切分
	- 可训练比单卡显存大的模型
		- DeepSpeed ZeRo-3也可以
	- GPU 间通信频繁（尤其是在层之间切分）
	- 编程复杂度高，不容易调试
- 张量并行
	- 把模型内部的张量按维度切分到多张卡上
		- eg：一个权重矩阵被水平或垂直拆分，每张卡只负责一部分乘法
	- 模型切得更细，进一步提升并行度。
	- 通信和同步更加细粒度，对通信效率要求更高。
	- 实现难度比数据并行高。

# Data Parallel （DP）
PyTorch 最早的 数据并行 分布式训练 框架。

流程：
1. 从硬盘读取数据
2. 通过一个CPU进程将数据分成多份，每个GPU（分属不同线程）一份
3. 各GPU独立进行前向传播、后向传播，计算出自己的梯度
4. 其他GPU都将梯度传递到GPU0
5. GPU0用全局平均梯度更新自己的网络参数
6. GPU0将更新后的参数广播到其他GPU上

关键任务是减少多卡之间的通信量，这可能占一半训练时间。

DP通信量分析：
![](../2%20Training/images/Pasted%20image%2020250519220452.png)

DP的缺点：
- 单进程，多线程，PythonGlL只能利用一个CPU核。
	- ![](../2%20Training/images/Pasted%20image%2020250519222250.png)
- GPU0负责收集梯度，更新参数，同步参数。显存、通信、计算压力大。

# Distributed Data Parallel （ DDP）
## Ring-AllReduce
**一种环状的通信方式**
### 阶段1：Scatter-Reduce
分发节点的值，然后收集所有节点的值并进行计算。

![](../2%20Training/images/Pasted%20image%2020250519221426.png)
![](../2%20Training/images/Pasted%20image%2020250519221448.png)
结果：
![](../2%20Training/images/Pasted%20image%2020250519221500.png)
### AllGather
将总和同步到其他节点。
![](../2%20Training/images/Pasted%20image%2020250519221806.png)
![](../2%20Training/images/Pasted%20image%2020250519221928.png)

好处：每个GPU负载相同，并且同时进行发送和接收，可以最大限度利用每个显卡的上行（output）和下行（input）带宽。

## DDP
![](../2%20Training/images/Pasted%20image%2020250519222507.png)

1. 多进程，每个GPU的输入数据不同，计算出的梯度也不同。
2. 通过Ring-AllReduce同步梯度，用各自的优化器更新各自的神经网络。  

DDP通信量分析：
![](../2%20Training/images/Pasted%20image%2020250519223827.png)
注：参数量即需要同步的梯度值的数量。

缺点：每个GPU都要存储完整的优化器，而这是占用显存的最大部分（[[训练显存占用计算]]）。
## DDP实现细节
![](../2%20Training/images/Pasted%20image%2020250519223528.png)

- 反向排列参数（输出层最前），因为后面层的梯度先算出来。可以在计算前面层参数的同时，开始传播后层梯度。
- 分桶传播，收集满一个桶再传播，因为每算出一个就传播同步的开销太大。
- 桶里存放是各参数对应的监听器，用于让DDP框架知道哪个参数的梯度计算好了。

# DeepSpeed ZeRO
[[训练显存占用计算]]
ZeRO：Zero Redundancy Optimizer
## DeepSpeedZeRO-1
让每个GPU存储一部分优化器状态，整个系统只有一份完整的优化器状态，消除冗余。

DDP：每个GPU存储完整的优化器
![](../2%20Training/images/Pasted%20image%2020250519224425.png)

ZeRO：每个GPU存储网络中某几层对应的优化器参数
![](../2%20Training/images/Pasted%20image%2020250519225407.png)
流程：
1. 每个GPU计算出每一层参数的梯度
2. 其他GPU 把 自己计算的梯度 发送给 负责更新 该层参数的优化器参数所在的GPU 
	1. 同时GPU再继续计算其他层的梯度
3. 每个GPU计算自己负责参数的梯度均值，然后：
	1. 将梯度转化为FP32进行缩放
	2. 更新自己优化器里的一阶和二阶动量
	3. 优化器更新自己的FP32参数
	4. 更新各自优化器对应的FP16网络参数
	5. 把各自更新后的F16网络参数广播给其他GPU
 
 通信量分析：
 一块的量为 $\psi/N$，每个GPU负责 1 块，
- 收集阶段：需要发送不属于自己的其他 N-1 块（用于更新的梯度），需要接收 N-1 个其他GPU发来的块（自己负责部分的其他梯度）。
- 广播阶段：把自己负责的块（更新后的参数）发送给其他 N-1 块，接受 N-1 个其他GPU发来的块（其他部分的更新后参数）。
![](../2%20Training/images/Pasted%20image%2020250519225900.png)

大大减少了显存占用，通讯量却不变，
因为每个GPU只把自己算出的梯度发给唯一的负责人，而不是广播，该部分节省了通讯量，但更新参数的广播增加了通讯量，最终总体通讯量不变。
## DeepSpeed ZeRO-2
 把FP16的梯度也按GPU划分。
 因为每个GPU只负责更新一部分参数，那么只保存这些参数梯度即可，其他梯度没有必要保存。
 其他GPU计算出梯度后直接发送给负责人，其他GPU立即释放该梯度。
![](../2%20Training/images/Pasted%20image%2020250519232453.png)
## DeepSpeed ZeRO-3
 把FP16的参数也按GPU划分。大量节省显存，可以突破单卡显存限制，训练远超单卡显存容量的模型。
 前向传播遇到自己没有的参数时，依靠其他GPU进行广播，用完后立即丢弃。

与模型并行的对比：
- ZeRO-3是状态切分，切分的是参数
- 模型并行是结构切分，切分的是层、张量等模型结构

通讯量分析：
增加了后向传播时的参数广播。
![](../2%20Training/images/Pasted%20image%2020250519233101.png)
## 显存节省分析
![](../2%20Training/images/Pasted%20image%2020250519232827.png)
OS：Optimizer States
g：gradients
p：parameters
K：优化器状态的内存乘数，Adam 中通常为 12
## Zero版本选择
实际应用中多采用zero2，因为它没有增加通讯量，但大大减少了显存占用。