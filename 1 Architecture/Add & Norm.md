# 示意图
residual connection + post-norm/pre-norm 示意图：
![](images/c4948f7abe9d6044acecf10bd97d8de4.jpg)

# Norm公式
## LayerNorm/BatchNorm

$$
y = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \times \gamma + \beta
$$

- LayerNorm：在一个token内，对embedding的不同维度一起做norm。
- BatchNorm：对每个seq中的相同位置的token的embedding的相同维度来一起做embedding。
## RMSNorm

$$
y = \frac{x}{\sqrt{\frac{1}{H}\sum x^2 + \epsilon}} \times \gamma
$$

# Nomalization的作用 
归一化能将每一层的输入拉回到一个标准分布（比如零均值单位方差），使得：
- 梯度更稳定，避免梯度爆炸或消失，优化器更新更平滑、更快收敛
	- 每个特征的取值、对梯度的影响不同，太大的差异，又实用同样的学习率，容易使某个特征产生的梯度过大或过小
- 不影响模型的表达能力：对参数空间进行了可逆的线性变换，不改变数据的本质关系，模型可以通过调整权重代偿这种变换
- 激活函数工作在“有效区间”（例如 ReLU、tanh）
# 为什么要用 pre-norm ？
使训练更稳定：
1. 早点移除异常值，就早点移除异常梯度，根据 chain rule，可以减少反向传播中的异常梯度
2. 残差连接在深层网络中提供梯度回传的直接通路
	1. post-norm： norm 位于加法的和后面，在模块之间，可能会破坏该结构
	2. pre-norm：norm 位于加法的另一个加数，不影响恒等变换这个加数

# 为什么要做残差连接？
1. 防止信息丢失：深层网络中，早期层的信息容易丢失。残差丢失直接将输入传递到输出，确保每一层都可以保存原始信息。
2. 防止梯度消失：深层网络中，反向传播的梯度容易因为多层非线性变换而消失，残差连接提供了梯度回传的直接通路。
3. 增强表达能力：模型可以选择，是进行复杂变换，还是退化成恒等变换，提高泛化能力。

# 为什么RMSNorm优于LayerNorm？
1. RMSNorm 结构更简单，更容易和其他算子 **fuse** （比如和 matmul、residual add 融合）。kernel 启动次数更少，launch latency 更小。减少 GPU memory round-trip 。
2. 参数更少，减少 checkpoint / activation 内存占用。
3. 对参数影响较小，防止过度平滑，
	1. 特征信息保留更佳，提高模型表达能力。
	2. 梯度回传更加稳定，训练更快收敛。
## 计算量与内存带宽开销分析
LayerNorm问题：
 1. LayerNorm运算量占比并不大，它是O(n)级别的加减乘除运算，比起Attention和FFN的O(n2)，计算开销较少。
2. 但Wall Time高，因为这类算子是典型的 memory-bound kernel：Norm不能就地在寄存器或 cache 中一次性完成，需要大量读写操作。
	1. 先把整个向量读进来计算均值
	2. 再读一遍（或者缓存中取）计算方差
	3. 再读一次进行归一化和缩放
中间没法很好地 fusion，比如 μ/σ²在 GPU 上单独 kernel计算（在 GPU 上执行的一个计算函数），就会多次 kernel launch（**把这个 kernel 从 CPU 端调度到 GPU 执行** 的动作） + 内存 round-trip（计算过程中 **数据在 GPU 不同内存区域之间（或 GPU↔CPU）来回拷贝** 的过程）。

# 为什么LayNorm优于BatchNorm？
1. 更适合处理变长序列数据，使Norm的影响更加稳定，从而稳定模型的效果。
	- Transformer中各seq的token不同，而CNN的各图片的长宽相同。
2. BatchNorm各seq的语义互相混合，而LayerNorm使seq内的token交互，更符合NLP场景（Transformer）。
	- CV场景，关注的不是的整体语义，而是不同样本的相似特征，以此来区分图片，因此BatchNorm更加合适。同一通道（如“边缘检测器”）在不同图像位置或不同图像中应具有相似的分布。BatchNorm 利用这种**跨样本的一致性**来标准化，有助于特征对齐。
	- NLP场景，每个token的语义高度上下文相关，而不是和其他seq同位置的token相关。




