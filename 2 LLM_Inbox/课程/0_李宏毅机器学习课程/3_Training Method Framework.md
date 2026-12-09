# 通用优化指南

![](images/Pasted%20image%2020250402225956.png)

- 先训一个小一些浅一些的模型，因为小模型较少出现optimization失败的问题，掌握小模型在training data和test data分别可以得到的loss大小。
    
- 然后尝试训练更深的模型，
    
    - 如果在training data上的loss失败，说明是optimization问题。
        
    - 如果training data上的loss变小了，test data上的loss却没有，说明overfitting，解决方法：
        
        - 扩大数据集规模。
            
        - 数据增强。根据对问题的理解，例如把图片左右翻转、放大后的结果添加到数据集中。
            
        - 限制参数规模。使用更少参数的模型，可以共用一些参数。
            
        - 正则化。
	        - 正则化策略：[[../统计学习方法/第1章 监督学习|第1章 监督学习]]。
            
        - Cross Validation交叉验证。但如果做太多次，还是会overfitting到这一整体data上。
            

# 优化模型结构

如果模型结构不合理，即存在**model bias**，那么整个Function Set都不会有符合要求的model。

例如把y=b+wx1改为y=b+∑1-7 wjxj，往往来自于对具体问题的理解 domain knowledge。

![](images/Pasted%20image%2020250402230254.png)

![](images/Pasted%20image%2020250402230307.png)

![](images/Pasted%20image%2020250402230319.png)

![](images/Pasted%20image%2020250402230327.png)

除了input/output layer，中间的每一层neuron是一个hidden layer，有很多layer就叫做deep learning/neural network。

## 数值稳定性
当数值过大或者过小时会导致数值问题。
常发生在深度模型中，因为其会对n个数累乘。    
### 例子：MLP
![](images/Pasted%20image%2020250402230341.png)

![](images/Pasted%20image%2020250402230442.png)

![](images/Pasted%20image%2020250402230454.png)


### 梯度消失
![](images/Pasted%20image%2020250402230525.png)

![](images/Pasted%20image%2020250402230537.png)

## activation function 激活函数
### 激活函数的作用
激活函数（Activation Function）是神经网络中的核心组件之一。通过非线性映射，决定神经元是否被激活并传递信息，使神经网络能够学习复杂的数据模式。

1. **引入非线性** 如果没有激活函数，神经网络无论多深都等价于单层线性模型（叠加的线性变换仍为线性）。激活函数打破了线性限制，使模型可以拟合曲线、分类边界等复杂关系。
2. **控制输出范围** 不同激活函数将输出限制在特定范围（如Sigmoid输出`[0,1]`，Tanh输出`[1,1]`），这对稳定训练和适配任务（如概率输出）至关重要。
3. **梯度传播调节** 激活函数的导数决定了反向传播中梯度的强度，影响参数更新的稳定性（如ReLU的梯度在正区间为1，缓解梯度消失）。
### 常见的激活函数
1. rectified linear unit ReLU。对比sigmoid，缓解了梯度消失问题，加速收敛。
    1. 2ReLU＝1 hard sigmoid≈1 soft sigmoid
2. Sigmoid
3. Softmax
# Xavier参数初始化
## 作用1：打破对称性
在一个对称的网络中，如果把参数都初始为相同值，在训练过程中参数可能一直保持一致。
这样的迭代永远不会打破对称性，我们可能永远也无法实现网络的表达能力。 隐藏层的行为就好像只有一个单元。
小批量随机梯度下降不会打破这种对称性，暂退法正则化可以。
解决方法之一是使用Xavier初始化。
## 作用2：解决梯度不稳定性
因为深度神经网络的训练依赖于稳定的梯度流，如果梯度的方差发生剧烈变化，可能导致训练困难或模型收敛变慢，所以Xavier的目标是让参数和梯度方差保持不变。
- 保持参数方差不变：不让参数分布到极端值，导致梯度消失。
- 保持梯度方差不变：保持梯度稳定性，实现参数的稳定更新。
## 方法
假设没有引入非线性（实践说明Xavier在引入非线性的网络中表现也很好），
可以推导出，如果要保持`各层输出的方差`和`各层梯度的方差`不变，需要各层的参数满足：

![](images/Pasted%20image%2020250519161938.png)

但二者无法同时满足，于是取均值，即Xavier初始化：

![](images/Pasted%20image%2020250519161931.png)

# 优化模型参数：gradient desent 梯度下降

![](images/Pasted%20image%2020250402230554.png)

![](images/Pasted%20image%2020250402230600.png)

## 批处理

![](images/Pasted%20image%2020250402230612.png)

- batch：每次取几笔data来更新参数，处理一个 Batch 通常会更新模型的所有可训练参数
    
    - batch size批大小是一个hyperparameter，激活几次也是
        
- epoch：每更新一次参数就是一个epoch
    
- checkpoint：存档点
    

## backpropagation 反向传播

### introduce

backpropagation是一种计算高效gradient desent的方法

![](images/Pasted%20image%2020250402230637.png)

数学依据：链式求导法则

![](images/Pasted%20image%2020250402230645.png)

![](images/Pasted%20image%2020250402230656.png)

按照chain rule拆分梯度：

![](images/Pasted%20image%2020250402230702.png)

### Forward pass 前传

![](images/Pasted%20image%2020250402230712.png)

![](images/Pasted%20image%2020250402230718.png)

### Backward pass 后传

![](images/Pasted%20image%2020250402230724.png)

由此，达成递归，结果可求。

basecase：

![](images/Pasted%20image%2020250402230734.png)

优化计算：先计算最靠近output layer的backward pass，则可以逐层直接反向计算出各层的back pass。

该过程可以视为一个输入输出反转的神经网络：

![](images/Pasted%20image%2020250402230742.png)

### Summary

![](images/Pasted%20image%2020250402230751.png)