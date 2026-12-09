# Application

Transformer用于解决Seq2seq问题。

![](images/Pasted%20image%2020250402232657.png)

其他应用：Chat Bot、Qustion Answer（QA）（例如摘要等任务）

一个Seq2seq模型可以完成很多任务，但针对具体任务客制化模型往往效果更好。

很多问题可以用Seq2seq硬解：

![](images/Pasted%20image%2020250402232714.png)

![](images/Pasted%20image%2020250402232722.png)

# Encoder

[[5.2_Self-Attention]]

![](images/Pasted%20image%2020250402232736.png)

![](images/Pasted%20image%2020250402232744.png)

![](images/Pasted%20image%2020250402232752.png)

# Decoder

[[5.2_Self-Attention]]

## Masked Self-attention

mask的原因，在实际产生a2时，就是还没有a3、a4。

![](images/Pasted%20image%2020250402232808.png)

![](images/Pasted%20image%2020250402232817.png)

## 停止输出的方法

停止输出的标志：输出end结束符。

![](images/Pasted%20image%2020250402232833.png)

![](images/Pasted%20image%2020250402232837.png)

## Autoregresive vs None-Autoregresive

![](images/Pasted%20image%2020250402232852.png)

## Cross Attention

![](images/Pasted%20image%2020250402232858.png)

transformer将Decoder的每一层都和Encoder的输出层相连，但也可以使用其他连接方式：

![](images/Pasted%20image%2020250402232907.png)

# Training

训练的时候，给Decoder的Input应该是正确答案，让模型能够学习到，当前面正确了输出了什么内容之后，接下来就应该输出什么内容。

为了避免testing/influencing的时候一步错步步错，可以在Decoder的Input中加入错误信息。

![](images/Pasted%20image%2020250402232913.png)

验证目标是BLEU score，但训练时靠的是cross entropy，因为BLEU score非常复杂、无法微分。但是，遇到无法用于optimize的loss function，可以直接把它作为奖励函数，用RL硬train一发。

![](images/Pasted%20image%2020250402232923.png)