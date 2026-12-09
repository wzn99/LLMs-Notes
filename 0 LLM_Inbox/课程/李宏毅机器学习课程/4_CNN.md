Convolutional Neural Network (CNN)：Network Architecture designed for Image

由此开始探讨神经网络的架构设计。

# CNN
![](images/Pasted%20image%2020250402232333.png)
# Fully Connected Network for Image

FC的参数量过大 ，运算量很大、容易over fitting，

设计一个适用于处理图片的、参数量更小的架构，能够提升模型的效果。

![](images/Pasted%20image%2020250402232341.png)

# 优化点1：分区域识别特征

![](images/Pasted%20image%2020250402232348.png)

一个神经元只处理一个小区域Receptive field，用于识别局部的特征。

![](images/Pasted%20image%2020250402232356.png)

Receptive field 可以根据对实际问题的知识进行灵活设计。

![](images/Pasted%20image%2020250402232417.png)

常用的Receptive field设置：

![](images/Pasted%20image%2020250402232425.png)

# 优化点2：共享参数识别同一特征

![](images/Pasted%20image%2020250402232437.png)

![](images/Pasted%20image%2020250402232444.png)

![](images/Pasted%20image%2020250402232451.png)

# Convolution Layer

用一个filter（即一组用的参数）扫过一张图片，就是convolution，因此这些layer就叫convolution layer。

![](images/Pasted%20image%2020250402232459.png)

前一层convolution产生的feature，作为一张新的突破输入下一层：

![](images/Pasted%20image%2020250402232509.png)

不用担心 `3*3` 的receptive field无法识别更大面积的特征，随着深度增加，receptive field将对应到原图片中更大的面积。

![](images/Pasted%20image%2020250402232532.png)

# 改进点3：使用Pooling进行二次采样

![](images/Pasted%20image%2020250402232539.png)

pooling是一个固定的operator，当中没有需要learn from data的参数，作用是让图片变小（channel数不变）。

pooling把feature分组，把一组变为一个数值。如何分组和如何pooling可以灵活设置，max pooling的做法为保留一组中的最大值。

pooling可能降低模型的性能，不利于识别非常精细的东西，它不是CNN中必须的环节。

![](images/Pasted%20image%2020250402232551.png)

# The whole CNN

![](images/Pasted%20image%2020250402232559.png)

# Application

![](images/Pasted%20image%2020250402232607.png)

![](images/Pasted%20image%2020250402232614.png)

为了完成下围棋这种精细的任务，Alpha Go没有使用Pooling。

CNN在语音识别和NLP上也有应用，但为了处理不同特性的数据，需要针对性的设计模型结构。

# Spatial Transformer Layer

CNN无法应对图片的方法和旋转，所以训练时需要做数据增强，或是使用Spatial Transformer Layer。

可以加入到CNN中，既可以训练input image，也可以训练feature map，同convolution layer的参数一起训练。

赋予模型对输入数据的几何变换（如平移、旋转、缩放、裁剪等）的**自适应能力**。它能够显式地对输入特征图进行空间变换，增强模型对几何形变的鲁棒性，同时保持端到端的可训练性。