# Critical point

![](images/Pasted%20image%2020250402231908.png)

通常，error space是很高纬度的空间，高维空间中各条路都封死的情况较少。

因此local minima较少出现，梯度为0的点通常是saddle point，而saddle point可以通过特定方法逃离。

# Batch

![](images/Pasted%20image%2020250402231916.png)

Optimization差异原因：small batch每次update都要换一批数据，重新计算Loss，重新走，不容易被卡住。

![](images/Pasted%20image%2020250402231926.png)

Generalization差异原因：小的batch size update的方向很不固定，容易跳出狭窄的峡谷。

![](images/Pasted%20image%2020250402231934.png)

# Momentum
- 用过去梯度的加权平均值来替换当前梯度，加快收敛速度。
	- 给小球一个动能，帮助它冲过上坡，防止在随机梯度下降的优化过程停滞的问题。
- 实现简单，但需要存储额外的状态动量。

![](images/Pasted%20image%2020250402231943.png)

# Adaptive learning rate
Training stuck更多是因为learning rate不合适导致震荡，而非critical point。

![](images/Pasted%20image%2020250402231952.png)

![](images/Pasted%20image%2020250402231958.png)

## RMSProp
### Root Mean Square
- 梯度较大时，调低学习率，防止震荡。
- 梯度较小时，调高学习率，防止更新不动。

![](images/Pasted%20image%2020250402232008.png)

![](images/Pasted%20image%2020250402232014.png)

### RMSProp
调整之前的g和当前g的重要性。

![](images/Pasted%20image%2020250402232021.png)

![](images/Pasted%20image%2020250402232027.png)

## Adam & AdamW
### Adam
- Adam = Momentum +  RMSProp
- Adam对学习率不敏感，如果不调参，Adam是个较好的选择。
- pytorch中提供了Adam optimizer，通常使用其预设的参数就能得到较好的结果。

![](images/Pasted%20image%2020250516232044.png)
### AdamW
- AdamW = Adam + 权重衰减
	- 权重衰减：参数更新后再减去一个较小的值，防止参数过大，降低模型的复杂度，提高泛化性
		- 模型的复杂度：模型结构的复杂性、参数量、参数大小

![](images/Pasted%20image%2020250516232236.png)
### L2正则 vs 权重衰减
- 如果在Adam中使用 L2 正则化，它会导致Loss变大，后续再经过一些列计算变换（期间稀释了该惩罚），间接惩罚参数大小。
- AdamW权重衰减，通过减去罚项，直接惩罚参数大小。

![](images/Pasted%20image%2020250516232931.png)

## Learning Rate Scheduling
学习率调度可以让训练过程更加稳定
- 由于考虑了之前所有的g，积累了太多的平缓，就导致会突然暴走。但由于积累了暴走，它的更新速度又会被拉回来，不会持续暴走震荡。为了减少震荡浪费的时间，可以使用Learning Rate Scheduling。
- 过高的学习率可能导致梯度震荡或训练不稳定；过低的学习率可能导致收敛速度慢，甚至陷入局部最优。学习率调度（scheduler） 通过动态调整学习率，可以帮助：快速收敛（前期较大学习率）；稳定收敛（后期较小学习率）
- 在Adam&AdamW中被调度的参数为r，但相对来说，Adam&AdamW本身对学习率并不敏感。

![](images/Pasted%20image%2020250402232036.png)

![](images/Pasted%20image%2020250402232042.png)

Learning Rate Decay可以有效解决因累加缓慢导致的震荡问题：

![](images/Pasted%20image%2020250402232048.png)

很多network使用了warm up但没有解释原因，包括transformer。

# 更换Loss

[[2_Classifier From Generative to DL]]

# Bach Normalization

error surface崎岖时模型很难train，

adaptive learning rate通过调整步伐的大小来适应山的崎岖，

normalization则把山铲平，让error surface变得平坦。

input scale差距很大会导致山变得崎岖：

![](images/Pasted%20image%2020250402232213.png)

把x都变换到0上下：

![](images/Pasted%20image%2020250402232223.png)

对z、a进行normalization都可以，但sigmoid在0上下变化较大，把z变到0上下，能够增大梯度，便于更新参数。

![](images/Pasted%20image%2020250402232230.png)

![](images/Pasted%20image%2020250402232237.png)

为了避免normalization的带来负面效果，让模型再学习一层变换：

![](images/Pasted%20image%2020250402232245.png)

![](images/Pasted%20image%2020250402232251.png)

Batch Normalization发明者的观点，它解决了Internal Covariate Shift：

- 前后的参数都更新后，B'的更新根据了a，但a却也更新了，B'不应该适用于a'
    

但以下这篇论文反驳了该观点，经过实验发现：

- Batch Normalization的效果并非由于解决了Internal Covariate Shift：
    
    - 就算不做batch normalization，a的变化也不大
        
    - 就算a的变化很大，对结果也没有很大伤害
        
- Batch Normalization的效果是因为把error surface变得平坦了
    

![](images/Pasted%20image%2020250402232302.png)