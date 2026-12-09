# 概率论定义
**先验概率**：记为 P(A)，表示事件 A 的原始概率。

**后验概率**：记为 P(A∣B)，表示在事件 B 发生后事件 A 的条件概率。
# Introduce

![](images/Pasted%20image%2020250402231325.png)

![](images/Pasted%20image%2020250402231331.png)

# Prior Probability

![](images/Pasted%20image%2020250402231338.png)

# Gaussian Distribution

根据已有数据中某个系宝可梦的属性分布，算出属性数值的Gaussian Distribution 高斯分布：

![](images/Pasted%20image%2020250402231344.png)

# 共用方差矩阵

共用方差矩阵，简化模型结构，防止过拟合：

![](images/Pasted%20image%2020250402231351.png)

# Summary of Step

![](images/Pasted%20image%2020250402231358.png)

![](images/Pasted%20image%2020250402231409.png)

# 拓展到高维

![](images/Pasted%20image%2020250402231417.png)

# Posterior Probability

![](images/Pasted%20image%2020250402231426.png)

# 化简得到Logistics Regression形式

由此化简得到Logistics Regression，即假设各类中的数值服从正态分布，后验概率的计算结果就是LR的形式。

![](images/Pasted%20image%2020250402231434.png)

# Generative vs Discriminative

在机器学习中，Discriminative（判别式）模型和Generative（生成式）模型是两种不同的建模方法，主要区别在于它们对数据分布的建模方式以及应用场景。

- **Discriminative判别式模型**

- **核心思想**：直接建模条件概率分布 _P_(_Y_∣_X_)，关注输入特征 _X_ 和标签 _Y_ 之间的映射关系。
    
- **典型算法**：逻辑回归（Logistic Regression）、支持向量机（SVM）、决策树、随机森林、深度学习模型（如CNN、RNN）
    
- **优点**：
    
    - **高效分类**：直接学习决策边界，通常在分类任务中表现更好（尤其是数据充足时）。
        
    - **无需数据分布假设**：不依赖对 _X_ 的分布建模，避免错误假设带来的偏差。
        
- **缺点**：无法生成新数据样本。对数据量少或标注稀疏的任务可能过拟合。
    
- **适用场景**：图像分类、文本分类等需要高精度预测的任务。
    

**Generative生成式模型**

- **核心思想**：建模联合概率分布 _P_(_X_,_Y_)=_P_(_X_∣_Y_)_P_(_Y_)，通过贝叶斯定理推断 _P_(_Y_∣_X_)。
    
- **典型算法**：朴素贝叶斯（Naive Bayes）、高斯混合模型（GMM）、隐马尔可夫模型（HMM）、生成对抗网络（GANs）、变分自编码器（VAEs）
    
- **优点**：
    
    - 对数据的依赖减少
        
        - 可以用更小的样本训练
            
        - More robust to the noise
            
    - 把Prior和class-dependent possibilities拆开计算，可以用不同的来源计算它们
        
- **缺点**：
    
    - 对数据分布假设敏感（如朴素贝叶斯的条件独立假设）。
        
    - 高维数据（如图像）建模困难，计算复杂度高。
        
- **适用场景**：数据生成、半监督学习、推荐系统（需生成用户行为）。
    

## Naive Bayes 朴素贝叶斯

Naive Bayes假设各feature产生的概率independent，

因此P(x|C2)是1/9而不是0，因为不能把它们关联起来看然后一个都没有，而要分别算出1/3然后相乘。

![](images/Pasted%20image%2020250402231445.png)

Generative vs Discriminative的Function Set是相同的，但学习到的model却不同，Generative经常不如Discriminative。

区别在于generaive model建立对于分布的特定假设的基础上，它假设data服从某个概率模型。

例如Naive Bayes，它假设feature独立分布，否认了feature之间可能的关联。

# 多分类

## Softmax

![](images/Pasted%20image%2020250402231454.png)

## Cross Entropy

![](images/Pasted%20image%2020250402231501.png)

二分类时，使用cross entropy和sigmoid等价。

为什么在分类问题中用cross entropy而不是MSE？MSE的optimize较困难，因为它在loss较大处梯度非常小，如果初始时位于这些位置，参数将难以更新。

![](images/Pasted%20image%2020250402231511.png)

# Limitation of Logistics Regression

n-1维的超平面可能无法划分n维空间中的点：

![](images/Pasted%20image%2020250402231518.png)

解决方法：Feature Transformation

![](images/Pasted%20image%2020250402231529.png)

难以找到好的Feature Transformation，解决方法：把多个LR接起来，用前面的LR模型来帮我们学习一个Feature Transformation，最后输入一个LR来完成Classification。

![](images/Pasted%20image%2020250402231535.png)

把其中的每个LR称为一个Neuron，它就是Deep Learning！

![](images/Pasted%20image%2020250402231544.png)