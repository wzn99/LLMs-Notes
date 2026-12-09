def gradients\_flops(): Let us do count the FLOPs for computing gradients. Revisit our linear model if torch.cuda.is\_available(): B = 16384 # Number of points D = 32768 # Dimension K = 8192 # Number of outputs else: B = 1024 D = 256 K = 64 device = get\_device() x = torch.ones(B, D, device=device) w1 = torch.randn(D, D, device=device, requires\_grad=True) w2 = torch.randn(D, K, device=device, requires\_grad=True) Model: x --w1--> h1 --w2--> h2 -> loss h1 = x @ w1 h2 = h1 @ w2 loss = h2.pow(2).mean() Recall the number of forward FLOPs: tensor\_operations\_flops Multiply x\[i\]\[j\] \* w1\[j\]\[k\] Add to h1\[i\]\[k\] Multiply h1\[i\]\[j\] \* w2\[j\]\[k\] Add to h2\[i\]\[k\] num\_forward\_flops = (2 \* B \* D \* D) + (2 \* B \* D \* K) # @inspect num\_forward\_flops How many FLOPs is running the backward pass? h1.retain\_grad() # For debugging h2.retain\_grad() # For debugging loss.backward() Recall model: x --w1--> h1 --w2--> h2 -> loss h1.grad = d loss / d h1 h2.grad = d loss / d h2 w1.grad = d loss / d w1 w2.grad = d loss / d w2 Focus on the parameter w2. Invoke the chain rule. num\_backward\_flops = 0 # @inspect num\_backward\_flops w2.grad\[j,k\] = sum\_i h1\[i,j\] \* h2.grad\[i,k\] assert w2.grad.size() == torch.Size(\[D, K\]) assert h1.size() == torch.Size(\[B, D\]) assert h2.grad.size() == torch.Size(\[B, K\]) For each (i, j, k), multiply and add. num\_backward\_flops += 2 \* B \* D \* K # @inspect num\_backward\_flops h1.grad\[i,j\] = sum\_k w2\[j,k\] \* h2.grad\[i,k\] assert h1.grad.size() == torch.Size(\[B, D\]) assert w2.size() == torch.Size(\[D, K\]) assert h2.grad.size() == torch.Size(\[B, K\]) For each (i, j, k), multiply and add. num\_backward\_flops += 2 \* B \* D \* K # @inspect num\_backward\_flops This was for just w2 (D\*K parameters). Can do it for w1 (D\*D parameters) as well (though don't need x.grad). num\_backward\_flops += (2 + 2) \* B \* D \* D # @inspect num\_backward\_flops 请讲解这里backwards的flops是怎么算的

要讲解这段代码中 backward pass 的 FLOPs（浮点运算次数）是如何计算的，我们需要逐步分析代码中的反向传播过程，并结合链式法则和矩阵运算的性质来计算每个步骤的运算量。以下是详细的讲解：

---

### 1\. 模型和前向传播的回顾

模型是一个简单的两层线性神经网络，定义如下：

- 输入： x ，形状为 \[B, D\] （ B 是批量大小， D 是输入维度）。
- 第一层权重： w1 ，形状为 \[D, D\] 。
- 第一层输出： h1 = x @ w1 ，形状为 \[B, D\] 。
- 第二层权重： w2 ，形状为 \[D, K\] 。
- 第二层输出： h2 = h1 @ w2 ，形状为 \[B, K\] 。
- 损失函数： loss = h2.pow(2).mean() ，即对 h2 的每个元素平方后取平均。

前向传播的 FLOPs 已经给出：

python

`   num_forward_flops = (2 * B * D * D) + (2 * B * D * K)   `

- 第一个矩阵乘法 x @ w1 ： B \* D \* D 次乘法和 B \* D \* (D-1) 次加法，近似为 2 \* B \* D \* D FLOPs。
- 第二个矩阵乘法 h1 @ w2 ： B \* D \* K 次乘法和 B \* D \* (K-1) 次加法，近似为 2 \* B \* D \* K FLOPs。

接下来，我们需要计算反向传播的 FLOPs，重点是计算参数 w1 和 w2 的梯度（ w1.grad 和 w2.grad ）以及中间变量 h1 的梯度（ h1.grad ）所需的运算量。

---

### 2\. 反向传播的链式法则

反向传播通过链式法则计算梯度，从损失函数 loss 开始，逐步向后计算 h2.grad 、 h1.grad 、 w2.grad 和 w1.grad 。

#### 损失函数

损失函数是： $\text{loss} = \frac{1}{B \cdot K} \sum_{i=1}^B \sum_{k=1}^K h2[i,k]^2$

对 h2\[i,k\] 求偏导： $\frac{\partial \text{loss}}{\partial h2[i,k]} = \frac{2 \cdot h2[i,k]}{B \cdot K}$

- 这一步需要对 h2 的每个元素计算 2 \* h2\[i,k\] / (B \* K) ，共 B \* K 次乘法（忽略除法对 FLOPs 的贡献，因为它通常被视为与乘法等价的浮点运算）。
- FLOPs 贡献： B \* K 次乘法。

#### 计算 w2.grad

根据链式法则， w2 的梯度 w2.grad\[j,k\] 是： $w2.grad[j,k] = \frac{\partial \text{loss}}{\partial w2[j,k]} = \sum_{i=1}^B \frac{\partial \text{loss}}{\partial h2[i,k]} \cdot \frac{\partial h2[i,k]}{\partial w2[j,k]}$

其中：

- $\frac{\partial \text{loss}}{\partial h2[i,k]} = h2.grad[i,k] = \frac{2 \cdot h2[i,k]}{B \cdot K}$
- $h2[i,k] = \sum_{j'} h1[i,j'] \cdot w2[j',k]$  ，因此： $\frac{\partial h2[i,k]}{\partial w2[j,k]} = h1[i,j]$

于是： $w2.grad[j,k] = \sum_{i=1}^B h1[i,j] \cdot h2.grad[i,k]$

- **矩阵形式** ：这实际上是一个矩阵乘法： $w2.grad = h1^T \cdot h2.grad$ 
	- h1 的形状是 \[B, D\] ， h1^T 是 \[D, B\] 。
	- h2.grad 的形状是 \[B, K\] 。
	- 结果 w2.grad 的形状是 \[D, K\] 。
- **FLOPs 计算** ：
	- 矩阵乘法 h1^T @ h2.grad ：
		- 对于每个输出元素 w2.grad\[j,k\] ，需要 B 次乘法（ h1\[i,j\] \* h2.grad\[i,k\] ）和 B-1 次加法（求和）。
		- 总共有 D \* K 个输出元素，因此：
			- 乘法： B \* D \* K
			- 加法： (B-1) \* D \* K ≈ B \* D \* K （当 B 较大时，忽略常数 -1）。
		- 总 FLOPs： 2 \* B \* D \* K 。

代码中的对应部分：

python

`   num_backward_flops += 2 * B * D * K  # w2.grad 计算   `

#### 计算 h1.grad

接下来，计算 h1 的梯度 h1.grad\[i,j\] ： $h1.grad[i,j] = \frac{\partial \text{loss}}{\partial h1[i,j]} = \sum_{k=1}^K \frac{\partial \text{loss}}{\partial h2[i,k]} \cdot \frac{\partial h2[i,k]}{\partial h1[i,j]}$

其中：

- $\frac{\partial \text{loss}}{\partial h2[i,k]} = h2.grad[i,k]$
- $h2[i,k] = \sum_{j'} h1[i,j'] \cdot w2[j',k]$  ，因此： $\frac{\partial h2[i,k]}{\partial h1[i,j]} = w2[j,k]$

于是： $h1.grad[i,j] = \sum_{k=1}^K h2.grad[i,k] \cdot w2[j,k]$

- **矩阵形式** ：这也是一个矩阵乘法： $h1.grad = h2.grad \cdot w2^T$ 
	- h2.grad 的形状是 \[B, K\] 。
	- w2^T 的形状是 \[K, D\] （因为 w2 是 \[D, K\] ）。
	- 结果 h1.grad 的形状是 \[B, D\] 。
- **FLOPs 计算** ：
	- 矩阵乘法 h2.grad @ w2^T ：
		- 对于每个输出元素 h1.grad\[i,j\] ，需要 K 次乘法（ h2.grad\[i,k\] \* w2\[j,k\] ）和 K-1 次加法。
		- 总共有 B \* D 个输出元素，因此：
			- 乘法： B \* D \* K
			- 加法： (K-1) \* B \* D ≈ B \* D \* K 。
		- 总 FLOPs： 2 \* B \* D \* K 。

代码中的对应部分：

python

`   num_backward_flops += 2 * B * D * K  # h1.grad 计算   `

#### 计算 w1.grad

最后，计算 w1 的梯度 w1.grad\[j,k\] ： $w1.grad[j,k] = \frac{\partial \text{loss}}{\partial w1[j,k]} = \sum_{i=1}^B \frac{\partial \text{loss}}{\partial h1[i,k]} \cdot \frac{\partial h1[i,k]}{\partial w1[j,k]}$

其中：

- $\frac{\partial \text{loss}}{\partial h1[i,k]} = h1.grad[i,k]$
- $h1[i,k] = \sum_{j'} x[i,j'] \cdot w1[j',k]$  ，因此： $\frac{\partial h1[i,k]}{\partial w1[j,k]} = x[i,j]$

于是： $w1.grad[j,k] = \sum_{i=1}^B x[i,j] \cdot h1.grad[i,k]$

- **矩阵形式** ：这同样是一个矩阵乘法： $w1.grad = x^T \cdot h1.grad$ 
	- x 的形状是 \[B, D\] ， x^T 是 \[D, B\] 。
	- h1.grad 的形状是 \[B, D\] 。
	- 结果 w1.grad 的形状是 \[D, D\] 。
- **FLOPs 计算** ：
	- 矩阵乘法 x^T @ h1.grad ：
		- 对于每个输出元素 w1.grad\[j,k\] ，需要 B 次乘法（ x\[i,j\] \* h1.grad\[i,k\] ）和 B-1 次加法。
		- 总共有 D \* D 个输出元素，因此：
			- 乘法： B \* D \* D
			- 加法： (B-1) \* D \* D ≈ B \* D \* D 。
		- 总 FLOPs： 2 \* B \* D \* D 。

代码中的对应部分：

python

`   num_backward_flops += (2 + 2) * B * D * D  # w1.grad 计算   `

- 这里代码写 (2 + 2) \* B \* D \* D ，可能是一个笔误，实际上应该只有 2 \* B \* D \* D 用于 w1.grad 的矩阵乘法。 (2 + 2) 可能是想表达两个矩阵乘法的总和，但代码中只计算了 w1.grad ，所以正确的应该是 2 \* B \* D \* D 。

---

### 3\. 总的 backward FLOPs

将所有步骤的 FLOPs 相加：

- 计算 h2.grad ： B \* K FLOPs（通常忽略，因为相对于矩阵乘法较小）。
- 计算 w2.grad ： 2 \* B \* D \* K FLOPs。
- 计算 h1.grad ： 2 \* B \* D \* K FLOPs。
- 计算 w1.grad ： 2 \* B \* D \* D FLOPs。

总 FLOPs： $\text{num\_backward\_flops} = 2 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot D$  $= 4 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot D$

代码中的计算：

python

`   num_backward_flops = 0  num_backward_flops += 2 * B * D * K  # w2.grad  num_backward_flops += 2 * B * D * K  # h1.grad  num_backward_flops += (2 + 2) * B * D * D  # w1.grad (应为 2 * B * D * D)   `

- 代码中的 (2 + 2) \* B \* D \* D 可能是一个笔误，正确的应该是 2 \* B \* D \* D 。
- 修正后，总 FLOPs 为： $2 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot D = 4 \cdot B \cdot D \cdot K + 2 \cdot B \cdot D \cdot D$

---

### 4\. 为什么 backward FLOPs 比 forward 多？

- 前向传播只需要计算 h1 = x @ w1 和 h2 = h1 @ w2 ，总共 2 \* B \* D \* D + 2 \* B \* D \* K FLOPs。
- 反向传播需要计算多个梯度（ h2.grad 、 w2.grad 、 h1.grad 、 w1.grad ），每个梯度涉及矩阵乘法或类似运算，导致总运算量增加。
- 特别是 w1.grad 和 w2.grad 的计算都涉及矩阵乘法，与前向传播的矩阵乘法规模相当，因此 backward FLOPs 通常是 forward FLOPs 的 2-3 倍。

---

### 5\. 总结

反向传播的 FLOPs 计算基于链式法则和矩阵运算：

- w2.grad ： 2 \* B \* D \* K FLOPs（矩阵乘法 h1^T @ h2.grad ）。
- h1.grad ： 2 \* B \* D \* K FLOPs（矩阵乘法 h2.grad @ w2^T ）。
- w1.grad ： 2 \* B \* D \* D FLOPs（矩阵乘法 x^T @ h1.grad ）。
- 总 FLOPs： 4 \* B \* D \* K + 2 \* B \* D \* D （忽略 h2.grad 的 B \* K FLOPs，因为它较小）。

代码中的 (2 + 2) \* B \* D \* D 可能是一个笔误，正确的应该是 2 \* B \* D \* D ，反映 w1.grad 的计算量。

如果有进一步的问题或需要澄清的地方，请告诉我！