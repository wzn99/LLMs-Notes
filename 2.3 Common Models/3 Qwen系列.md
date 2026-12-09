# Qwen1
- 架构：
	- 黄金四件套（同Llama）：BPE + PreRMSNorm + RoPE + SwiGLU
	- 在大多数层移除偏执bias，但在注意力的QKV层中保留，以增强泛化能力
	- BPE
- 训练：
	- Flash Attention
	- BF16
	- AdamW
	- 余弦学习率计划，学习率会衰减到峰值的10%
- 上下文能力扩展：
	- Dynamic NTK
	- 分层窗口attention
# Qwen2
与Qwen1的区别：
- GQA、YaRN、DCA
- BBPE
# Qwen3
与Qwen2的区别：
- 引入了对 Q、K 的 RMSNorm
- Attention内部线性层的Bias改成可配置