# 定义
- GPU Utilization = GPU 上任意 SM（Streaming Multiprocessor）处于"执行某个 kernel"的时间占比
- MFU = 实际训练过程中模型完成的有效 FLOPs / 理论上该模型在该硬件的最大可达 FLOPs

# 意义
- GPU Utilization：GPU有没在干活
- MFU：GPU有没尽全力，即训练是否真的吃满了GPU

# MFU典型数值
- **差的实现： 5%–20%**
- **普通训练： 20%–35%**
- **优秀工程调优： 35%–50%**
- **NVIDIA/cuDNN/cuBLAS 极致优化： 50%–60%**
- **LLaMA / GPT-4 级别分布式大规模调优： 60%–70%+**

# 提高MFU的方法
## **1. 增大 batch size / sequence length（收益极大）**
理想情况：**把 matmul 放在更大维度，让 Tensor Core 吃饱。**
- batch 太小 → matmul tile 不满 → MFU 超低
- seq 太短 → attention kernel 变得 memory-bound
解决方法：
- 调大 `global_batch_size`
- 使用更长的 `train_seq_len`
- 使用 DP×TP×PP 使 batch 大而不爆显存
这是**最有效**的方法。
## **2. FlashAttention / FlashDecoding（attention 从 memory-bound → compute-bound）**
[[../2.4 Infra/FlashAttention|FlashAttention]]
Flash attn 是 MFU 的神器。
在长序列训练中：
- 你从 MFU 8–12%
- 提升到 25–40%
## **3. 低精度加速（BF16 → FP8）**
如果硬件支持 FP8（如 H100、L40S）：
- matmul 吞吐翻倍
- 带宽压力减半
- kernel 收益巨大
MFU 直接提升 **15–30%**。
## **4. 启用所有 fused kernel（特别是 RMSNorm、MLP、GEGLU fusions）**
避免 kernel 之间频繁切换、减少 memory traffic。
典型回报：
- MFU 增幅 5–15%
## **5. 避免 padding、避免变长 batch 导致 kernel 上线不佳**
长短句子乱塞一批，会造成：
- FLOPs 无谓浪费
- kernel tile 不规整
- attention mask 爆炸式内存访问
解决：
- 按长度 bucket
- pack sequences
- dynamic batching
## **6. 提高通信效率（DP/TP/PP调优）**
尤其是 TP（tensor parallel）：
- all-reduce 越多，MFU 下降越快
- 解决办法：增加 micro-batch，减少通信频率
- 用 3D 并行避免单维度瓶颈
## **7. 优化 pipeline bubble（PP 场景下尤其关键）**
pipeline bubble = GPU 等别人。
调法：
- 调大 `micro_batch_size`
- 调整 PP 层数平衡（balance）
可提升 MFU 10–20%。
## **8. 在 tensor core 友好的维度上设计 hidden size / head size**
例如：
- hidden size 必须是 256 的倍数
- head dim 是 64、80、96
- FFN dim 可以是 4×hidden 的最近合法数
否则 matmul tile 装不满 → MFU 大降。
