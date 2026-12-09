[[2309.06180] Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180?utm_source=chatgpt.com)
[怎么加快大模型推理？10分钟学懂VLLM内部原理，KV Cache，PageAttention_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1kx4y1x7bu/?spm_id_from=333.1245.0.0&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

# KV Cache
当前传入的token转化为Q、K、V，
每次当前的Q都要和先前token对应的的K、V进行计算，
重复计算先前的K、V浪费了计算资源，
因此缓存所有KV。
# PageAttention
## LLM推理时的显存浪费
![](../2.2%20Training/images/Pasted%20image%2020250517151156.png)
## 做法
![](../2.2%20Training/images/Pasted%20image%2020250517151608.png)

![](../2.2%20Training/images/Pasted%20image%2020250517151719.png)
### 用同一个Prompt生成多个Output
共同上文用共享块存储，
输出不同Output时（例如beam search），当发现要写入的块引用数>1，复制到一个新块写入，不再引用原来的块。
![](../2.2%20Training/images/Pasted%20image%2020250517152030.png)
## vllm的好处
增加显存利用率、batch size、throughput吞吐量
![](../2.2%20Training/images/Pasted%20image%2020250517151745.png)

# continuous decoding
- 多条请求合并成一个批次推理。
	- vLLM 会自动将具有相似 prompt length 的请求聚合，提高 GPU 利用率。
- 请求不需要“齐步走”；任何请求随时加入解码流程，完成后随时退出。
- GPU 的 attention 操作仍然是批量并行的，但调度层通过 token 粒度的拆分实现了更高效的组合。
- 输入的不同长度的序列可以不需要padding：[[为什么vllm不需要padding]]

# 基本使用方法（脚本代码）
## 自动部署
```bash
python -m vllm.entrypoints.openai.api_server \
  --served-model-name Qwen2-7B-Instruct \
  --model /home/wzn/rag1/pre_train_model/Qwen/Qwen2.5-0.5B-Instruct \
  --trust-remote-code
```
## bash调用vllm服务
```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2-7B-Instruct",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你是谁"}
    ]
    }'
```
## python调用vllm服务
```python
import requests
from concurrent.futures import ThreadPoolExecutor

url = "http://localhost:8000/v1/chat/completions"

headers = {
    "Content-Type": "application/json"
}

# 构造 batch 中的多个 prompt
batch_messages = [
    [{"role": "user", "content": "你好，请介绍一下你自己"}],
    [{"role": "user", "content": "解释牛顿第一定律"}],
    [{"role": "user", "content": "中国的首都是哪里"}],
]

def call_llm(messages):
    data = {
        "model": "Qwen2-7B-Instruct",
        "messages": messages
    }
    response = requests.post(url, headers=headers, json=data)
    return response.json()

# 并行请求
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(call_llm, batch_messages))
  
for i, res in enumerate(results):
    print(f"Response {i+1}: {res['choices'][0]['message']['content']}")
```