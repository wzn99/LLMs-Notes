https://www.bilibili.com/video/BV1LM4m127wn/?spm_id_from=333.1245.top_right_bar_window_history.content.click
# 困惑度 Perplexity PPL
![](../2.2%20Training/images/Pasted%20image%2020250519195228.png)
直接连乘容易下溢，因此化为：
![](../2.2%20Training/images/Pasted%20image%2020250519195442.png)

缺点：只能反映模型的输出是否类似于测试文本，难以准确反映模型性能。
# 人工测评
将两个模型输出同时展示给测试者，盲评。
缺点：
1. 成本高
2. 受测试者个人喜好影响。
# 可解析测评集
也可以根据项目可以定制自己的测试集。(固定答案或者选择题)
可以通过程序解析，给出模型评价。
一下介绍各家LLM常用的benchmark。
![](../2.2%20Training/images/Pasted%20image%2020250519200857.png)
## MMLU
Massive Multitask Language Understanding
包含人文、社会科学、自然科学等57种任务。
论文：https://arxiv.org/abs/2009.03300v3
数据：https://github.com/hendrycks/test?tab=readme-ov-file
## MMLU-PRO
MMLU增强版的数据集，旨在整合更具挑战性、注重推理的问题，并将选项数从四个扩展到十个。
论文：https:/arxiv.org/abs/2406.01574
数据：htps://huggingface.co/datasets/TIGER-Lab/MMLU-Pro
## IF-EVAL
instruction following eval
通过“可验证”的指令，测试模型指令遵从能力。
论文：htps:l/arxiv.org/pdf/2311.07911
数据：https://github.com/google-research/google-research/tree/master/instruction_following_eval
## BBH
BIG-Bench Hard
23个具有挑战性的任务，这些任务是那些之前的语言模型评估没有超越人类平均评分的任务。
论文：https://arxiv.org/pdf/2210.09261v1
数据：htps://github.com/suzgunmirac/BIG-Bench-Hard
## MATH
其中包含12,500个具有挑战性的竞赛数学问题。MATH中的每个问题都有详细的逐步解决方案，可以用来教导模型生成答案的推导和解释。
论文：https:/arxiv.org/pdf/2103.03874
数据：https://github.com/hendrycks/math
## GPQA
Graduate-level Google-Proof Q&A
这是一个由生物学、物理学和化学领域的专家编写的具有挑战性的数据集，包含448道多项选择题。我们确保这些问题具有高质量且极具难度：在相应领域拥有或正在攻读博士学位的专家达到了65%的准确率（如果排除专家事后识别出的明显错误，则为74%)，而高技能的非专家验证者在平均超过30分钟的无限制网络访问时间内，仅达到34%
的准确率（即这些问题具有“防谷歌”特性）。
论文：https://arxiv.org/abs/2311.12022
数据：https://github.com/idavidrein/gpqa
# 大模型测评
对于没有固定答案的模型输出，比如写诗大模型。
可以利用其他大模型来进行打分评价。
注意：需要打乱待评判LLM输出的顺序，因为有时候LLM更倾向于排在前面的答案。