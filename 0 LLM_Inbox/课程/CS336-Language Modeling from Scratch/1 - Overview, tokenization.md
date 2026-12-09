参考：
[CS336完整学习记录 - 知乎](https://www.zhihu.com/column/c_1944054467675817567)
[Trace - lecture_01](https://stanford-cs336.github.io/spring2025-lectures/?trace=var/traces/lecture_01.json)

# 理念&课程内容
问题：
研究者与底层的技术正在越来越脱节。八年前，学者会补充并训练他们自己的模型，六年前还会下载一个模型再fine-tune，而现在学者们只会向闭源模型（GPT-4⁺/Claude⁺/Gemini⁺）提问。
现在确实随着模型能力的提升，很多基础的工作不再需要研究者去深究了。
*But full understanding of this technology is necessary for fundamental research.*


当今的前沿模型对我们来说遥不可及，而构建小于 1B 的模型又无法代表当前的 LLM。
那通过这个课程能学到些什么可以迁移到前沿模型的知识呢。
- Mechanics: how things work (什么是Transformer, 模型如何并行使用 GPU)
- Mindset: 最大化利用硬件的显存, scaling laws!
- Intuitions: 什么样的 data 和 modeling decisions 会有更好的结果
	-  Some design decisions are simply not (yet) justifiable and just come from experimentation.

The bitter lesson
- Wrong interpretation: scale is all that matters, algorithms don't matter.
- Right interpretation: algorithms that scale is what matters.
accuracy = efficiency x resources
In fact, efficiency is way more important at larger scale (can't afford to be wasteful).
Framing: what is the best model one can build given a certain compute and data budget?
In other words, **maximize efficiency**!

# Overview
模型的整体发展历史，讲了下不同关键时间点模型的变化情况。

其中在讲到开源的时候，他把开源分了两种类型
- Open-weight models（比如DeepSeek）：公开模型权重，架构细节，但只提供部分训练细节，没有数据细节
- Open-source models（比如OLMo）；基本全部都公开，但也没有提供训练过程的失败案例。

然后是关于该课程的其他部分（lecture/assignment介绍）。

# Tokenization 
Tokenizers convert between strings and sequences of integers (tokens)
Intuition: break up string into popular segments

![](../../../images/Pasted%20image%2020251006144903.png)


有个网站，可以实操玩一下 GPT2 的 tokenizer，能细致的观察到 string 被 encode 后的具体的 token 结果。

讲了几个 Tokenization 的不同方法，并介绍了目前主流的大家都在用的。
1. Character-based tokenization。每个 character 被转换成一个 code point（整数），这样对每种语言的处理都很方便，但问题是 vocabulary 太大，有些 character 不常用，这样转换效率不高；
2. Byte-based tokenization。转换成字节序列，可以把表征范围限制在 0-255，问题是有些 character 会被转换为 \xf0\x9f\x8c\x8d，序列太长，而 transformer 的上下文长度是有限的；
3. Word-based tokenization。将字符串分割成单词，然后将这些分割的结果映射成整数，但问题词表可能变得巨大，包含很多不常见的词汇，vocabulary 的大小不确定；
4. Byte Pair Encoding (BPE)。在 BPE 之前普遍用 word-base，之后从 GPT-2 开始使用 BPE。基本思想是在原始的文本上训练 tokenizer，自动确定 vocabulary，也就是常见的 vocabulary 用单一的 token 表示，很少出现的 vocabulary 用多个 token 表示。