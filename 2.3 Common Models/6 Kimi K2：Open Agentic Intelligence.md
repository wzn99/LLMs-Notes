[[2507.20534] Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)

1. 用muon优化器，训练效率高，避免adam的问题：特征收敛到相似方向，表征趋同，产生冗余，token效率低
	1. 大规模时产生max logit爆炸问题，改进：监控Q、K矩阵的L2范数，过大时，对Attention中的q、k进行clip
2. 结合真实MCP工具和LLM合成的MCP工具来构造Agent、task
3. 使用t-sne降温工具的embedding，用来保证所取的空间在工具中可以互补、具有多样性
4. Faithfulness：训一个sentence-level的judge model
5. Safety：prompt自动演化pipeline：迭代生成对抗性的prompt，诱导unsafe response，评估交互过程是否绕过安全急智
6. Self-Critique Rubric Reward：用偏好数据集SFT K2，然后在学习的第一个流程中，由K2 Self-Critique
7. Closed-Loop Critic Refinement and Alignment：在RL过程中，critique model利用可验证的信号进行优化。将来自RLVR的客观性能信号直接提炼到其评估模型中。这种迁移学习过程将评论模型更为主观的判断建立在可验证数据之上，使可验证任务带来的性能提升能够增强评论模型对那些缺乏明确奖励信号的复杂任务的判断能力。这种闭环过程确保评论模型会随着策略的演变同步不断重新校准其评估标准。通过将主观评估建立在可验证数据之上，该框架能够实现与复杂、不可验证的人类目标的稳健且可扩展的对齐。
