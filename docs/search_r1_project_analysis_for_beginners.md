# Search-R1 项目实现小白导读

本文面向第一次接触 Search-R1、RAG、检索器和强化学习训练的读者。目标不是复述论文摘要，而是把这个仓库中“数据从哪里来、检索器做什么、模型如何调用搜索、训练如何更新模型”串成一条能读懂、能复现、能改造的实现链路。

相关复现记录见 `docs/reproduction_search_r1.md`。本文侧重原理和代码结构。

## 1. 这个项目在解决什么问题

普通大模型回答知识问题时，主要依赖模型参数中记住的知识。如果问题需要外部事实、细节证据、多跳推理，模型可能出现三个问题：

1. 不知道答案。
2. 知道一部分，但细节不准。
3. 看似自信地编造答案，也就是幻觉。

传统 RAG（Retrieval-Augmented Generation，检索增强生成）通常是“先检索一批文档，再让模型回答”。这种方式能补充外部知识，但模型本身不一定学会：

- 什么时候应该搜索。
- 搜索什么 query。
- 一次搜索不够时，要不要继续搜。
- 搜索结果和自己推理如何交替使用。

Search-R1 的核心目标是：通过强化学习，让大模型自己学会“边思考、边搜索、边利用搜索结果、最后回答”。它把搜索引擎当作工具，训练模型生成类似下面的轨迹：

```text
<think>我需要知道某个事实，先搜索。</think>
<search>具体搜索 query</search>
<information>检索器返回的文档片段</information>
<think>根据文档继续推理，可能还需要再搜。</think>
<answer>最终答案</answer>
```

这里最重要的点是：训练数据并不需要人工标注每一步应该搜什么。项目主要用最终答案是否正确、格式是否规范来给奖励，让模型在大量尝试中学会有效搜索。

## 2. 论文思想和代码实现如何对应

Search-R1 论文里的核心概念可以和仓库代码这样对应：

| 论文/方法概念 | 小白理解 | 仓库中的实现位置 |
| --- | --- | --- |
| Search-augmented reasoning | 模型一边推理一边搜索 | `search_r1/llm_agent/generation.py` |
| Tool call / search action | 模型输出 `<search>query</search>` | `postprocess_predictions()`、`execute_predictions()` |
| Environment observation | 搜索引擎返回的信息 | `<information>...</information>` |
| Outcome reward | 最终答案对不对 | `verl/utils/reward_score/qa_em.py` |
| Format reward | 轨迹格式是否规范 | `verl/utils/reward_score/qa_em_format.py` |
| PPO / GRPO training | 用奖励更新模型策略 | `verl/trainer/main_ppo.py`、`main_ppo_format.py` |
| Local / online retriever | 可替换的搜索后端 | `search_r1/search/` |

所以读代码时可以记住一句话：论文中的“模型学会搜索”在代码里并不是一个神秘模块，而是由“标签协议 + 检索 HTTP 服务 + 多轮生成循环 + 奖励函数 + PPO/GRPO 更新”一起实现的。

## 3. 仓库里有哪些关键模块

这个仓库可以粗略分成四层：

| 层次 | 作用 | 关键文件 |
| --- | --- | --- |
| 数据处理 | 把问答数据转成训练用 parquet | `scripts/data_process/nq_search.py`、`qa_search_train_merge.py` |
| 检索服务 | 加载语料和索引，对外提供 `/retrieve` 接口 | `search_r1/search/retrieval_server.py`、`retrieval.py` |
| 工具调用 rollout | 控制模型生成、解析 `<search>`、拼接 `<information>` | `search_r1/llm_agent/generation.py` |
| 强化学习训练 | PPO/GRPO 训练 actor、critic、ref policy | `verl/trainer/main_ppo.py`、`main_ppo_format.py`、`verl/trainer/ppo/ray_trainer.py` |

从运行角度看，它通常有两个进程：

1. **retriever 环境**：启动本地检索服务，监听 `http://127.0.0.1:8000/retrieve`。
2. **searchr1 环境**：启动 veRL 训练，训练过程中请求检索服务。

这两个进程分开设计很重要。检索器可以换成本地 BM25、本地 dense retriever、ANN 索引、Google/SerpAPI 等，而训练主流程不需要大改。

## 4. 数据集：训练问题和检索语料要分开看

很多初学者容易把“训练数据集”和“检索语料库”混在一起。Search-R1 中它们是两个不同概念。

### 4.1 问答训练数据

问答训练数据提供的是“问题”和“标准答案”。模型训练时看到问题，生成搜索和回答轨迹，最后根据答案是否命中奖励。

仓库中常见的数据源包括：

| 数据集 | 类型 | 特点 | 在项目中的作用 |
| --- | --- | --- | --- |
| NQ / Natural Questions | 开放域问答 | 多为单跳事实问题，答案通常较短 | 适合训练基础搜索和事实回答能力 |
| HotpotQA | 多跳问答 | 需要组合多个证据才能回答 | 适合训练多轮搜索和组合推理 |
| nq_hotpotqa_train | 混合训练集 | 官方用于复现实验的 NQ + HotpotQA 风格数据 | 论文结果复现常用 |
| TriviaQA | 开放域问答 | 问题更偏百科知识 | 可作为泛化评估或训练来源 |
| PopQA | 长尾事实问答 | 关注不那么热门的实体知识 | 检验模型是否依赖外部检索 |
| 2WikiMultihopQA | 多跳问答 | 多实体、多关系推理 | 检验复杂检索推理 |
| MuSiQue | 多跳组合问答 | 问题分解和证据组合更难 | 检验多步搜索能力 |
| Bamboogle | 对抗式多跳问答 | 问题规模小但难度高 | 常用于测试鲁棒性 |
| StrategyQA | 需要隐式推理的问答 | 常需要常识和判断 | 检验推理与检索结合 |

以 `scripts/data_process/nq_search.py` 为例，它从 `RUC-NLPIR/FlashRAG_datasets` 加载 NQ，然后转成统一格式：

```python
data = {
    "data_source": "nq",
    "prompt": [{
        "role": "user",
        "content": question,
    }],
    "ability": "fact-reasoning",
    "reward_model": {
        "style": "rule",
        "ground_truth": {
            "target": example["golden_answers"],
        },
    },
    "extra_info": {
        "split": split,
        "index": idx,
    },
}
```

其中最关键的是：

- `prompt`：模型输入。
- `reward_model.ground_truth.target`：标准答案，奖励函数会用它判断模型最终回答是否正确。
- `data_source`：告诉奖励函数当前样本来自哪个数据集。

### 4.2 检索语料库 wiki-18

检索语料库是模型搜索时真正查的“知识库”。官方 quick start 使用 `wiki-18`，也就是一份 Wikipedia passage 语料。

本地当前复现使用的真实 JSONL 文件是 `DATA/wiki18_e5/wiki_dump.jsonl`，共 `21,015,324` 行，也就是约 `2101 万` 个 passage。注意：本地下载得到的 `wiki-18.jsonl.gz` 解压后实际是 tar archive，真正用于检索服务读取的是 tar 包内部解出的 `wiki_dump.jsonl`。

项目推荐语料格式是 jsonl，每行一篇或一个 passage：

```json
{"id": "0", "contents": "\"Title\"\nPassage text ..."}
```

字段含义：

- `id`：文档编号。
- `contents`：标题和正文，通常标题在第一行，正文在后面。

模型生成 `<search> query </search>` 后，检索器会在这个语料库中找 top-k 相关文档，再把文档包装成：

```text
<information>
Doc 1(Title: ...)
...
Doc 2(Title: ...)
...
</information>
```

这段 `<information>` 会被拼回模型上下文，模型再继续生成下一步。

## 5. 检索器：模型搜索时到底发生了什么

Search-R1 支持多种检索器。理解检索器可以先抓住一个问题：给定 query，如何从大量文档中找出最相关的 top-k 文档？

### 5.1 BM25：关键词检索

BM25 是传统稀疏检索方法，代码在 `BM25Retriever` 中，底层用 Pyserini / Lucene。

特点：

- 不需要 GPU。
- 对关键词匹配强。
- 速度快、部署简单。
- 如果 query 和文档用词差异很大，可能召回不到。

适合场景：

- 私有语料，没有可靠 embedding 模型。
- 资源有限，只想快速搭建检索服务。
- 领域术语明确，关键词很重要。

### 5.2 Dense retriever：语义向量检索

Dense retriever 会先把 query 和文档编码成向量，再用向量相似度找相关文档。官方 quick start 推荐 `e5`，例如 `intfloat/e5-base-v2`。

代码关键点：

- `Encoder.encode()` 会把 query 变成向量。
- 如果模型名包含 `e5`，query 会加前缀 `query: `。
- 文档建索引时会加前缀 `passage: `。
- 非 DPR 模型默认会做向量归一化。
- FAISS 用 inner product 做相似度搜索。

特点：

- 能理解语义相似，不只看关键词。
- 通常比 BM25 更适合开放域问答。
- 需要加载 embedding 模型。
- 大规模精确检索更吃 GPU/内存。

#### 当前使用的 e5-base-v2 是什么

当前本地复现使用的 dense retriever 是 `intfloat/e5-base-v2`，本地路径是 `DATA/models/e5-base-v2`。它不是生成式大模型，而是一个 **embedding model（向量表示模型）**：输入一段文本，输出一个固定长度向量。检索时，问题和文档都被变成向量，向量越接近，表示语义越相关。

从本地 `config.json` 可以看到它的主体结构是 `BertModel`，属于 BERT-base 规模：

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `architectures` | `BertModel` | 主体是 BERT 编码器，不是 decoder-only 生成模型 |
| `num_hidden_layers` | `12` | 12 层 Transformer encoder |
| `hidden_size` | `768` | 每个 token 的隐藏状态维度是 768 |
| `num_attention_heads` | `12` | 每层有 12 个 self-attention 头 |
| `intermediate_size` | `3072` | FFN 中间层维度 |
| `max_position_embeddings` | `512` | 最长位置编码 512 token |
| `vocab_size` | `30522` | BERT WordPiece 词表大小 |
| 模型文件大小 | 约 `418M` | `model.safetensors` / `pytorch_model.bin` |

它的基本方法是 **双塔检索（bi-encoder retrieval）**：

```text
query 文本 -> e5 编码器 -> query 向量
passage 文本 -> e5 编码器 -> passage 向量
query 向量 和 passage 向量做相似度计算
取相似度最高的 top-k 文档
```

这里说“双塔”，不是指代码里真的加载了两个不同模型，而是指 query 和 passage 分别独立编码。它们使用同一个 e5 编码器，但输入前缀不同：

```text
query: 用户/模型提出的搜索问题
passage: Wikipedia 文档片段
```

这个前缀非常关键。e5 训练时就是用这种前缀区分“我要找什么”和“候选文档是什么”。在本项目代码中：

- 在线搜索 query 时，`Encoder.encode(..., is_query=True)` 会自动加 `query: `。
- 构建文档索引时，`Index_Builder.encode_all()` 会给文档加 `passage: `。

e5 输出向量的方法是 **mean pooling（平均池化）**：

```text
1. BERT 编码后得到每个 token 的 hidden state。
2. 用 attention_mask 忽略 padding token。
3. 对有效 token 的 hidden state 求平均。
4. 得到一个 768 维句向量/段落向量。
5. 对向量做 L2 normalize（归一化）。
```

对应到代码：

- `search_r1/search/retrieval_server.py` 里的 `pooling(..., pooling_method="mean")`
- `search_r1/search/index_builder.py` 里的 `MODEL2POOLING = {"e5": "mean", ...}`
- `Encoder.encode()` 中的 `torch.nn.functional.normalize(query_emb, dim=-1)`

归一化之后，向量内积基本等价于 cosine similarity（余弦相似度）。所以 FAISS 虽然用的是 `METRIC_INNER_PRODUCT`，实际含义可以近似理解为“找语义方向最接近的文档”。

在 Search-R1 当前流程中，e5 的完整工作链路是：

```text
离线阶段：
wiki-18 passage
-> 加 "passage: " 前缀
-> e5-base-v2 编码成 768 维向量
-> 写入 FAISS Flat index

训练/推理阶段：
模型生成 <search>某个 query</search>
-> 检索服务给 query 加 "query: " 前缀
-> e5-base-v2 编码成 768 维向量
-> FAISS 在 2101 万个 passage 向量中找 top-k
-> 返回文档给模型的 <information>
```

它解决的是“怎么从 2101 万个 Wikipedia passage 中快速找相关证据”的问题；它不负责生成答案，也不会被 PPO/GRPO 更新。训练过程中被更新的是 Search-R1 的 actor 模型，e5 检索器通常作为固定外部工具使用。

### 5.3 FAISS Flat：精确向量检索

Flat index 会对 query 向量和所有文档向量做精确匹配。

优点：

- 结果更准确。
- 实现直观。

缺点：

- 文档很多时计算成本高。
- 为了支撑训练中的大量在线检索，最好使用 `--faiss_gpu`。

官方 quick start 使用的就是 wiki-18 + e5 Flat index。

### 5.4 ANN / HNSW：近似向量检索

ANN（Approximate Nearest Neighbor，近似最近邻）牺牲一点精度换速度。文档中提到 HNSW64。

优点：

- CPU 上也能比较快。
- 适合 GPU 不够时使用。

缺点：

- top-k 很小时，可能漏掉最相关文档。
- 对训练效果可能有影响。

### 5.5 在线搜索引擎

项目还支持 Google Search API 和 SerpAPI。

适合场景：

- 想训练通用搜索 agent。
- 需要真实互联网信息。
- 有 API 预算。

限制：

- 有费用和限额。
- 网络稳定性影响训练。
- 返回网页 snippet 的格式和质量更不可控。

## 6. 检索服务如何对外提供能力

`search_r1/search/retrieval_server.py` 使用 FastAPI 启动服务。训练端不会直接读索引文件，而是通过 HTTP 请求检索服务。

请求大致是：

```json
{
  "queries": [
    "What is the capital of France?"
  ],
  "topk": 3,
  "return_scores": true
}
```

返回结果中每个 query 对应若干文档。训练主循环再把文档转换成字符串，塞进 `<information>`。

这种设计有几个好处：

1. 训练代码和检索代码解耦。
2. 检索器可以单独部署、单独换。
3. 多种搜索后端只要统一 `/retrieve` 返回格式即可接入。

## 7. 模型如何学会“调用搜索”

关键逻辑在 `search_r1/llm_agent/generation.py` 的 `LLMGenerationManager`。

它做的事情可以理解成一个循环：

```text
1. 给模型当前上下文。
2. 模型生成一段文本。
3. 如果文本里出现 </search>，截断到 </search>。
4. 如果文本里出现 </answer>，截断到 </answer>。
5. 解析模型动作：
   - <search>...</search> 代表搜索
   - <answer>...</answer> 代表回答结束
   - 其他格式代表非法动作
6. 如果是搜索，请求检索服务。
7. 把搜索结果包装成 <information>...</information>。
8. 拼回上下文，让模型继续生成。
9. 达到最大轮数或模型回答后结束。
```

对应代码入口：

- `_postprocess_responses()`：把生成结果截断到 `</search>` 或 `</answer>`。
- `postprocess_predictions()`：用正则解析 `<search>` 或 `<answer>`。
- `execute_predictions()`：执行搜索动作或结束回答。
- `batch_search()`：向检索服务发送请求。
- `_passages2string()`：把检索结果格式化成 `Doc 1(Title: ...) ...`。

如果模型输出格式非法，环境会给它一段提示：

```text
My previous action is invalid.
If I want to search, I should put the query between <search> and </search>.
If I want to give the final answer, I should put the answer between <answer> and </answer>.
```

这相当于告诉模型“上一步动作无效，请按工具调用协议重试”。

## 8. 训练：PPO / GRPO 在这里扮演什么角色

Search-R1 基于 veRL 训练框架。小白可以先不纠结公式，把强化学习训练理解成：

```text
模型尝试生成一条搜索 + 推理 + 回答轨迹
-> 奖励函数打分
-> 训练算法增加高分轨迹的概率
-> 降低低分或乱格式轨迹的概率
```

### 8.1 Actor

Actor 是正在训练的大模型，例如 Qwen2.5-3B 或 Llama-3.2-3B。它负责生成：

- 思考内容。
- 搜索 query。
- 最终答案。

配置字段通常是：

```text
actor_rollout_ref.model.path
```

### 8.2 Rollout

Rollout 是“让模型实际跑一遍”的过程。Search-R1 的 rollout 不是一次性生成完整答案，而是多轮生成：

```text
生成 -> 搜索 -> 接收信息 -> 再生成 -> 可能再搜索 -> 回答
```

项目使用 vLLM 加速 rollout：

```text
actor_rollout_ref.rollout.name=vllm
```

### 8.3 Critic

Critic 是 PPO 中的价值模型，用来估计当前状态后续能拿到多少奖励。它不直接回答问题，而是帮助训练更稳定。

GRPO 通常可以不依赖传统 critic，而是通过同一问题采样多条回答，在组内比较相对好坏。脚本中可以看到：

```text
algorithm.adv_estimator=gae   # PPO 常用
algorithm.adv_estimator=grpo  # GRPO
```

### 8.4 Ref Policy

Ref Policy 是参考模型，用来限制训练后的模型不要偏离原始模型太远。这个约束通常叫 KL penalty（KL 惩罚）。

直观理解：

- 如果没有约束，模型可能为了拿奖励学出奇怪格式或退化语言。
- KL 约束让它在探索搜索策略时，仍然保持基本语言能力。

相关配置：

```text
algorithm.kl_ctrl.kl_coef=0.001
actor_rollout_ref.actor.use_kl_loss=true
```

### 8.5 state masking

训练脚本里有一个重要配置：

```text
actor_rollout_ref.actor.state_masking=true
algorithm.state_masking.start_state_marker="<information>"
algorithm.state_masking.end_state_marker="</information>"
```

它的意思是：`<information>` 里面的检索结果不是模型自己生成的，而是环境返回的观察。因此训练 actor 时不应该把这部分当作模型需要学习生成的 token。

否则模型可能被错误地训练去“背诵/生成检索文档”，这不是我们想要的。我们想训练的是：

- 什么时候搜。
- 搜什么。
- 如何利用搜到的信息回答。

不是训练模型伪造 `<information>`。

## 9. 奖励函数：模型为什么会按格式搜索并答对题

奖励函数在 `verl/utils/reward_score/` 下。

### 9.1 基础 EM 奖励

`qa_em.py` 中的核心逻辑是：

1. 从模型输出中提取最后一个 `<answer>...</answer>`。
2. 对答案和 golden answers 做标准化：
   - 小写。
   - 去标点。
   - 去冠词。
   - 压缩空白。
3. 如果完全匹配，给 1 分。
4. 否则给较低分或 0 分。

EM 是 Exact Match（精确匹配）。它适合短答案问答，比如人名、地点、年份、实体名。

这里有个读代码时容易困惑的小细节：`extract_solution()` 会取最后一个 `<answer>...</answer>`，而且代码里对匹配数量有特殊判断。这是因为 prompt 里本身包含了示例 `<answer> Beijing </answer>`，完整 decode 后，prompt 示例也会出现在 `solution_str` 里。真正要评分的是模型最后生成的答案，而不是 prompt 里的示例答案。

### 9.2 格式增强奖励

`qa_em_format.py` 更适合 Search-R1，因为它不只看答案，还检查结构。

它会验证轨迹是否符合类似状态机：

```text
<think>
-> <search>
-> <information>
-> <think>
-> ...
-> <answer>
```

训练脚本里可以设置：

```text
reward_model.structure_format_score=0.2
reward_model.final_format_score=0.1
reward_model.retrieval_score=0
```

直观含义：

- 格式正确但答案不对，可以给一点点奖励。
- 最终答案格式存在但不完全正确，也可以给很小奖励。
- 答案正确则给最高奖励。

这对早期训练很重要。因为一开始模型可能连 `<search>`、`<answer>` 都写不规范，如果只有“答案完全正确才给分”，信号太稀疏，模型很难学起来。

## 10. 一条训练样本的完整生命周期

下面用一条 NQ 样本举例。

### 10.1 数据处理阶段

原始数据：

```text
question: "Who wrote the novel ...?"
golden_answers: ["某个作者名"]
```

`nq_search.py` 转成 prompt：

```text
Answer the given question.
You must conduct reasoning inside <think> and </think> first every time you get new information.
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> ...
Question: Who wrote the novel ...?
```

并保存标准答案到：

```text
reward_model.ground_truth.target
```

### 10.2 Rollout 阶段

模型可能先生成：

```text
<think>I need to identify the author of the novel.</think>
<search>novel title author</search>
```

`generation.py` 解析到搜索动作后，请求检索服务。

### 10.3 检索阶段

检索器返回 top-3 文档：

```text
Doc 1(Title: ...)
...
Doc 2(Title: ...)
...
Doc 3(Title: ...)
...
```

环境包装成：

```text
<information>...</information>
```

### 10.4 继续生成

模型看到新信息后继续：

```text
<think>The retrieved passage says the author is ...</think>
<answer>作者名</answer>
```

### 10.5 奖励和更新

奖励函数提取 `<answer>`，和 golden answers 比较。

- 答案正确：高奖励。
- 格式正确但答案错误：低奖励。
- 格式混乱或无答案：0 或很低奖励。

PPO/GRPO 根据奖励更新模型参数。

## 11. 训练脚本中重要配置怎么理解

以 `scripts/nq_hotpotqa/v0.3/train_ppo_format.sh` 为例：

| 配置 | 含义 |
| --- | --- |
| `data.train_files` | 训练 parquet |
| `data.val_files` | 验证 parquet |
| `data.max_start_length` | 初始 prompt 最大长度 |
| `data.max_response_length` | 每轮模型生成最大长度 |
| `data.max_obs_length` | 每次检索结果最大长度 |
| `data.max_prompt_length` | 多轮拼接后的总上下文最大长度 |
| `max_turns` | 最多允许几轮搜索/回答交互 |
| `retriever.url` | 检索服务接口 |
| `retriever.topk` | 每次搜索返回几个文档 |
| `actor_rollout_ref.model.path` | actor/ref 使用的基础模型 |
| `critic.model.path` | critic 使用的模型 |
| `actor_rollout_ref.rollout.n_agent` | 每个问题采样几条轨迹，GRPO 常设更大 |
| `trainer.n_gpus_per_node` | 单节点 GPU 数 |
| `trainer.total_training_steps` | 总训练步数 |
| `trainer.save_freq` | checkpoint 保存频率 |
| `trainer.test_freq` | 验证频率 |

一个重要公式：

```text
max_prompt_length ≈ max_start_length
                  + max_response_length * (max_turns - 1)
                  + max_obs_length * max_turns
```

这解释了为什么 Search-R1 训练很吃上下文长度：每次搜索都会把文档塞回上下文。

## 12. 本地复现时最容易踩的坑

### 12.1 默认训练脚本假设 8 张 GPU

官方脚本里常见：

```text
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
trainer.n_gpus_per_node=8
```

如果本机不是 8 卡，需要改。否则 Ray/vLLM/FSDP 资源分配会出错。

### 12.2 Llama 模型可能需要权限

默认示例可能使用 Llama-3.2-3B。这个模型在 Hugging Face 上可能需要申请访问权限。首次复现建议使用公开的 Qwen2.5-3B，并下载到本地路径：

```text
DATA/models/Qwen2.5-3B
```

训练配置中写本地路径更稳定。

### 12.3 检索器和训练环境最好分开

检索器需要 faiss-gpu、pyserini、FastAPI 等；训练环境需要 vLLM、verl、flash-attn 等。混在一个环境里更容易依赖冲突。

推荐：

- `retriever`：跑检索服务。
- `searchr1`：跑训练。

### 12.4 检索服务必须先启动

训练 rollout 中会请求：

```text
http://127.0.0.1:8000/retrieve
```

如果检索服务没起来，训练不是简单变慢，而是会在工具调用阶段报错。

### 12.5 语料文件名和脚本默认值可能不一致

官方文档里可能写 `wiki-18.jsonl`，本地下载或解压后可能是 `wiki_dump.jsonl`。启动检索服务前要确认实际文件名。

## 13. 如果要换自己的数据集

只要是问答数据，核心是转成 Search-R1 期望的 parquet 格式：

```python
{
    "data_source": "your_dataset_name",
    "prompt": [{
        "role": "user",
        "content": "带搜索协议说明的问题 prompt",
    }],
    "ability": "fact-reasoning",
    "reward_model": {
        "style": "rule",
        "ground_truth": {
            "target": ["标准答案1", "标准答案2"],
        },
    },
    "extra_info": {
        "split": "train",
        "index": 0,
    },
}
```

还需要注意：

1. `data_source` 要被奖励函数支持，否则 `_select_rm_score_fn()` 会报 `NotImplementedError`。
2. 如果答案不是短答案，EM 可能不适合，需要改奖励函数。
3. 如果任务不是开放域问答，而是医学、法律、企业文档问答，检索语料库也要换成对应领域文档。

## 14. 如果要换自己的检索语料

准备自己的 corpus jsonl：

```json
{"id": "0", "contents": "\"文档标题\"\n文档正文"}
```

然后选择检索方式：

1. **BM25**：用 `search_r1/search/build_index.sh` 或 `index_builder.py` 建 Lucene 索引。
2. **Dense retriever**：选择 e5、bge、contriever 等 embedding 模型，编码所有文档并建 FAISS 索引。
3. **ANN**：语料很大但 GPU 不够时，用 HNSW 等近似索引。

换语料后，检索服务启动参数至少要改：

```text
--index_path
--corpus_path
--retriever_name
--retriever_model
```

如果 `/retrieve` 接口返回格式不变，训练主流程通常不用改。

## 15. 这个项目和普通 RAG 的区别

| 对比项 | 普通 RAG | Search-R1 |
| --- | --- | --- |
| 检索时机 | 通常回答前固定检索 | 模型自己决定何时搜索 |
| 检索 query | 通常由原问题或改写器生成 | 模型在推理中生成 |
| 搜索轮数 | 多为固定一次 | 可以多轮 |
| 训练信号 | 常用监督微调或固定 pipeline | 强化学习奖励 |
| 工具调用格式 | 多由系统外部控制 | 模型学习输出 `<search>` |
| 目标 | 利用外部文档回答 | 学会搜索和推理交替进行 |

一句话总结：普通 RAG 更像“系统帮模型查资料”，Search-R1 更像“训练模型自己学会查资料”。

## 16. 推荐阅读顺序

如果是第一次读这个项目，建议按下面顺序：

1. `README.md`：了解官方 quick start。
2. `docs/retriever.md`：理解检索器选择。
3. `scripts/data_process/nq_search.py`：看训练数据长什么样。
4. `search_r1/search/retrieval_server.py`：看检索服务如何返回文档。
5. `search_r1/llm_agent/generation.py`：看搜索工具调用主循环。
6. `verl/utils/reward_score/qa_em_format.py`：看奖励怎么打。
7. `scripts/nq_hotpotqa/v0.3/train_ppo_format.sh`：看完整训练配置。
8. `verl/trainer/main_ppo_format.py`：看训练入口如何组织 worker 和 reward。

读完这 8 个文件，基本就能理解 Search-R1 的实现主线。

## 17. 最小心智模型

最后用一句话把 Search-R1 的实现压缩成一个心智模型：

```text
Search-R1 = 问答数据 + 可调用检索器 + 多轮工具调用 rollout + 答案/格式奖励 + PPO/GRPO 更新大模型
```

它不是简单地给模型塞搜索结果，而是让模型在强化学习中学会“什么时候需要外部知识、如何提出搜索 query、如何吸收搜索结果并继续推理”。
