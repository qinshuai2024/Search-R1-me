# Search-R1 本地复现记录

本文档记录 `/home/qinshuai/work/Search-R1` 的本地复现过程。每一步都包含“做什么、为什么做、如何验证、当前结果”，方便中断后继续。

## 复现结论

截至 2026-06-16，本仓库已经完成“基本复现”：

- 已准备 `searchr1` 训练环境和 `retriever` 检索环境。
- 已下载并本地化 `Qwen/Qwen2.5-3B`。
- 已下载 wiki-18 e5 FAISS 索引、Wikipedia 语料和 e5 retriever 模型。
- 已生成 NQ Search 的 `train.parquet` / `test.parquet`。
- 已启动过本地检索服务，并验证 `/retrieve` 返回正确 JSON。
- 已跑通 4 卡 PPO smoke run：完成 1 个训练 step、完成最终 validation、进程 exit code 为 0。
- 进一步完成了 20-step 中型试跑，确认更长步数训练和多数据集验证都能继续跑通。

这不是完整训练完成，而是确认“从数据、检索、rollout 到 PPO 更新”的主链路已经跑通。完整训练需要在此基础上扩大 batch、训练步数和验证设置。

## 复现资产清单

换机器复现时，需要明确区分两类东西：

1. 可以通过脚本重新安装/生成的环境。
2. 体积较大、下载慢、建议直接搬运或提前缓存的模型与数据资产。

本次实际复现依赖的本地资产如下。

| 类型 | 路径 | 来源/生成方式 | 是否必须 | 备注 |
| --- | --- | --- | --- | --- |
| 基座模型 | `DATA/models/Qwen2.5-3B` | `Qwen/Qwen2.5-3B` | 必须 | PPO actor、critic、ref、vLLM rollout 都使用它。 |
| 检索 encoder | `DATA/models/e5-base-v2` | `intfloat/e5-base-v2` | 必须 | 检索服务用来编码 query。 |
| FAISS 索引分片 | `DATA/wiki18_e5/part_aa`, `DATA/wiki18_e5/part_ab` | `PeterJinGo/wiki-18-e5-index` | 可重新下载 | 用于拼接 `e5_Flat.index`。 |
| FAISS 索引 | `DATA/wiki18_e5/e5_Flat.index` | `cat part_* > e5_Flat.index` | 必须 | 约 64.6GB，单张 48GB A6000 放不进显存，当前放 CPU/RAM。 |
| Wikipedia 压缩语料 | `DATA/wiki18_e5/wiki-18.jsonl.gz` | `PeterJinGo/wiki-18-corpus` | 可重新下载 | 解压后实际是 tar archive。 |
| Wikipedia JSONL | `DATA/wiki18_e5/wiki_dump.jsonl` | 从 `wiki-18.jsonl` tar 中解出 | 必须 | 检索服务返回 passage 的 corpus。 |
| NQ Search 数据 | `data/nq_search/train.parquet`, `data/nq_search/test.parquet` | `scripts/data_process/nq_search.py` | smoke run 必须 | 训练 smoke run 使用。 |
| NQ+HotpotQA 混合数据 | `data/nq_hotpotqa_train/train.parquet`, `data/nq_hotpotqa_train/test.parquet` | `PeterJinGo/nq_hotpotqa_train` 或本仓库 merge 脚本 | 当前全量训练必须 | 当前后台训练使用；验证集覆盖 7 个数据源。 |
| flash-attn wheel | `DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl` | GitHub release | 强烈建议缓存 | 避免 `pip install flash-attn` 访问 GitHub 超时。 |

如果要直接把资产拷到另一台机器，最小集合建议是：

```text
DATA/models/Qwen2.5-3B
DATA/models/e5-base-v2
DATA/wiki18_e5/e5_Flat.index
DATA/wiki18_e5/wiki_dump.jsonl
DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl
data/nq_search
data/nq_hotpotqa_train
```

如果另一台机器网络好，也可以不搬这些资产，直接运行：

```bash
bash scripts/prepare_reproduction_assets.sh
```

该脚本会下载/生成上表中的模型、索引、语料、parquet 数据和 flash-attn wheel。

## 环境脚本入口

本仓库已新增环境安装脚本：

```bash
bash scripts/setup_searchr1_envs.sh
```

脚本会做这些事：

- 创建 `searchr1` 环境，默认 Python 3.9。
- 创建 `retriever` 环境，默认 Python 3.10。
- 安装训练所需的 PyTorch 2.4.0、vLLM 0.6.3、veRL/Search-R1 依赖、flash-attn。
- 安装检索所需的 PyTorch 2.4.0、FAISS GPU、transformers、datasets、FastAPI、uvicorn、pyserini。
- 做关键包导入验证。

注意：脚本会优先安装本地 flash-attn wheel。如果 wheel 不存在，它会先用 `curl -L --retry ...` 下载固定版本 wheel，再从本地安装，避免 `pip install flash-attn` 自动访问 GitHub 时超时。因此推荐顺序是：

```bash
bash scripts/setup_searchr1_envs.sh
bash scripts/prepare_reproduction_assets.sh
```

如果 GitHub 访问受限，先在本地电脑下载 wheel，再上传到服务器的 `DATA/wheels/` 目录，之后重跑环境脚本即可。

## 新机器最短复现流程

在另一台机器上，如果仓库代码已经 clone 好，推荐按下面顺序执行：

```bash
cd /path/to/Search-R1

# 1. 安装训练环境和检索环境
bash scripts/setup_searchr1_envs.sh

# 2. 下载/生成模型、检索索引、语料和 parquet 数据
bash scripts/prepare_reproduction_assets.sh

# 3. 启动检索器。GPU 编号按机器实际情况调整。
CUDA_VISIBLE_DEVICES=0 \
/path/to/anaconda3/envs/retriever/bin/python -u search_r1/search/retrieval_server.py \
  --index_path DATA/wiki18_e5/e5_Flat.index \
  --corpus_path DATA/wiki18_e5/wiki_dump.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model DATA/models/e5-base-v2

# 4. 另开终端，先跑 1-step smoke run，确认主链路能通。
# 具体命令见本文档“10. 跑 PPO smoke run”。

# 5. smoke run 成功后，再运行完整训练脚本。
bash scripts/run_full_4gpu_qwen25_3b.sh
```

如果是“复制资产”而不是“重新下载资产”，第 2 步可以改成把上一节列出的 `DATA/` 和 `data/` 目录复制到新机器，然后运行下面命令检查：

```bash
ls -lh DATA/models/Qwen2.5-3B/config.json
ls -lh DATA/models/e5-base-v2/config.json
ls -lh DATA/wiki18_e5/e5_Flat.index DATA/wiki18_e5/wiki_dump.jsonl
ls -lh data/nq_search/train.parquet data/nq_search/test.parquet
ls -lh data/nq_hotpotqa_train/train.parquet data/nq_hotpotqa_train/test.parquet
```

## 从零复现手册

本节是给另一台机器重新复现用的“直接执行版”。后面的“执行日志”保留本机实际踩坑过程和验证记录。

### 0. 机器和磁盘要求

建议配置：

- Linux + NVIDIA GPU。
- 至少 4 张 48GB 级别 GPU 用于 3B 模型 PPO smoke run；更完整的训练建议 8 张 GPU。
- 磁盘建议至少预留 `220GB`，更稳妥是 `300GB+`。
- 内存建议 `128GB+`，因为当前可用方案让 FAISS flat index 留在 CPU/RAM。

本次实际占用大致如下：

| 内容 | 路径 | 大小 |
| --- | --- | ---: |
| Qwen2.5-3B | `DATA/models/Qwen2.5-3B` | 约 5.8GB |
| e5 retriever 模型 | `DATA/models/e5-base-v2` | 约 1GB 级别 |
| wiki-18 下载分片和语料中间文件 | `DATA/wiki18_e5` | 约 150GB+ |
| NQ parquet | `data/nq_search` | 约 12MB |
| flash-attn wheel | `DATA/wheels` | 约 100MB 级别 |

如果磁盘紧张，确认 `e5_Flat.index` 和 `wiki_dump.jsonl` 可用后，可以考虑删除中间文件 `part_aa`、`part_ab`、`wiki-18.jsonl.gz`、`wiki-18.jsonl` 和解包出的深层目录；但本次为可追溯没有删除。

### 1. 设定路径变量

进入仓库根目录：

```bash
cd /home/qinshuai/work/Search-R1
export ROOT=$PWD
mkdir -p DATA/models DATA/wiki18_e5 DATA/wheels data/nq_search
```

如果 Hugging Face 主站访问不稳定，建议统一使用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 2. 创建 conda 环境

推荐直接运行脚本：

```bash
bash scripts/setup_searchr1_envs.sh
```

下面保留手工命令，方便脚本失败时逐步排查。

本仓库建议拆成两个环境：

- `searchr1`：训练、veRL、vLLM、PPO。
- `retriever`：FAISS、e5 encoder、FastAPI 检索服务。

创建环境：

```bash
conda create -n searchr1 python=3.9 -y
conda create -n retriever python=3.10 -y
```

安装训练环境。注意：`requirements.txt` 里包含 `flash-attn`，如果直接 `pip install -e .`，可能触发在线下载 flash-attn 并超时。脚本中采用的是“先装核心依赖，再 `pip install -e . --no-deps`，最后装本地 flash-attn wheel”的方式。手工安装时也建议这样做。

```bash
conda run -n searchr1 pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
conda run -n searchr1 pip install vllm==0.6.3
grep -vE '^(flash-attn|vllm)([<=>].*)?$' requirements.txt > /tmp/searchr1_requirements_without_flash_vllm.txt
conda run -n searchr1 pip install -r /tmp/searchr1_requirements_without_flash_vllm.txt
conda run -n searchr1 pip install -e . --no-deps
conda run -n searchr1 pip install wandb
```

安装检索环境：

```bash
conda install -n retriever pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 faiss-gpu=1.8.0 -c pytorch -c nvidia -y
conda run -n retriever pip install transformers datasets pyserini uvicorn fastapi
```

验证训练环境：

```bash
conda run -n searchr1 python - <<'PY'
import torch, transformers, wandb
import verl
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available(), "device_count", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("wandb", wandb.__version__)
print("verl", verl.__file__)
PY
```

验证检索环境：

```bash
conda run -n retriever python - <<'PY'
import torch, faiss, transformers, datasets, fastapi, uvicorn
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available(), "device_count", torch.cuda.device_count())
print("faiss", faiss.__version__)
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("fastapi", fastapi.__version__)
print("uvicorn", uvicorn.__version__)
PY
```

注意：某些受限执行环境里，短命令可能看不到 CUDA，但真实主机进程能看到 GPU。遇到这种情况，以 `nvidia-smi` 和实际长进程验证为准。

### 3. 安装 flash-attn

官方命令可能会因为访问 GitHub release wheel 超时失败：

```bash
conda run -n searchr1 pip install flash-attn --no-build-isolation
```

本次成功方式是手动下载 wheel 再安装。该 wheel 适配 Python 3.9、Torch 2.4、CUDA 12、Linux x86_64：

```bash
mkdir -p DATA/wheels
curl -L --fail --retry 10 --retry-delay 10 --connect-timeout 60 --max-time 1800 \
  -o DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl'

conda run -n searchr1 pip install \
  DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl
```

验证：

```bash
conda run -n searchr1 python - <<'PY'
import flash_attn, torch
print("flash_attn", flash_attn.__version__)
print("torch", torch.__version__, torch.version.cuda)
PY
```

### 4. 下载 Qwen2.5-3B 到本地

推荐本地化模型，避免 Ray/vLLM 多 worker 反复访问远端：

```bash
HF_ENDPOINT=https://hf-mirror.com \
conda run -n searchr1 huggingface-cli download Qwen/Qwen2.5-3B \
  --local-dir DATA/models/Qwen2.5-3B \
  --local-dir-use-symlinks False
```

验证：

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
conda run -n searchr1 python - <<'PY'
from transformers import AutoConfig, AutoTokenizer
path = "DATA/models/Qwen2.5-3B"
cfg = AutoConfig.from_pretrained(path)
tok = AutoTokenizer.from_pretrained(path)
print(cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size)
print(type(tok).__name__, tok.vocab_size)
PY
```

预期输出类似：

```text
qwen2 36 2048
Qwen2TokenizerFast 151665
```

### 5. 下载 wiki-18 e5 索引和语料

下载官方脚本需要的索引分片和语料：

```bash
HF_ENDPOINT=https://hf-mirror.com \
conda run -n searchr1 python scripts/download.py --save_path DATA/wiki18_e5
```

拼接 FAISS index：

```bash
cat DATA/wiki18_e5/part_* > DATA/wiki18_e5/e5_Flat.index
```

解压语料。注意：`wiki-18.jsonl.gz` 解压后得到的是 tar archive，不是直接 JSONL：

```bash
gzip -dk DATA/wiki18_e5/wiki-18.jsonl.gz
file DATA/wiki18_e5/wiki-18.jsonl
tar -xf DATA/wiki18_e5/wiki-18.jsonl -C DATA/wiki18_e5
mv DATA/wiki18_e5/data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl \
  DATA/wiki18_e5/wiki_dump.jsonl
```

验证文件大小和 JSONL：

```bash
ls -lh DATA/wiki18_e5/e5_Flat.index DATA/wiki18_e5/wiki_dump.jsonl
python - <<'PY'
import json
with open("DATA/wiki18_e5/wiki_dump.jsonl", "r", encoding="utf-8") as f:
    obj = json.loads(next(f))
print(obj.keys())
PY
```

本次实际结果：

```text
e5_Flat.index   64559075373 bytes
wiki_dump.jsonl 14393573105 bytes
dict_keys(['contents', 'id'])
```

### 6. 生成 NQ Search 数据

```bash
mkdir -p data/nq_search
HF_ENDPOINT=https://hf-mirror.com \
conda run -n searchr1 python scripts/data_process/nq_search.py --local_dir data/nq_search
```

验证：

```bash
conda run -n searchr1 python - <<'PY'
import pandas as pd
for split in ["train", "test"]:
    path = f"data/nq_search/{split}.parquet"
    df = pd.read_parquet(path)
    print(split, len(df), list(df.columns))
PY
```

本次实际结果：

```text
train 79168
test 3610
columns: ['id', 'question', 'golden_answers', 'data_source', 'prompt', 'ability', 'reward_model', 'extra_info']
```

### 7. 下载 e5 retriever 模型

```bash
HF_ENDPOINT=https://hf-mirror.com \
conda run -n retriever hf download intfloat/e5-base-v2 \
  --local-dir DATA/models/e5-base-v2 \
  --local-dir-use-symlinks False
```

如果最后出现 brotli 解码相关错误，但 `config.json`、tokenizer、`model.safetensors` 或 `pytorch_model.bin` 已经完整存在，可以先做离线加载验证：

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
conda run -n retriever python - <<'PY'
from transformers import AutoConfig, AutoTokenizer, AutoModel
path = "DATA/models/e5-base-v2"
cfg = AutoConfig.from_pretrained(path)
tok = AutoTokenizer.from_pretrained(path)
model = AutoModel.from_pretrained(path)
print(cfg.model_type, cfg.hidden_size)
print(type(tok).__name__, tok.vocab_size)
print(type(model).__name__)
PY
```

### 8. 启动检索服务

不推荐单卡加 `--faiss_gpu`，因为 `e5_Flat.index` 约 64.6GB，单张 A6000 48GB 放不下。实际可用方案是：FAISS index 留在 CPU/RAM，e5 encoder 使用 GPU。

启动命令：

```bash
CUDA_VISIBLE_DEVICES=5 \
/home/qinshuai/anaconda3/envs/retriever/bin/python -u search_r1/search/retrieval_server.py \
  --index_path DATA/wiki18_e5/e5_Flat.index \
  --corpus_path DATA/wiki18_e5/wiki_dump.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model DATA/models/e5-base-v2
```

如果想放到后台：

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=5 \
nohup /home/qinshuai/anaconda3/envs/retriever/bin/python -u search_r1/search/retrieval_server.py \
  --index_path DATA/wiki18_e5/e5_Flat.index \
  --corpus_path DATA/wiki18_e5/wiki_dump.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model DATA/models/e5-base-v2 \
  > logs/retrieval_server.log 2>&1 &
```

验证 API：

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote The Hobbit?"],"topk":3,"return_scores":true}'
```

返回应包含 JSON，且结果中能看到 `J. R. R. Tolkien` 相关 passage。

停止检索服务：

```bash
ps -ef | grep retrieval_server.py | grep -v grep
kill <PID>
```

### 9. 检查 NCCL 多卡通信

当前机器默认 NCCL 通信路径会卡住，表现为 veRL FSDP 初始化时 `BROADCAST` timeout。建议在正式训练前先跑最小 NCCL 测试。

本仓库已新增：

```text
scripts/debug_nccl.py
```

原始测试：

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 \
/home/qinshuai/anaconda3/envs/searchr1/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

如果卡住，使用规避参数：

```bash
NCCL_DEBUG=INFO NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
/home/qinshuai/anaconda3/envs/searchr1/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

本次确认：加 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 后，4 卡 `all_reduce` 和大 `broadcast` 正常完成。

### 10. 跑 PPO smoke run

前置条件：

- 检索服务已经启动在 `http://127.0.0.1:8000/retrieve`。
- 选择 4 张空闲 GPU，例如 `1,2,3,4`。
- 加上 NCCL 规避参数。

成功跑通的 1-step smoke run：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
PYTHONUNBUFFERED=1 \
VLLM_ATTENTION_BACKEND=XFORMERS \
/home/qinshuai/anaconda3/envs/searchr1/bin/python -m verl.trainer.main_ppo \
  data.train_files=data/nq_search/train.parquet \
  data.val_files=data/nq_search/test.parquet \
  data.train_data_num=8 \
  data.val_data_num=4 \
  data.train_batch_size=4 \
  data.val_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=128 \
  data.max_start_length=512 \
  data.max_obs_length=256 \
  actor_rollout_ref.model.path=$PWD/DATA/models/Qwen2.5-3B \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size=4 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=4 \
  actor_rollout_ref.rollout.n_agent=1 \
  actor_rollout_ref.rollout.temperature=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.state_masking=true \
  critic.model.path=$PWD/DATA/models/Qwen2.5-3B \
  critic.model.enable_gradient_checkpointing=true \
  critic.model.use_remove_padding=True \
  critic.ppo_mini_batch_size=4 \
  critic.ppo_micro_batch_size=4 \
  critic.model.fsdp_config.param_offload=true \
  critic.model.fsdp_config.grad_offload=true \
  critic.model.fsdp_config.optimizer_offload=true \
  trainer.logger=['console'] \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.project_name=Search-R1 \
  trainer.experiment_name=nq-search-r1-ppo-qwen2.5-3b-smoke \
  trainer.total_epochs=1 \
  trainer.total_training_steps=1 \
  trainer.default_local_dir=verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-smoke \
  max_turns=2 \
  retriever.url=http://127.0.0.1:8000/retrieve \
  retriever.topk=3
```

成功标志：

```text
After building vllm rollout
epoch 0, step 1
ACTIVE_TRAJ_NUM: [4, 4, 4, 4]
step:1 - ... timing_s/step:94.600 ...
Final validation metrics: {'val/test_score/nq': 0.0}
step:2 - val/test_score/nq:0.000
```

说明：

- `val/test_score/nq=0.0` 对极小 smoke run 正常，不代表复现失败。
- `trainer.save_freq=-1` 表示不保存 checkpoint，因此没有输出 checkpoint 目录是预期现象。
- 如果 4 卡 FSDP 传 `ppo_micro_batch_size=1`，veRL 会再除以 world size，导致 micro batch 变成 0；所以这里传 `4`。

### 11. 从 smoke run 过渡到完整训练

官方 `train_ppo.sh` 默认接近如下设置：

```text
data.train_batch_size=512
data.val_batch_size=256
data.max_prompt_length=4096
data.max_response_length=500
data.max_start_length=2048
data.max_obs_length=500
trainer.n_gpus_per_node=8
trainer.total_training_steps=1005
trainer.save_freq=100
trainer.test_freq=50
```

本机不能原样使用官方 8 卡脚本，因为当前机器只有 GPU `0-6`，且部分 GPU 被其他用户占用。建议迁移顺序：

1. 先用上面的 1-step smoke run。
2. 再跑 10-20 steps，并记录平均 `timing_s/step`。
3. 确认显存稳定、检索服务稳定后，再逐步增大：
   - `data.train_data_num`
   - `data.train_batch_size`
   - `data.max_response_length`
   - `trainer.total_training_steps`
4. 最后再打开 checkpoint 保存和周期验证：

```text
trainer.save_freq=100
trainer.test_freq=50
```

按本次 smoke run 实测，1 个 step 约 `94.6s`。如果粗略按 `1005` steps 线性估算，大约 `26.4` 小时。但完整配置的 batch、上下文长度和验证都更重，实际可能是 1-数天级别。建议用 10-20 steps 的中型试跑重新估算。

### 12. 常见问题和处理

#### Hugging Face 主站超时

现象：

```text
huggingface.co 443 timeout
Network is unreachable
```

处理：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

并在下载命令前加 `HF_ENDPOINT=https://hf-mirror.com`。

#### flash-attn 下载失败

现象：

- `pip install flash-attn --no-build-isolation` 访问 GitHub wheel 超时。

处理：

- 用 `curl -L --retry ...` 手动下载 wheel。
- 再用 `pip install 本地.whl` 安装。

#### `--faiss_gpu` OOM

现象：

```text
StandardGpuResources: alloc fail ... size 64559075328 bytes
cudaMalloc error out of memory
```

原因：

- 单张 48GB GPU 放不下 64.6GB flat index。

处理：

- 不加 `--faiss_gpu`，让 FAISS index 留在 CPU/RAM，e5 encoder 仍用 GPU。

#### PPO 卡在 `critic_init_model` 后 NCCL timeout

现象：

```text
WorkNCCL(... OpType=BROADCAST ... Timeout(ms)=600000)
```

处理：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
```

并先用 `scripts/debug_nccl.py` 验证多卡 collective。

#### `ZeroDivisionError: integer division or modulo by zero`

位置：

```text
verl/workers/critic/dp_critic.py
assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size == 0
```

原因：

- FSDP worker 会将 micro batch size 除以 data parallel world size。
- 4 卡时传 `critic.ppo_micro_batch_size=1` 会变成 `0`。

处理：

- 4 卡 smoke run 传 `critic.ppo_micro_batch_size=4`。
- 同理 actor/ref/rollout 相关 micro batch 也至少按 world size 设置。

#### `/retrieve` 在 `return_scores=false` 时 500

这是本次发现的非阻断问题：

- `search_r1/search/retrieval_server.py` 的 endpoint 总是写成 `results, scores = retriever.batch_search(...)`。
- 但 `return_score=False` 时 `batch_search` 只返回 `results`。
- 训练代码使用 `return_scores=true`，不影响本次 smoke run。

### 13. 快速检查清单

复现前检查：

```bash
nvidia-smi
df -h .
conda env list
```

数据文件检查：

```bash
ls -lh DATA/models/Qwen2.5-3B
ls -lh DATA/models/e5-base-v2
ls -lh DATA/wiki18_e5/e5_Flat.index DATA/wiki18_e5/wiki_dump.jsonl
ls -lh data/nq_search/train.parquet data/nq_search/test.parquet
```

检索服务检查：

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote The Hobbit?"],"topk":1,"return_scores":true}'
```

训练前检查：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
/home/qinshuai/anaconda3/envs/searchr1/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

## 复现目标

- 启动本地检索服务：`http://127.0.0.1:8000/retrieve`
- 准备 NQ Search 训练/验证数据：`data/nq_search/train.parquet` 和 `data/nq_search/test.parquet`
- 使用 `verl.trainer.main_ppo` 跑一个 PPO smoke run
- 优先使用 `Qwen/Qwen2.5-3B`，避免 Llama gated model 权限问题

## 仓库结构判断

Search-R1 基于 veRL，把大模型推理过程中的 `<search>...</search>` 作为工具调用，训练模型在推理和检索之间交替行动。

复现时有两个相互独立的运行部分：

1. `retriever` 环境：加载 Wikipedia 语料和 FAISS 索引，通过 FastAPI 对外提供检索接口。
2. `searchr1` 环境：运行 veRL PPO/GRPO 训练，在 rollout 阶段请求检索接口。

关键文件：

- `README.md`：官方安装和 quick start。
- `retrieval_launch.sh`：检索服务启动脚本模板。
- `train_ppo.sh`：PPO 训练入口模板。
- `train_grpo.sh`：GRPO 训练入口模板。
- `scripts/download.py`：下载 wiki-18 e5 索引分片和语料。
- `scripts/data_process/nq_search.py`：把 NQ 数据转换为训练需要的 parquet。

需要注意的脚本默认值：

- `train_ppo.sh` 默认使用 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 和 `trainer.n_gpus_per_node=8`，但当前机器只有 GPU `0-6`。
- `train_grpo.sh` 定义了 `DATA_DIR='data/nq_search'`，但命令中使用 `$TRAIN_DATA_DIR` 和 `$TEST_DATA_DIR`，直接运行会找不到数据路径。

## 当前环境快照

记录日期：2026-06-14。

- 工作目录：`/home/qinshuai/work/Search-R1`
- Shell：`bash`
- 默认 Python：`Python 3.11.7`
- 工作区所在磁盘：总量约 `29T`，可用约 `5.2T`
- 初始状态下没有 `DATA/` 和 `data/` 目录
- 当前 git 状态：
  - `AGENTS.md`：用户侧未跟踪文件，不修改
  - `docs/reproduction_search_r1.md`：本复现记录

## GPU 状态

`nvidia-smi` 能读取到 7 张 NVIDIA RTX A6000，每张约 48GB。

初始观察：

| GPU | 显存 | 状态 |
| --- | --- | --- |
| 0 | 49140 MiB | 约 2810 MiB 被占用 |
| 1 | 49140 MiB | 空闲 |
| 2 | 49140 MiB | 空闲 |
| 3 | 49140 MiB | 空闲 |
| 4 | 49140 MiB | 空闲 |
| 5 | 49140 MiB | 空闲 |
| 6 | 49140 MiB | 约 31887 MiB 被占用，利用率高 |

2026-06-14 16:07 更新：

- GPU 0：约 43145 MiB 被占用
- GPU 1：约 47862 MiB 被占用
- GPU 2/3/4/5：基本空闲
- GPU 6：约 31887 MiB 被占用，100% 利用率

最近一次检查：

```text
0, NVIDIA RTX A6000, 48423/49140 MiB, 0%
1, NVIDIA RTX A6000, 47862/49140 MiB, 0%
2, NVIDIA RTX A6000, 5422/49140 MiB, 30%
3, NVIDIA RTX A6000, 402/49140 MiB, 20%
4, NVIDIA RTX A6000, 4/49140 MiB, 0%
5, NVIDIA RTX A6000, 4/49140 MiB, 0%
6, NVIDIA RTX A6000, 31887/49140 MiB, 100%
```

当前建议：

- 检索服务优先用 GPU 5。
- 训练 smoke run 优先考虑 GPU 4/5 或等待 GPU 2/3 更空。
- 不能原样使用 8 卡训练脚本。

补充说明：在当前 Codex 命令执行上下文中，`torch.cuda.is_available()` 返回 `False`，并伴随 `Can't initialize NVML` 警告；但 `nvidia-smi` 可以正常读取 GPU。这说明需要在后续实际长进程中再次验证 CUDA 可见性，不能仅凭该短命令判断机器没有 GPU。

## 是否需要下载 Qwen2.5-3B 到本地

建议下载到本地，推荐路径：

```bash
DATA/models/Qwen2.5-3B
```

原因：

- Ray/vLLM 多 worker 训练时，如果直接写 Hugging Face 模型 ID，多个进程可能反复触发懒加载。
- 本地路径更稳定，失败重跑时不依赖 Hugging Face cache 的隐式状态。
- Qwen2.5-3B 是公开模型，比默认 Llama-3.2-3B 更适合作为首次复现目标。
- 后续训练命令可以明确写：

```bash
actor_rollout_ref.model.path=$PWD/DATA/models/Qwen2.5-3B
critic.model.path=$PWD/DATA/models/Qwen2.5-3B
```

## 执行日志

### Step 1：分析仓库

状态：已完成。

目的：

- 找到官方复现路径。
- 确认检索、数据处理、训练入口。
- 找出与当前机器冲突的默认配置。

结论：

- quick start 顺序是：下载 wiki-18 索引和语料 -> 处理 NQ 数据 -> 启动本地检索服务 -> 启动 PPO 训练。
- 本机不能原样跑 8 GPU 配置。
- 首次复现建议用 Qwen2.5-3B，而不是默认 Llama。

### Step 2：创建复现记录文档

状态：已完成，并持续更新。

目的：

- 记录每一步命令和结果。
- 记录失败点和绕行方案。
- 保证中断后可继续。

### Step 3：准备 conda 环境

状态：部分完成。

目的：

- `searchr1` 用于训练。
- `retriever` 用于本地检索服务。

已执行并完成：

```bash
conda create -n searchr1 python=3.9
conda create -n retriever python=3.10
conda run -n searchr1 pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
conda run -n searchr1 pip install vllm==0.6.3
conda run -n searchr1 pip install -e .
conda run -n searchr1 pip install wandb
conda install -n retriever pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 faiss-gpu=1.8.0 -c pytorch -c nvidia
conda run -n retriever pip install transformers datasets pyserini uvicorn fastapi
```

训练环境验证：

```text
torch 2.4.0+cu121
transformers 4.47.1
vllm dev
wandb 0.26.1
verl /home/qinshuai/work/Search-R1/verl/__init__.py
```

检索环境验证：

```text
torch 2.4.0
faiss 1.8.0
transformers 5.12.0
datasets 5.0.0
fastapi 0.136.3
uvicorn 0.49.0
```

已解决的问题：

#### flash-attn

最初用官方命令安装失败：

```bash
conda run -n searchr1 pip install flash-attn --no-build-isolation
```

失败原因不是本地编译错误，而是 pip/安装脚本访问 GitHub release wheel 时连接超时或远端关闭。

后来直接用 `curl -L` 下载同一个 wheel 成功：

```bash
mkdir -p DATA/wheels
curl -L --fail --retry 10 --retry-delay 10 --connect-timeout 60 --max-time 1800 \
  -o DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl'
```

本地安装：

```bash
conda run -n searchr1 pip install \
  DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl
```

验证：

```text
flash_attn 2.8.3.post1
torch 2.4.0+cu121
CUDA available: True
```

说明：

- 这个 wheel 匹配当前训练环境：Python 3.9、Torch 2.4、CUDA 12、Linux x86_64。
- 服务器并非完全不能访问 GitHub；pip 直装时连接/读超时，`curl -L` 带较长超时和重试后成功。

### Step 4：下载本地模型

状态：已完成。

目的：

- 把 `Qwen/Qwen2.5-3B` 固定到本地路径，供训练脚本稳定引用。

先尝试 Hugging Face 主站，失败：

```text
huggingface.co 可以解析，但 443 端口连接超时 / Network is unreachable
```

因此切换到镜像端点：

```bash
mkdir -p DATA/models
HF_ENDPOINT=https://hf-mirror.com conda run -n searchr1 huggingface-cli download Qwen/Qwen2.5-3B \
  --local-dir DATA/models/Qwen2.5-3B \
  --local-dir-use-symlinks False
```

结果：

```text
DATA/models/Qwen2.5-3B
目录大小约 5.8G
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
```

离线轻量验证通过：

```text
qwen2 36 2048
Qwen2TokenizerFast 151665
```

### Step 5：下载 wiki-18 e5 索引和语料

状态：已完成。

目的：

- 准备本地 dense retriever 需要的 FAISS index 和 Wikipedia corpus。

使用同一个 Hugging Face 镜像端点下载：

```bash
mkdir -p DATA/wiki18_e5
HF_ENDPOINT=https://hf-mirror.com conda run -n searchr1 python scripts/download.py --save_path DATA/wiki18_e5
```

下载结果：

```text
part_aa            42949672960 bytes
part_ab            21609402413 bytes
wiki-18.jsonl.gz    5123307260 bytes
```

拼接索引：

```bash
cat DATA/wiki18_e5/part_* > DATA/wiki18_e5/e5_Flat.index
```

精确校验：

```text
part_aa + part_ab == e5_Flat.index
42949672960 + 21609402413 == 64559075373
```

语料处理：

```bash
gzip -dk DATA/wiki18_e5/wiki-18.jsonl.gz
file DATA/wiki18_e5/wiki-18.jsonl
tar -xf DATA/wiki18_e5/wiki-18.jsonl -C DATA/wiki18_e5
mv DATA/wiki18_e5/data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl \
  DATA/wiki18_e5/wiki_dump.jsonl
```

注意：

- `gzip -d` 之后得到的 `wiki-18.jsonl` 实际是 tar archive，不是直接可读 JSONL。
- 真正的 JSONL 是 tar 包内部的 `wiki_dump.jsonl`。
- 检索服务后续应使用：

```bash
--corpus_path DATA/wiki18_e5/wiki_dump.jsonl
```

最终验证：

```text
e5_Flat.index      64559075373 bytes
wiki_dump.jsonl    14393573105 bytes
第一行 JSON keys: ['contents', 'id']
```

### Step 6：处理 NQ 数据

状态：已完成。

目的：

- 将 `RUC-NLPIR/FlashRAG_datasets` 中的 NQ 数据转换成 veRL 训练需要的 parquet 格式。

执行命令：

```bash
mkdir -p data/nq_search
HF_ENDPOINT=https://hf-mirror.com conda run -n searchr1 python scripts/data_process/nq_search.py --local_dir data/nq_search
```

验证：

```text
train.parquet 10954794 bytes
test.parquet    597898 bytes
train rows: 79168
test rows: 3610
columns: ['id', 'question', 'golden_answers', 'data_source', 'prompt', 'ability', 'reward_model', 'extra_info']
```

### Step 7：启动并验证检索服务

状态：已完成，服务当前运行中。

目的：

- 启动本地检索 API。
- 确认训练进程能通过 HTTP 调用检索结果。

额外准备：

```bash
HF_ENDPOINT=https://hf-mirror.com conda run -n retriever hf download intfloat/e5-base-v2 \
  --local-dir DATA/models/e5-base-v2
```

说明：

- `retriever` 环境里的 `huggingface-cli` 已废弃，需使用 `hf download`。
- 下载最后因 brotli 解码错误退出，但检索服务需要的 `config.json`、tokenizer、`model.safetensors` 和 `pytorch_model.bin` 已完整下载。
- 离线加载 `DATA/models/e5-base-v2` 验证通过。

失败尝试：

```bash
CUDA_VISIBLE_DEVICES=5 /home/qinshuai/anaconda3/envs/retriever/bin/python -u search_r1/search/retrieval_server.py \
  --index_path DATA/wiki18_e5/e5_Flat.index \
  --corpus_path DATA/wiki18_e5/wiki_dump.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model DATA/models/e5-base-v2 \
  --faiss_gpu
```

结果：

```text
StandardGpuResources: alloc fail ... size 64559075328 bytes
cudaMalloc error out of memory
```

原因：

- `--faiss_gpu` 会把 64.6GB flat index 搬到 GPU。
- 当前只给进程暴露一张 A6000 48GB，因此单卡放不下该 flat index。
- 官方 GPU flat retriever 更适合多 GPU 可见、自动 shard 的场景。

实际可用启动命令：

```bash
CUDA_VISIBLE_DEVICES=5 /home/qinshuai/anaconda3/envs/retriever/bin/python -u search_r1/search/retrieval_server.py \
  --index_path DATA/wiki18_e5/e5_Flat.index \
  --corpus_path DATA/wiki18_e5/wiki_dump.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model DATA/models/e5-base-v2
```

这里不加 `--faiss_gpu`：

- FAISS flat index 留在 CPU/RAM。
- e5 encoder 仍会使用 GPU 5。
- GPU 5 约占用 834 MiB。

服务启动日志：

```text
Started server process
Application startup complete.
Uvicorn running on http://0.0.0.0:8000
```

验证请求：

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote The Hobbit?"],"topk":3,"return_scores":true}'
```

验证结果：

- 返回 JSON。
- 返回 3 条 passage 和 score。
- `Who wrote The Hobbit?` 的返回中包含 `J. R. R. Tolkien`。

注意：

- 普通沙箱里的 `curl` 连接本地 8000 端口失败。
- 提升权限执行同一请求成功，说明本地服务本身可用，但不同命令上下文存在网络命名空间隔离。

### Step 8：PPO smoke run

目的：

- 不追求完整训练，先验证训练入口、模型加载、检索调用、rollout 和保存路径能跑通。

建议调整：

- 不使用默认 8 GPU。
- 使用本地 Qwen2.5-3B 路径。
- smoke run 可以临时关闭 WandB：`trainer.logger=[]`。
- 根据可用 GPU 调小 `trainer.n_gpus_per_node` 和 batch size。

第一次 4 卡 smoke run：

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 PYTHONUNBUFFERED=1 VLLM_ATTENTION_BACKEND=XFORMERS \
  /home/qinshuai/anaconda3/envs/searchr1/bin/python -m verl.trainer.main_ppo \
  data.train_files=data/nq_search/train.parquet \
  data.val_files=data/nq_search/test.parquet \
  data.train_data_num=8 \
  data.val_data_num=4 \
  data.train_batch_size=4 \
  data.val_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=128 \
  data.max_start_length=512 \
  data.max_obs_length=256 \
  actor_rollout_ref.model.path=$PWD/DATA/models/Qwen2.5-3B \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=1 \
  actor_rollout_ref.rollout.n_agent=1 \
  actor_rollout_ref.rollout.temperature=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.state_masking=true \
  critic.model.path=$PWD/DATA/models/Qwen2.5-3B \
  critic.model.enable_gradient_checkpointing=true \
  critic.model.use_remove_padding=True \
  critic.ppo_mini_batch_size=4 \
  critic.ppo_micro_batch_size=1 \
  critic.model.fsdp_config.param_offload=true \
  critic.model.fsdp_config.grad_offload=true \
  critic.model.fsdp_config.optimizer_offload=true \
  trainer.logger=['console'] \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.project_name=Search-R1 \
  trainer.experiment_name=nq-search-r1-ppo-qwen2.5-3b-smoke \
  trainer.total_epochs=1 \
  trainer.total_training_steps=1 \
  trainer.default_local_dir=verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-smoke \
  max_turns=2 \
  retriever.url=http://127.0.0.1:8000/retrieve \
  retriever.topk=3
```

结果：

- Ray 能启动。
- 数据能读取，并按 smoke 配置过滤到 `train=8`、`val=4`。
- Qwen2.5-3B critic 开始在 4 个 worker 上初始化。
- 卡在 `critic_init_model` 阶段，10 分钟后报 NCCL watchdog timeout：

```text
Watchdog caught collective operation timeout:
WorkNCCL(SeqNum=1, OpType=BROADCAST, NumelIn=77072960, NumelOut=77072960, Timeout(ms)=600000)
```

初步判断：

- 这不是 `flash-attn` 问题，因为 `flash-attn` 已安装并可 import。
- 失败点是多卡 NCCL collective 通信。

### Step 9：定位 NCCL 多卡通信问题

状态：已完成，找到可用规避参数。

目的：

- 把 veRL/Ray/模型加载和底层多卡通信分开验证。
- 确认 PPO 卡住是否来自 NCCL 环境，而不是训练代码本身。

新增调试脚本：

```text
scripts/debug_nccl.py
```

该脚本做三件事：

- 初始化 `torch.distributed` 的 NCCL process group。
- 执行一个小张量 `all_reduce`。
- 执行一个接近 PPO 报错规模的 `broadcast`：`77072960` 个 `float32` 元素。

原始环境测试：

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 \
  /home/qinshuai/anaconda3/envs/searchr1/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

现象：

- 4 个 rank 都能启动并识别到 A6000。
- 第一个小 `all_reduce` 超过 90 秒没有完成。
- 手动中断测试进程。

对照测试：

```bash
NCCL_DEBUG=INFO NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
  /home/qinshuai/anaconda3/envs/searchr1/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

结果：

```text
small all_reduce: 0.342s - 0.542s
small result first=10.0 expected=10.0
large broadcast numel=77072960 dtype=float32: 0.036s - 0.038s
large first=1.0 last=1.0
```

结论：

- 当前机器的默认 NCCL 通信路径会卡住。
- 禁用 NCCL P2P 和 IB 后，4 卡 collective 正常。
- 后续 PPO smoke run 需要加：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
```

### Step 10：PPO smoke run 成功

状态：已完成。

目的：

- 使用本地 Qwen2.5-3B、本地 NQ parquet、本地检索服务，完整跑通 1 个 PPO 训练 step。
- 验证训练入口、Ray worker、FSDP、vLLM rollout、检索交互、critic/ref/actor 更新链路。

关键调整：

- 加入 NCCL 规避参数：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
```

- 4 卡 FSDP 下，veRL 会把 micro batch 再除以 data parallel world size。因此不能传 `ppo_micro_batch_size=1`，否则 4 卡时会变成 `0`。
- smoke run 使用：

```text
actor_rollout_ref.actor.ppo_mini_batch_size=4
actor_rollout_ref.actor.ppo_micro_batch_size=4
actor_rollout_ref.rollout.log_prob_micro_batch_size=4
actor_rollout_ref.ref.log_prob_micro_batch_size=4
critic.ppo_mini_batch_size=4
critic.ppo_micro_batch_size=4
```

这样除以 4 张 GPU 后，每卡 micro batch 为 1。

成功命令：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
PYTHONUNBUFFERED=1 \
VLLM_ATTENTION_BACKEND=XFORMERS \
/home/qinshuai/anaconda3/envs/searchr1/bin/python -m verl.trainer.main_ppo \
  data.train_files=data/nq_search/train.parquet \
  data.val_files=data/nq_search/test.parquet \
  data.train_data_num=8 \
  data.val_data_num=4 \
  data.train_batch_size=4 \
  data.val_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=128 \
  data.max_start_length=512 \
  data.max_obs_length=256 \
  actor_rollout_ref.model.path=$PWD/DATA/models/Qwen2.5-3B \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size=4 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=4 \
  actor_rollout_ref.rollout.n_agent=1 \
  actor_rollout_ref.rollout.temperature=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.state_masking=true \
  critic.model.path=$PWD/DATA/models/Qwen2.5-3B \
  critic.model.enable_gradient_checkpointing=true \
  critic.model.use_remove_padding=True \
  critic.ppo_mini_batch_size=4 \
  critic.ppo_micro_batch_size=4 \
  critic.model.fsdp_config.param_offload=true \
  critic.model.fsdp_config.grad_offload=true \
  critic.model.fsdp_config.optimizer_offload=true \
  trainer.logger=['console'] \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.project_name=Search-R1 \
  trainer.experiment_name=nq-search-r1-ppo-qwen2.5-3b-smoke \
  trainer.total_epochs=1 \
  trainer.total_training_steps=1 \
  trainer.default_local_dir=verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-smoke \
  max_turns=2 \
  retriever.url=http://127.0.0.1:8000/retrieve \
  retriever.topk=3
```

成功迹象：

```text
After building vllm rollout
epoch 0, step 1
ACTIVE_TRAJ_NUM: [4, 4, 4, 4]
step:1 - ... timing_s/step:94.600 ...
Final validation metrics: {'val/test_score/nq': 0.0}
step:2 - val/test_score/nq:0.000
```

说明：

- `val/test_score/nq=0.0` 对 8 条训练样本、4 条验证样本的随机 smoke run 是正常现象；这里验证的是链路可运行，不是模型效果。
- 因为设置了 `trainer.save_freq=-1`，本次不会保存 checkpoint，所以没有 `verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-smoke` 目录是预期结果。
- 运行结束后，训练使用的 GPU 1-4 已释放。
- 检索服务仍在 GPU 5 上运行，进程为 `retriever` 环境的 `retrieval_server.py`。

本次还发现一个非阻断问题：

- `search_r1/search/retrieval_server.py` 的 `/retrieve` endpoint 在 `return_scores=false` 时会 500。
- 原因是 endpoint 总是写成 `results, scores = retriever.batch_search(...)`，但 `batch_search(..., return_score=False)` 只返回 `results`。
- 训练代码使用 `return_scores=true`，所以不影响本次 smoke run。

### Step 11：20-step 中型试跑完成

状态：已完成。

目的：

- 在 Step 10 的基础上，把训练步数提高到 20，观察更接近真实训练时的单步耗时和验证行为。
- 顺手验证 NQ+HotpotQA 混合数据、7 数据集验证和当前 GPU 资源分配是否都稳定。

本次数据集：

- 训练集：`data/nq_hotpotqa_train/train.parquet`
- 验证集：`data/nq_hotpotqa_train/test.parquet`

这两个文件是把 `nq_search` 和 `hotpotqa` 重新整理后的混合版。其中训练集共 `169615` 条，验证集共 `51713` 条，验证集覆盖 7 个数据源：

- `2wikimultihopqa`
- `bamboogle`
- `hotpotqa`
- `musique`
- `nq`
- `popqa`
- `triviaqa`

本次启动时的检索器仍然放在 GPU 5，上面的训练继续使用 GPU 1-4。训练前先确认过：

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 /home/qinshuai/anaconda3/envs/searchr1/bin/torchrun --standalone --nproc_per_node=4 scripts/debug_nccl.py
```

这样可以先把 NCCL 连通性验证掉，避免训练跑到一半才发现通信路径有问题。

中型试跑命令：

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
CUDA_VISIBLE_DEVICES=1,2,3,4 \
PYTHONUNBUFFERED=1 \
VLLM_ATTENTION_BACKEND=XFORMERS \
/home/qinshuai/anaconda3/envs/searchr1/bin/python -m verl.trainer.main_ppo \
  data.train_files=data/nq_hotpotqa_train/train.parquet \
  data.val_files=data/nq_hotpotqa_train/test.parquet \
  data.train_data_num=80 \
  data.val_data_num=128 \
  data.train_batch_size=4 \
  data.val_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=128 \
  data.max_start_length=512 \
  data.max_obs_length=256 \
  actor_rollout_ref.model.path=$PWD/DATA/models/Qwen2.5-3B \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size=4 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=4 \
  actor_rollout_ref.rollout.n_agent=1 \
  actor_rollout_ref.rollout.temperature=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.state_masking=true \
  critic.model.path=$PWD/DATA/models/Qwen2.5-3B \
  critic.model.enable_gradient_checkpointing=true \
  critic.model.use_remove_padding=True \
  critic.ppo_mini_batch_size=4 \
  critic.ppo_micro_batch_size=4 \
  critic.model.fsdp_config.param_offload=true \
  critic.model.fsdp_config.grad_offload=true \
  critic.model.fsdp_config.optimizer_offload=true \
  trainer.logger=['console'] \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=10 \
  trainer.project_name=Search-R1 \
  trainer.experiment_name=nq-hotpotqa-search-r1-ppo-qwen2.5-3b-20step \
  trainer.total_epochs=1 \
  trainer.total_training_steps=20 \
  trainer.default_local_dir=verl_checkpoints/nq-hotpotqa-search-r1-ppo-qwen2.5-3b-20step \
  max_turns=2 \
  retriever.url=http://127.0.0.1:8000/retrieve \
  retriever.topk=3
```

运行结果：

- 训练进程自然结束，没有残留 `main_ppo` 或 `WorkerDict`。
- 训练使用的 GPU 1-4 在结束后已经释放。
- 检索器继续运行在 GPU 5，PID 为 `1465147`。
- 第 1 步到第 19 步都有正常训练日志。
- 第 10 步耗时特别长，是因为这一步夹了验证，不代表正常单步训练速度。
- 纯训练步的单步耗时大致在 `57s` 到 `75s`，平均约 `60.8s`。

最终验证指标：

```text
Final validation metrics: {'val/test_score/nq': 0.125, 'val/test_score/musique': 0.0, 'val/test_score/hotpotqa': 0.0, 'val/test_score/popqa': 0.028, 'val/test_score/2wikimultihopqa': 0.0, 'val/test_score/triviaqa': 0.038}
step:20 - val/test_score/nq:0.125 - val/test_score/musique:0.000 - val/test_score/hotpotqa:0.000 - val/test_score/popqa:0.028 - val/test_score/2wikimultihopqa:0.000 - val/test_score/triviaqa:0.038
```

说明：

- 这次验证样本只用了 `128` 条，所以不同数据集的覆盖不均匀，`bamboogle` 没有在这次小验证里出现是正常的。
- `save_freq=-1` 依然表示不会落 checkpoint，这次也符合预期。
- 这轮试跑的意义是确认“更长训练 + 多数据集验证 + 现有 GPU 分配”都能稳定跑通，不是最终完整训练的最终分数。
