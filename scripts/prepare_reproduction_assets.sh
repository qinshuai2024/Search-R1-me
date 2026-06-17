#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEARCH_ENV="${SEARCH_ENV:-searchr1}"
RETRIEVER_ENV="${RETRIEVER_ENV:-retriever}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
FLASH_ATTN_URL="${FLASH_ATTN_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl}"
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-$ROOT_DIR/DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl}"

export HF_ENDPOINT
cd "$ROOT_DIR"

mkdir -p DATA/models DATA/wiki18_e5 DATA/wheels data/nq_search data/nq_hotpotqa_train

echo "==> 1/7 下载 flash-attn wheel（用于离线/稳定安装）"
if [[ -f "$FLASH_ATTN_WHEEL" ]]; then
  echo "[跳过] 已存在：$FLASH_ATTN_WHEEL"
else
  curl -L --fail --retry 10 --retry-delay 10 --connect-timeout 60 --max-time 1800 \
    -o "$FLASH_ATTN_WHEEL" "$FLASH_ATTN_URL"
fi

echo "==> 2/7 下载 Qwen2.5-3B"
if [[ -f DATA/models/Qwen2.5-3B/config.json && -f DATA/models/Qwen2.5-3B/model.safetensors.index.json ]]; then
  echo "[跳过] DATA/models/Qwen2.5-3B 已存在"
else
  conda run -n "$SEARCH_ENV" huggingface-cli download Qwen/Qwen2.5-3B \
    --local-dir DATA/models/Qwen2.5-3B \
    --local-dir-use-symlinks False
fi

echo "==> 3/7 下载 e5-base-v2 检索模型"
if [[ -f DATA/models/e5-base-v2/config.json && -f DATA/models/e5-base-v2/tokenizer.json ]]; then
  echo "[跳过] DATA/models/e5-base-v2 已存在"
else
  conda run -n "$RETRIEVER_ENV" huggingface-cli download intfloat/e5-base-v2 \
    --local-dir DATA/models/e5-base-v2 \
    --local-dir-use-symlinks False
fi

echo "==> 4/7 下载 wiki-18 e5 索引分片和语料"
if [[ -f DATA/wiki18_e5/part_aa && -f DATA/wiki18_e5/part_ab && -f DATA/wiki18_e5/wiki-18.jsonl.gz ]]; then
  echo "[跳过] wiki-18 原始下载文件已存在"
else
  conda run -n "$SEARCH_ENV" python scripts/download.py --save_path DATA/wiki18_e5
fi

echo "==> 5/7 组装 e5_Flat.index 和 wiki_dump.jsonl"
if [[ -f DATA/wiki18_e5/e5_Flat.index ]]; then
  echo "[跳过] DATA/wiki18_e5/e5_Flat.index 已存在"
else
  cat DATA/wiki18_e5/part_* > DATA/wiki18_e5/e5_Flat.index
fi

if [[ -f DATA/wiki18_e5/wiki_dump.jsonl ]]; then
  echo "[跳过] DATA/wiki18_e5/wiki_dump.jsonl 已存在"
else
  if [[ ! -f DATA/wiki18_e5/wiki-18.jsonl ]]; then
    gzip -dk DATA/wiki18_e5/wiki-18.jsonl.gz
  fi
  tar -xf DATA/wiki18_e5/wiki-18.jsonl -C DATA/wiki18_e5
  nested_wiki="$(find DATA/wiki18_e5 -path '*/wiki_dump.jsonl' -type f | head -n 1)"
  if [[ -z "$nested_wiki" ]]; then
    echo "错误：解包后没有找到 wiki_dump.jsonl"
    exit 1
  fi
  cp "$nested_wiki" DATA/wiki18_e5/wiki_dump.jsonl
fi

echo "==> 6/7 生成 NQ Search parquet"
if [[ -f data/nq_search/train.parquet && -f data/nq_search/test.parquet ]]; then
  echo "[跳过] data/nq_search parquet 已存在"
else
  conda run -n "$SEARCH_ENV" python scripts/data_process/nq_search.py --local_dir data/nq_search
fi

echo "==> 7/7 下载 NQ+HotpotQA 混合训练数据"
if [[ -f data/nq_hotpotqa_train/train.parquet && -f data/nq_hotpotqa_train/test.parquet ]]; then
  echo "[跳过] data/nq_hotpotqa_train parquet 已存在"
else
  conda run -n "$SEARCH_ENV" huggingface-cli download --repo-type dataset PeterJinGo/nq_hotpotqa_train \
    --local-dir data/nq_hotpotqa_train \
    --local-dir-use-symlinks False
fi

echo "==> 资产检查"
ls -lh \
  "$FLASH_ATTN_WHEEL" \
  DATA/models/Qwen2.5-3B/config.json \
  DATA/models/e5-base-v2/config.json \
  DATA/wiki18_e5/e5_Flat.index \
  DATA/wiki18_e5/wiki_dump.jsonl \
  data/nq_search/train.parquet \
  data/nq_search/test.parquet \
  data/nq_hotpotqa_train/train.parquet \
  data/nq_hotpotqa_train/test.parquet

conda run -n "$SEARCH_ENV" python - <<'PY'
import pandas as pd
for path in [
    "data/nq_search/train.parquet",
    "data/nq_search/test.parquet",
    "data/nq_hotpotqa_train/train.parquet",
    "data/nq_hotpotqa_train/test.parquet",
]:
    df = pd.read_parquet(path)
    sources = sorted(df["data_source"].unique().tolist()) if "data_source" in df.columns else []
    print(path, len(df), sources)
PY

echo "完成：模型、索引、语料和 parquet 数据已准备好。"
