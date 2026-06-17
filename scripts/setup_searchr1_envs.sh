#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEARCH_ENV="${SEARCH_ENV:-searchr1}"
RETRIEVER_ENV="${RETRIEVER_ENV:-retriever}"
SEARCH_PYTHON="${SEARCH_PYTHON:-3.9}"
RETRIEVER_PYTHON="${RETRIEVER_PYTHON:-3.10}"
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-$ROOT_DIR/DATA/wheels/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl}"
FLASH_ATTN_URL="${FLASH_ATTN_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.4cxx11abiFALSE-cp39-cp39-linux_x86_64.whl}"

cd "$ROOT_DIR"
mkdir -p DATA/wheels

if ! command -v conda >/dev/null 2>&1; then
  echo "错误：未找到 conda。请先安装 Anaconda/Miniconda，并确保 conda 在 PATH 中。"
  exit 1
fi

env_exists() {
  conda env list | awk '{print $1}' | grep -Fxq "$1"
}

create_env_if_missing() {
  local env_name="$1"
  local python_version="$2"
  if env_exists "$env_name"; then
    echo "[跳过] conda 环境已存在：$env_name"
  else
    echo "[创建] conda 环境：$env_name, python=$python_version"
    conda create -n "$env_name" "python=$python_version" -y
  fi
}

echo "==> 1/4 创建 conda 环境"
create_env_if_missing "$SEARCH_ENV" "$SEARCH_PYTHON"
create_env_if_missing "$RETRIEVER_ENV" "$RETRIEVER_PYTHON"

echo "==> 2/4 安装训练环境：$SEARCH_ENV"
conda run -n "$SEARCH_ENV" python -m pip install --upgrade pip setuptools wheel
conda run -n "$SEARCH_ENV" python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
conda run -n "$SEARCH_ENV" python -m pip install vllm==0.6.3

tmp_req="$(mktemp)"
grep -vE '^(flash-attn|vllm)([<=>].*)?$' requirements.txt > "$tmp_req"
conda run -n "$SEARCH_ENV" python -m pip install -r "$tmp_req"
rm -f "$tmp_req"

conda run -n "$SEARCH_ENV" python -m pip install -e . --no-deps

if [[ ! -f "$FLASH_ATTN_WHEEL" ]]; then
  echo "[下载] 未找到本地 flash-attn wheel，先下载到：$FLASH_ATTN_WHEEL"
  curl -L --fail --retry 10 --retry-delay 10 --connect-timeout 60 --max-time 1800 \
    -o "$FLASH_ATTN_WHEEL" "$FLASH_ATTN_URL"
fi
echo "[安装] 使用本地 flash-attn wheel：$FLASH_ATTN_WHEEL"
conda run -n "$SEARCH_ENV" python -m pip install "$FLASH_ATTN_WHEEL"

echo "==> 3/4 安装检索环境：$RETRIEVER_ENV"
conda install -n "$RETRIEVER_ENV" pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 faiss-gpu=1.8.0 -c pytorch -c nvidia -y
conda run -n "$RETRIEVER_ENV" python -m pip install --upgrade pip setuptools wheel
conda run -n "$RETRIEVER_ENV" python -m pip install transformers datasets pyserini uvicorn fastapi huggingface_hub pandas

echo "==> 4/4 验证关键包"
conda run -n "$SEARCH_ENV" python - <<'PY'
import torch, transformers, vllm, flash_attn
import verl
print("searchr1 torch", torch.__version__, "cuda", torch.version.cuda)
print("searchr1 cuda_available", torch.cuda.is_available(), "device_count", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("flash_attn", flash_attn.__version__)
print("verl", verl.__file__)
PY

conda run -n "$RETRIEVER_ENV" python - <<'PY'
import torch, faiss, transformers, datasets, fastapi, uvicorn
print("retriever torch", torch.__version__, "cuda", torch.version.cuda)
print("retriever cuda_available", torch.cuda.is_available(), "device_count", torch.cuda.device_count())
print("faiss", faiss.__version__)
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("fastapi", fastapi.__version__)
print("uvicorn", uvicorn.__version__)
PY

echo "完成：环境安装和基础导入验证已结束。"
