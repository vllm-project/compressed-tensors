#!/usr/bin/env bash
set -euo pipefail

# print OS info for debugging
cat /etc/issue

# fetch full history and tags (setuptools_scm derives version from git tags)
git fetch --tags --unshallow 2>/dev/null || git fetch --tags

# install system dependencies and uv
apt-get update && apt-get install -y curl g++ gcc make
curl -LsSf https://astral.sh/uv/install.sh | env UV_VERSION=0.11.18 sh

# set up GPU and path
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64
export PATH="$HOME/.local/bin:/usr/local/nvidia/bin:$PATH"
nvidia-smi

# create venv and install dependencies
uv venv testvenv --python 3.12
source testvenv/bin/activate

export UV_TORCH_BACKEND=cu130
export HF_HOME=/model-cache
uv pip install .[dev] --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130

# exchange the Buildkite workload identity for a short-lived Hugging Face token
HF_OIDC_ID_TOKEN="$(buildkite-agent oidc request-token --audience https://huggingface.co)"
export HF_OIDC_ID_TOKEN
HF_TOKEN="$(hf auth token)"
export HF_TOKEN
unset HF_OIDC_ID_TOKEN HF_OIDC_RESOURCE

# verify that the exchanged token can access an approved gated repository
python - <<'PY'
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    filename="config.json",
    force_download=True,
)
PY

# run tests
make test
