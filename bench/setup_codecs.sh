#!/usr/bin/env bash
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR_DIR="${BENCH_DIR}/vendor"
VENV_DIR="${BENCH_DIR}/.venv"

mkdir -p "${VENDOR_DIR}" "${BENCH_DIR}/corpora" "${BENCH_DIR}/results/work"

# Pinned commits for Gate 0 reproducibility
FOT_COMMIT="9d38ff689b7e75c4a5100f881468e3e01d8eb0ae"
ILOGS_COMMIT="38da425831d296d8b9c83b9d3a9f9ebcfeb1582e"
NACRITH_COMMIT="ff29c42e5cfa77d7c00641880e99713644adc923"

clone_pinned() {
  local name="$1" url="$2" commit="$3"
  local dest="${VENDOR_DIR}/${name}"
  if [[ ! -d "${dest}/.git" ]]; then
    git clone --depth 1 "${url}" "${dest}"
  fi
  local head
  head="$(git -C "${dest}" rev-parse HEAD)"
  if [[ "${head}" != "${commit}" ]]; then
    echo "[warn] ${name} HEAD is ${head} (expected ${commit})"
  fi
}

clone_pinned "fot" "https://github.com/avocardio/fot.git" "${FOT_COMMIT}"
clone_pinned "ilogs" "https://github.com/voyage-ai/ilogs.git" "${ILOGS_COMMIT}"
clone_pinned "Nacrith-GPU" "https://github.com/robtacconelli/Nacrith-GPU.git" "${NACRITH_COMMIT}"

echo "[setup] Building avocardio/fot..."
make -C "${VENDOR_DIR}/fot" -j"$(nproc)"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[setup] Creating bench/.venv (--system-site-packages to reuse torch/cuda)..."
  uv venv --python python3 --system-site-packages "${VENV_DIR}"
fi

echo "[setup] Installing ilogs (editable, --no-deps) and missing runtime deps..."
uv pip install --python "${VENV_DIR}/bin/python" -e "${VENDOR_DIR}/ilogs" --no-deps
uv pip install --python "${VENV_DIR}/bin/python" "numba>=0.60" "huggingface_hub>=0.30" "safetensors>=0.4" "tokenizers>=0.15" "zstandard>=0.23" "pypdf>=5.0" "pandas>=2.2" "tqdm>=4.66"

echo "[setup] Done. (Nacrith-GPU llama-cpp-python + GGUF model are optional/installed separately if needed.)"
