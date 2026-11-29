#!/usr/bin/env bash
# =============================================================================
# Video Face Clone Studio — one-click setup for a rented NVIDIA GPU
# (RunPod / Vast.ai / Lambda, Ubuntu + CUDA 12.x image, e.g. "RunPod PyTorch 2.x")
#
#   bash setup_runpod.sh            # full setup + start the UI
#   bash setup_runpod.sh --int8     # also download the INT8 model (24–40GB GPUs)
#   bash setup_runpod.sh --no-start # setup only
#
# Recommended GPU: 1x A100 80GB or 1x H100 (fastest). 48GB (A6000/L40S) works
# with --int8. Disk: ~120 GB free (weights ~90 GB).
# Model weights: Meituan LongCat-Video-Avatar 1.6 (MIT) from Hugging Face.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

WANT_INT8=0; START=1
for a in "$@"; do
  case "$a" in
    --int8) WANT_INT8=1 ;;
    --no-start) START=0 ;;
  esac
done

echo "==> [1/5] System packages"
if command -v apt-get >/dev/null; then
  (apt-get update -y && apt-get install -y ffmpeg libsndfile1 git) >/dev/null
fi
nvidia-smi -L || { echo "!! No NVIDIA GPU found. Pick a GPU pod."; exit 1; }

echo "==> [1b] Fetch the official LongCat-Video engine (MIT, by Meituan)"
LONGCAT_COMMIT=58eb336edc5c8c63389838727e40b8c18434e54e   # version this studio was tested against
if [ ! -d LongCat-Video/.git ]; then
  git clone https://github.com/meituan-longcat/LongCat-Video.git LongCat-Video
fi
git -C LongCat-Video fetch -q origin "$LONGCAT_COMMIT" 2>/dev/null || true
git -C LongCat-Video checkout -q "$LONGCAT_COMMIT"

echo "==> [2/5] Python packages (torch 2.6 + CUDA 12.4)"
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -q ninja psutil packaging
# flash-attn may take 5–15 min to compile if no prebuilt wheel matches
python -m pip install -q flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -q -r LongCat-Video/requirements.txt
python -m pip install -q -r LongCat-Video/requirements_avatar.txt
python -m pip install -q "gradio>=4.44,<6" "huggingface_hub[cli]"

echo "==> [3/5] Model weights (only the parts we need)"
export HF_HUB_ENABLE_HF_TRANSFER=0
# Avatar 1.6: DiT + LoRAs + whisper + vocal separator
EXCL=(--exclude "base_model_int8/*")
[ "$WANT_INT8" = 1 ] && EXCL=()
huggingface-cli download meituan-longcat/LongCat-Video-Avatar-1.6 \
  --local-dir ./weights/LongCat-Video-Avatar-1.6 "${EXCL[@]}"
# From the base repo: only text encoder, tokenizer, VAE, scheduler (DiT not needed)
huggingface-cli download meituan-longcat/LongCat-Video \
  --local-dir ./weights/LongCat-Video \
  --include "tokenizer/*" "text_encoder/*" "vae/*" "scheduler/*" "model_index.json" "config.json"

echo "==> [4/5] Quick check"
python - <<'PY'
import torch, gradio
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
      "| GPUs", torch.cuda.device_count(), "| gradio", gradio.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU{i}: {p.name} {p.total_memory/1e9:.0f} GB")
PY

echo "==> [5/5] Done."
if [ "$START" = 1 ]; then
  echo 'Starting UI on port 7860 (on RunPod open "Connect -> HTTP 7860")'
  exec python studio/app.py --host 0.0.0.0 --port 7860
else
  echo "To start:  python studio/app.py   (add --share for a public link, --lang ur for Urdu)"
fi
