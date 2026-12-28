#!/usr/bin/env bash
# FluxReel — one-shot bootstrap for a small-VRAM NVIDIA box (GTX 1080 / 8 GB, Pascal)
#
#   ssh -p 42342 root@<host> 'bash -s' < scripts/setup_rtx1080.sh
#
# What it does
#   1. builds stable-diffusion.cpp (sd-cli) with CUDA for this GPU's arch
#   2. downloads the FLUX.1-schnell GGUF set (~12 GB) into $MODELS
#   3. installs the fluxreel python package (editable) into the local venv
#
# Idempotent: re-running skips finished steps. Everything lands under
# /workspace so a vast.ai "stop/start" keeps it.
set -euo pipefail

FLUXREEL_DIR="${FLUXREEL_DIR:-/workspace/fluxreel}"
SDCPP_DIR="${SDCPP_DIR:-/workspace/stable-diffusion.cpp}"
MODELS="${MODELS:-$FLUXREEL_DIR/models}"
VENV="${VENV:-/venv/main}"
ARCH="${CUDA_ARCH:-61}"          # 61 = GTX 10xx (Pascal), 75 = Turing, 89 = Ada
JOBS="${JOBS:-8}"   # nvcc + cutlass are RAM hungry; >8 OOMs a 32 GB box

log() { printf '\n=== %s ===\n' "$*"; }

log "0. dirs"
mkdir -p "$MODELS" "$FLUXREEL_DIR/logs"
echo "fluxreel=$FLUXREEL_DIR sd-cpp=$SDCPP_DIR models=$MODELS venv=$VENV arch=sm_$ARCH"

log "1. toolchain"
command -v nvcc >/dev/null || { echo "nvcc missing — need the CUDA toolkit"; exit 1; }
if ! command -v cmake >/dev/null; then
  "$VENV/bin/pip" install -q cmake
fi
export PATH="$VENV/bin:$PATH"
cmake --version | head -1

log "2. stable-diffusion.cpp (CUDA sm_$ARCH)"
if [ ! -d "$SDCPP_DIR" ]; then
  git clone --depth 1 --recursive https://github.com/leejet/stable-diffusion.cpp "$SDCPP_DIR"
fi
if [ ! -x "$SDCPP_DIR/build/bin/sd-cli" ]; then
  # NOTE: run this inside tmux/screen if the link is slow — it takes ~20-40 min.
  # Too many parallel nvcc jobs will thrash RAM and make sshd unresponsive.
  mkdir -p "$SDCPP_DIR/build"
  cmake -S "$SDCPP_DIR" -B "$SDCPP_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSD_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DSD_BUILD_EXAMPLES=ON
  cmake --build "$SDCPP_DIR/build" -j "$JOBS" --target sd-cli
fi
"$SDCPP_DIR/build/bin/sd-cli" --help >/dev/null && echo "sd-cli OK"

log "3. FLUX.1-schnell GGUF weights (~12 GB)"
cd "$MODELS"
fetch() {  # fetch <file> <url>
  [ -s "$1" ] && { echo "skip $1 ($(du -h "$1" | cut -f1))"; return; }
  if command -v aria2c >/dev/null; then
    aria2c -x8 -s8 -c --file-allocation=none -o "$1" "$2"
  else
    curl -L -C - -o "$1" "$2"
  fi
}
fetch flux1-schnell-Q4_0.gguf \
  https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_0.gguf
fetch t5-v1_1-xxl-encoder-Q8_0.gguf \
  https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q8_0.gguf
fetch clip_l.safetensors \
  https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors
# NOTE: black-forest-labs/FLUX.1-schnell is gated (token + license click), so
# the FLUX VAE comes from an ungated mirror of the real weights (fp32, 320 MB).
# Do NOT use an fp16 "flux_vae" conversion — that one decodes to blurry mush.
fetch ae.safetensors \
  https://huggingface.co/ffxvs/vae-flux/resolve/main/ae.safetensors
ls -lh "$MODELS"

log "4. ffmpeg + fonts (video assembly)"
command -v ffmpeg >/dev/null && ffmpeg -version | head -1 || apt-get install -y -qq ffmpeg
# PIL renders slide titles/subtitles with these; without a CJK font every
# Chinese glyph becomes a tofu box (□) in the video.
if ! fc-list :lang=zh-cn 2>/dev/null | head -1 | grep -q .; then
  apt-get install -y -qq fonts-noto-cjk || echo "WARNING: could not install fonts-noto-cjk"
fi
apt-get install -y -qq fonts-dejavu-core >/dev/null 2>&1 || true
fc-match ':lang=zh-cn' -f 'CJK font: %{file}\n' || true

log "5. fluxreel package"
if [ -f "$FLUXREEL_DIR/pyproject.toml" ]; then
  "$VENV/bin/pip" install -q -e "$FLUXREEL_DIR"
  "$VENV/bin/python" -c "import fluxreel; print('fluxreel', fluxreel.__version__)"
else
  echo "NOTE: sync the source tree first →  fluxreel deploy"
fi

log "done"
cat <<EOF

Next steps (once 'fluxreel deploy' has synced the code):

  # 1. env for the server (fully local: llama.cpp does the LLM, sd-cpp the images)
  cat >> /workspace/.env <<'ENV'
LLM_BASE_URL="http://127.0.0.1:10100/v1"   # any OpenAI-compatible server
MODEL="qwen2.5-7b-instruct"
FLUXREEL_PROVIDER="sdcpp"
SDCPP_BIN="$SDCPP_DIR/build/bin/sd-cli"
SDCPP_MODEL_DIR="$MODELS"
SDCPP_PAUSE_SERVICES="llamacpp"            # free the 8 GB card while drawing
SDCPP_WIDTH=640
SDCPP_HEIGHT=480
ENV

  # 2. run it under supervisor (see scripts/fluxreel.supervisor.conf)
  cp /workspace/fluxreel/scripts/fluxreel-serve.sh /opt/supervisor-scripts/fluxreel.sh
  cp /workspace/fluxreel/scripts/fluxreel.supervisor.conf /etc/supervisor/conf.d/fluxreel.conf
  chmod +x /opt/supervisor-scripts/fluxreel.sh
  supervisorctl reread && supervisorctl update

  # 3. from your laptop
  ssh -p <port> -L 8080:127.0.0.1:8000 root@<host>     # http://localhost:8080
EOF
