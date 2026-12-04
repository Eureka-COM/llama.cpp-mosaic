#!/usr/bin/env bash
# Download prebuilt llama.cpp-mosaic and run MistralMosaic-24B-Instruct (chat, default) or -v2 (base) as GGUF with llama-server.
# One line (Linux x64):
#   curl -fsSL https://raw.githubusercontent.com/Eureka-COM/llama.cpp-mosaic/mosaic/scripts/mosaic/run.sh | bash
# Options (environment variables): MOSAIC_MODEL (instruct | v2), MOSAIC_QUANT (Q4_K_M; see the model's GGUF page for the others), MOSAIC_DIR (~/mistral-mosaic), MOSAIC_CTX (4096),
#   MOSAIC_PORT (8080), MOSAIC_BUILD (auto | cuda-12.8 | cpu), MOSAIC_NGL (GPU layers; default: llama.cpp fits them to the GPU memory), MOSAIC_TAG (latest release)
set -euo pipefail

QUANT=${MOSAIC_QUANT:-Q4_K_M}
DIR=${MOSAIC_DIR:-$HOME/mistral-mosaic}
CTX=${MOSAIC_CTX:-4096}
PORT=${MOSAIC_PORT:-8080}
BUILD=${MOSAIC_BUILD:-auto}
TAG=${MOSAIC_TAG:-}
NGL=${MOSAIC_NGL:-}
REPO=Eureka-COM/llama.cpp-mosaic
case "${MOSAIC_MODEL:-instruct}" in
  instruct) MODEL=Eureka-COM/MistralMosaic-24B-Instruct-GGUF ;;
  v2)       MODEL=Eureka-COM/MistralMosaic-24B-v2-GGUF ;;
  *) echo "MOSAIC_MODEL must be instruct or v2" >&2; exit 1 ;;
esac

if [ "$BUILD" = auto ]; then
  BUILD=cpu
  if command -v nvidia-smi >/dev/null 2>&1; then
    # older drivers print "CUDA Version: 12.8", newer ones "CUDA UMD Version: 13.4"
    cv=$(nvidia-smi | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9]*\)\.\([0-9]*\).*/\2 \3/p' | head -1)
    if [ -n "$cv" ]; then
      set -- $cv
      if [ "$1" -ge 13 ] || { [ "$1" -eq 12 ] && [ "$2" -ge 8 ]; }; then BUILD=cuda-12.8; fi
    fi
  fi
fi
echo "build: $BUILD"

if [ -z "$TAG" ]; then api="https://api.github.com/repos/$REPO/releases/latest"; else api="https://api.github.com/repos/$REPO/releases/tags/$TAG"; fi
json=$(curl -fsSL "$api")
TAG=$(printf '%s' "$json" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)
url=$(printf '%s' "$json" | sed -n "s/.*\"browser_download_url\": *\"\([^\"]*-bin-ubuntu-$BUILD-x64\.tar\.gz\)\".*/\1/p" | head -1)
[ -n "$url" ] || { echo "no package for $BUILD in release $TAG" >&2; exit 1; }

BIN="$DIR/bin-$TAG-$BUILD"
if [ ! -x "$BIN/llama-server" ]; then
  mkdir -p "$BIN"
  echo "download: $(basename "$url")"
  curl -fL --progress-bar "$url" | tar -xz -C "$BIN" --strip-components=1
fi

export LLAMA_CACHE="$DIR/models"
# without -ngl, llama.cpp puts as many layers on the GPU as fit (Q8_0 and Q6_K do not fit whole in 32 GB)
EXTRA=()
if [ "$BUILD" = cpu ]; then EXTRA=(-ngl 0); elif [ -n "$NGL" ]; then EXTRA=(-ngl "$NGL"); fi
echo "model: $MODEL:$QUANT (the first run downloads it into $LLAMA_CACHE)"
echo "open http://localhost:$PORT when the server says it is listening. Stop with Ctrl+C."
[ "$MODEL" = Eureka-COM/MistralMosaic-24B-v2-GGUF ] && echo "MistralMosaic-24B-v2 is a base model: it continues text and does not follow chat instructions."
exec "$BIN/llama-server" -hf "$MODEL:$QUANT" -c "$CTX" "${EXTRA[@]}" -fa on --jinja --port "$PORT"
