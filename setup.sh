#!/usr/bin/env bash
# One-time setup for Local STT on macOS (Apple Silicon).
# Run from this folder:  chmod +x setup.sh && ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

say() { printf "\n\033[1m▸ %s\033[0m\n" "$*"; }

[[ "$(uname -s)" == "Darwin" ]] || { echo "This script is for macOS."; exit 1; }
[[ "$(uname -m)" == "arm64" ]] || echo "⚠ Not arm64 — it will still work, just slower."

# 1. Homebrew + ffmpeg
if ! command -v ffmpeg >/dev/null; then
  if ! command -v brew >/dev/null; then
    say "Installing Homebrew (needed for ffmpeg)"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    eval "$(/opt/homebrew/bin/brew shellenv)"
  fi
  say "Installing ffmpeg"
  brew install ffmpeg
fi

# 2. Python venv + sherpa-onnx 2.0.1
PY="$(command -v python3.12 || command -v python3.11 || command -v python3)"
say "Creating .venv with $($PY --version)"
"$PY" -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q "sherpa-onnx==2.0.1" numpy onnxruntime sounddevice piper-tts
./.venv/bin/python -c "import sherpa_onnx; print('sherpa-onnx', sherpa_onnx.__version__)"

# 3. Models + VAD  (~1.6 GB download, ~2 GB on disk)
BASE="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
mkdir -p models
for M in \
  sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12 \
  sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12 \
  sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
do
  if [[ -d "models/$M" ]]; then
    echo "✓ $M already present"; continue
  fi
  say "Downloading $M"
  curl -L --fail -C - -o "models/$M.tar.bz2" "$BASE/$M.tar.bz2"
  tar xjf "models/$M.tar.bz2" -C models
  rm "models/$M.tar.bz2"
  rm -rf "models/$M/test_wavs"
done

[[ -f models/silero_vad.onnx ]] || curl -L --fail -o models/silero_vad.onnx "$BASE/silero_vad.onnx"

if [[ ! -d models/vits-piper-ne_NP-google-medium ]]; then
  curl -L --fail https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-ne_NP-google-medium.tar.bz2 | tar xjf - -C models
fi

chmod +x start.command two_pass.py transcribe.py app.py 2>/dev/null || true
say "Done."
cat <<EOF

  Web UI :  ./start.command        (or double-click it in Finder)
  CLI    :  .venv/bin/python transcribe.py clip.mp4 -s 0:30 -e 1:45 -m both
  Live   :  .venv/bin/python two_pass.py --mic
  Agent sim: .venv/bin/python sim/agent_sim.py --voice models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx --threads 4

EOF
