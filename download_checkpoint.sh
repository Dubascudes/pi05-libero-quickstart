#!/usr/bin/env bash
# Download the PyTorch pi0.5 LIBERO checkpoint (~7.5 GB) from the Hugging Face Hub.
set -euo pipefail
cd "$(dirname "$0")"
hf download lerobot/pi05_libero_finetuned --local-dir checkpoints/pi05_libero_finetuned
