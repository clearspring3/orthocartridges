#!/usr/bin/env bash
# Universal Linux / Google Colab / RunPod / Vast.ai launcher for OrthoCartridges scaling suites.
# Usage:
#   bash scripts/run_cloud_suite.sh 1.7b_upgrades
#   bash scripts/run_cloud_suite.sh 1.7b_seeds
#   bash scripts/run_cloud_suite.sh 8b_scaling
#   bash scripts/run_cloud_suite.sh llama8b
#   bash scripts/run_cloud_suite.sh all
set -euo pipefail

SUITE="${1:-1.7b_upgrades}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export PYTHONUNBUFFERED=1
PY="${PYTHON_BIN:-python3}"

echo "=== OrthoCartridges Cloud Runner | Suite: ${SUITE} ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
echo "ORTHO_CKPT_DIR=${ORTHO_CKPT_DIR:-$REPO_DIR/checkpoints}"
echo "ORTHO_RESULTS_DIR=${ORTHO_RESULTS_DIR:-$REPO_DIR/experiments/online_ttt}"

run_17b_upgrades() {
  echo "[1/2] Real-World 2026 PyPI (whenever==0.11.0 + narwhals==2.30.0) on Qwen/Qwen3-1.7B..."
  "$PY" -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id Qwen/Qwen3-1.7B --min-free-vram 5.5
  echo "[2/2] N=1->2->4->8 Output-Subspace GS Scaling Law on Qwen/Qwen3-1.7B..."
  "$PY" -u experiments/online_ttt/n8_cartridge_scaling.py --model-id Qwen/Qwen3-1.7B --min-free-vram 5.5
}

run_17b_seeds() {
  for SEED in 101 202; do
    echo "[Seed ${SEED}] Hardened n=120 Causal Ablation on Qwen/Qwen3-1.7B..."
    "$PY" -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-1.7B --seed "$SEED" --min-free-vram 5.5
  done
}

run_8b_scaling() {
  echo "[8B 1/2] Real-World 2026 PyPI on Qwen/Qwen3-8B (requires >=20 GB VRAM: L4/A100/H100)..."
  "$PY" -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id Qwen/Qwen3-8B --min-free-vram 20.0
  echo "[8B 2/2] Hardened n=120 Causal Ablation on Qwen/Qwen3-8B..."
  "$PY" -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-8B --min-free-vram 20.0
}

run_llama8b() {
  echo "[Llama-3.1-8B 1/2] Real-World 2026 PyPI on meta-llama/Llama-3.1-8B-Instruct..."
  "$PY" -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id meta-llama/Llama-3.1-8B-Instruct --min-free-vram 20.0
  echo "[Llama-3.1-8B 2/2] Hardened n=120 Causal Ablation on meta-llama/Llama-3.1-8B-Instruct..."
  "$PY" -u experiments/online_ttt/eval_hardened_120.py --model-id meta-llama/Llama-3.1-8B-Instruct --min-free-vram 20.0
}

case "$SUITE" in
  1.7b_upgrades) run_17b_upgrades ;;
  1.7b_seeds)    run_17b_seeds ;;
  8b_scaling)    run_8b_scaling ;;
  llama8b)       run_llama8b ;;
  all)
    run_17b_upgrades
    run_17b_seeds
    run_8b_scaling
    ;;
  *)
    echo "Unknown suite: $SUITE (choose: 1.7b_upgrades | 1.7b_seeds | 8b_scaling | llama8b | all)" >&2
    exit 1
    ;;
esac

echo "=== Suite '${SUITE}' completed successfully! ==="
