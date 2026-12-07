"""
Build a tiny (~80 KB) OS-portable code bundle zip (`release/orthocartridges_cloud_bundle.zip`)
and verify the Google Colab notebook (`scripts/OrthoCartridges_Colab_Suite.ipynb`) JSON.

Usage:
  uv run python scripts/pack_cloud_bundle.py
"""

import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = REPO_ROOT / "release" / "orthocartridges_cloud_bundle.zip"
NB_PATH = REPO_ROOT / "scripts" / "OrthoCartridges_Colab_Suite.ipynb"

CLOUD_FILES = [
    "experiments/online_ttt/runtime_env.py",
    "experiments/online_ttt/qwen_metacognitive_ttt.py",
    "experiments/online_ttt/qwen_skill_cartridge_data.py",
    "experiments/online_ttt/vectraflow_data.py",
    "experiments/online_ttt/qwen_compositional_cartridges.py",
    "experiments/online_ttt/n_cartridge_libs.py",
    "experiments/online_ttt/n_cartridge_scaling.py",
    "experiments/online_ttt/eval_hardened_120_data.py",
    "experiments/online_ttt/eval_hardened_120.py",
    "experiments/online_ttt/realworld_pypi_cartridges.py",
    "experiments/online_ttt/n8_cartridge_libs.py",
    "experiments/online_ttt/n8_cartridge_scaling.py",
    "experiments/online_ttt/self_gating_moe_cartridges.py",
    "experiments/online_ttt/ablate_realworld_cross.py",
    "scripts/cartridge_cli.py",
    "scripts/run_cloud_suite.sh",
]


def build_colab_notebook() -> None:
    def md_cell(text: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}

    def code_cell(code: str) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.strip().splitlines()],
        }

    cells = [
        md_cell(
            """
# OrthoCartridges — Google Colab Scaling Suite (L4 / A100 / H100 / T4)

Runs our release-hardening and multi-scale benchmarks with **automatic Google Drive checkpoint & TSV persistence** so disconnects never lose work:
- **Recommended Colab GPU:** **L4 (24 GB)** or **A100 (40/80 GB)** (both have native BF16; L4 is usually available even when A100 is at capacity and fits up to `Qwen/Qwen3-8B` BF16!).
- **T4 (16 GB):** Supported automatically (code switches to FP16), suitable for `Qwen/Qwen3-1.7B` runs, though ~3× slower than L4 / RTX 3070.
            """
        ),
        code_cell(
            """
# 1. Check GPU & mount Google Drive for disconnect-safe checkpoint/TSV persistence
import os, torch
from google.colab import drive

drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/orthocartridges_runs'
os.makedirs(f'{DRIVE_ROOT}/checkpoints', exist_ok=True)
os.makedirs(f'{DRIVE_ROOT}/results', exist_ok=True)

os.environ['ORTHO_CKPT_DIR'] = f'{DRIVE_ROOT}/checkpoints'
os.environ['ORTHO_RESULTS_DIR'] = f'{DRIVE_ROOT}/results'
os.environ['PYTHONUNBUFFERED'] = '1'

assert torch.cuda.is_available(), 'No GPU attached! Runtime -> Change runtime type -> L4 or A100.'
free_gb = torch.cuda.mem_get_info(0)[0] / 1e9
tot_gb = torch.cuda.mem_get_info(0)[1] / 1e9
print(f'GPU: {torch.cuda.get_device_name(0)} | {free_gb:.1f}/{tot_gb:.1f} GB | BF16={torch.cuda.is_bf16_supported()}')
            """
        ),
        code_cell(
            """
# 2. Upload `orthocartridges_cloud_bundle.zip` (generated locally at release/orthocartridges_cloud_bundle.zip)
#    AND install pinned 2026 PyPI packages (`whenever==0.11.0`, `narwhals==2.30.0`, `pyarrow`)
import zipfile
from pathlib import Path
from google.colab import files

WORK_DIR = Path('/content/orthocartridges')
WORK_DIR.mkdir(parents=True, exist_ok=True)

if not (WORK_DIR / 'experiments/online_ttt/realworld_pypi_cartridges.py').exists():
    print('Select `orthocartridges_cloud_bundle.zip` from your PC...')
    uploaded = files.upload()
    zname = next(iter(uploaded.keys()))
    with zipfile.ZipFile(zname, 'r') as zf:
        zf.extractall(WORK_DIR)
    print(f'Extracted {zname} -> {WORK_DIR}')

%cd /content/orthocartridges
!pip -q install -U "transformers>=4.51.0" accelerate "whenever==0.11.0" "narwhals==2.30.0" pyarrow
            """
        ),
        code_cell(
            """
# 3. Quick 0%-GPU CPU dry-run verification (confirms all 250+ unit tests & router pass in Colab!)
!python3 -u experiments/online_ttt/realworld_pypi_cartridges.py --dry-run-cpu
!python3 -u experiments/online_ttt/n8_cartridge_scaling.py --dry-run-cpu
!python3 -u experiments/online_ttt/eval_hardened_120.py --dry-run-cpu
            """
        ),
        md_cell("## 4. Upgrade 1 — Real-World 2026 PyPI (`whenever==0.11.0` + `narwhals==2.30.0`, `n = 40`) on `Qwen/Qwen3-1.7B`"),
        code_cell(
            """
!python3 -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id Qwen/Qwen3-1.7B --min-free-vram 5.5
            """
        ),
        md_cell("## 5. Upgrade 2 — `N = 1 -> 2 -> 4 -> 8` Output-Subspace Gram-Schmidt Scaling Law (`n = 98`) on `Qwen/Qwen3-1.7B`"),
        code_cell(
            """
!python3 -u experiments/online_ttt/n8_cartridge_scaling.py --model-id Qwen/Qwen3-1.7B --min-free-vram 5.5
            """
        ),
        md_cell("## 6. Multi-Seed Training Variance (`seed = 101, 202`) on Hardened `n = 120` (`Qwen/Qwen3-1.7B`)"),
        code_cell(
            """
!python3 -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-1.7B --seed 101 --min-free-vram 5.5
!python3 -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-1.7B --seed 202 --min-free-vram 5.5
            """
        ),
        md_cell("## 7. Model-Size Scaling (`Qwen/Qwen3-8B` BF16 — Requires L4 24 GB or A100/H100)"),
        code_cell(
            """
# Runs both Real-World 2026 PyPI (n=40) AND Hardened n=120 Causal Ablation on Qwen/Qwen3-8B BF16!
!python3 -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id Qwen/Qwen3-8B --min-free-vram 20.0
!python3 -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-8B --min-free-vram 20.0
            """
        ),
        md_cell("## 8. Optional Cross-Family Proof (`meta-llama/Llama-3.1-8B-Instruct` — set `HF_TOKEN` first)"),
        code_cell(
            """
# Uncomment & paste your HuggingFace read token if running gated Llama-3.1-8B-Instruct:
# os.environ['HF_TOKEN'] = 'hf_...'
# !python3 -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id meta-llama/Llama-3.1-8B-Instruct --min-free-vram 20.0
# !python3 -u experiments/online_ttt/eval_hardened_120.py --model-id meta-llama/Llama-3.1-8B-Instruct --min-free-vram 20.0
            """
        ),
        md_cell("## 9. Inspect & Download All Saved `.tsv` Results"),
        code_cell(
            """
import glob
from pathlib import Path
from google.colab import files

res_dir = Path(os.environ['ORTHO_RESULTS_DIR'])
tsvs = sorted(res_dir.glob('*.tsv'))
print(f'Found {len(tsvs)} result TSV files in {res_dir}:')
for p in tsvs:
    print(f'\\n=== {p.name} ===')
    print(p.read_text(encoding='utf-8'))

# Bundle all TSVs into one zip for quick download back to your PC
out_zip = Path('/content/orthocartridges_results_tsvs.zip')
import zipfile
with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in tsvs:
        zf.write(p, arcname=p.name)
files.download(str(out_zip))
            """
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Colab notebook -> {NB_PATH} ({len(cells)} cells)")


def pack_zip() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in CLOUD_FILES:
            src = REPO_ROOT / rel
            assert src.exists(), f"Missing cloud bundle file: {src}"
            zf.write(src, arcname=rel)
    print(f"Packed {len(CLOUD_FILES)} OS-portable files -> {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_colab_notebook()
    pack_zip()
