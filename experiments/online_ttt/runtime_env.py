"""
Cross-Platform Runtime Environment Helper (`runtime_env.py`) for OrthoCartridges.

Makes all OrthoCartridges scripts 100% OS-portable across:
  - Local workstation GPUs (e.g., RTX 3070 8 GB)
  - Google Colab (T4 16 GB FP16, L4 24 GB BF16, A100 40/80 GB BF16 — with Google Drive persistence!)
  - Linux cloud GPUs (RunPod / Vast.ai / Lambda — RTX 4090, A100, H100)

Environment variable overrides (optional):
  ORTHO_CKPT_DIR    : where compiled 10 MB cartridges are cached (e.g. Google Drive path on Colab!)
  ORTHO_RESULTS_DIR : where .tsv result/stats tables are written
  HF_HOME           : HuggingFace model cache directory
"""

import os
import re
import sys
from pathlib import Path

import torch

ONLINE_TTT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ONLINE_TTT_DIR.parents[1]

# Default local Windows HF cache if it exists; otherwise honor standard HF_HOME / ~/.cache/huggingface
# Respect user/environment HF_HOME if set; otherwise default to HuggingFace's standard cache location.

if str(ONLINE_TTT_DIR) not in sys.path:
    sys.path.insert(0, str(ONLINE_TTT_DIR))

CKPT_DIR = Path(os.environ.get("ORTHO_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
RESULTS_DIR = Path(os.environ.get("ORTHO_RESULTS_DIR", str(ONLINE_TTT_DIR)))


def model_slug(model_id: str) -> str:
    """Clean filename-safe tag for non-default models (empty string for default Qwen3-1.7B)."""
    if model_id == "Qwen/Qwen3-1.7B":
        return ""
    raw = model_id.split("/")[-1].lower()
    return "__" + re.sub(r"[^a-z0-9._-]+", "_", raw)


def ckpt_path(stem: str, model_id: str = "Qwen/Qwen3-1.7B", seed: int | None = None) -> Path:
    suf = model_slug(model_id)
    if seed is not None and seed != 42:
        suf += f"__seed{seed}"
    return CKPT_DIR / f"{stem}{suf}.pt"


def results_path(stem: str, model_id: str = "Qwen/Qwen3-1.7B", seed: int | None = None) -> Path:
    suf = model_slug(model_id)
    if seed is not None and seed != 42:
        suf += f"__seed{seed}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{stem}{suf}.tsv"


def get_compute_dtype() -> torch.dtype:
    """Use native BF16 on Ampere+ (SM >= 8.0: RTX 3070, L4, A100, H100); use fast hardware FP16 on Turing (T4 SM 7.5)."""
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def check_vram_guard(min_free_vram_gb: float) -> tuple[float, float, str]:
    if not torch.cuda.is_available():
        raise SystemExit("ABORTED: No CUDA GPU detected.")
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gb, total_gb = free_b / 1e9, total_b / 1e9
    name = torch.cuda.get_device_name(0)
    dtype = get_compute_dtype()
    print(f"GPU detected: {name} | {free_gb:.2f} GB free / {total_gb:.2f} GB total | compute_dtype={dtype}")
    if free_gb < min_free_vram_gb:
        raise SystemExit(f"ABORTED (VRAM guard): Only {free_gb:.2f} GB free (need >= {min_free_vram_gb:.1f} GB).")
    return free_gb, total_gb, name


def adaptive_batch_size(doc_chars: int, free_vram_gb: float, default_bs: int = 6) -> int:
    """Scale generation batch size smoothly based on LIVE remaining free VRAM after model load."""
    live_free = torch.cuda.mem_get_info(0)[0] / 1e9 if torch.cuda.is_available() else free_vram_gb
    if live_free >= 50.0:
        cap = 24
    elif live_free >= 24.0:
        cap = 14
    elif live_free >= 12.0:
        cap = 8
    elif live_free >= 6.0:
        cap = 4
    else:
        cap = 2

    if doc_chars > 14000:
        return 1 if live_free < 14.0 else (2 if live_free < 30.0 else 6)
    if doc_chars > 7000:
        return 1 if live_free < 8.0 else (2 if live_free < 16.0 else 6)
    if doc_chars > 3500:
        return 1 if live_free < 7.0 else (2 if live_free < 12.0 else min(cap, 8))
    if doc_chars > 1600:
        return 2 if live_free < 8.0 else (4 if live_free < 14.0 else min(cap, 12))
    return cap


def format_chat_prompt(tok, system_prompt: str, user_content: str) -> str:
    """Architecture-agnostic chat template formatting (disables thinking on Qwen3; standard on Llama/Mistral/Gemma)."""
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_hf_model_and_tokenizer(model_id: str, compute_dtype: torch.dtype | None = None):
    """Try 100% offline cache first; automatically download from HuggingFace Hub on fresh Colab/cloud VMs."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = compute_dtype or get_compute_dtype()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    def _load(local_only: bool):
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only, token=hf_token)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        kwargs = dict(dtype=dtype, device_map="cuda", local_files_only=local_only, token=hf_token)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, use_kernels=False, **kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        return tok, model

    try:
        print(f"Loading `{model_id}` ({dtype}) from local HF cache...")
        tok, model = _load(local_only=True)
    except Exception:
        print(f"Not found in local cache — downloading `{model_id}` from HuggingFace Hub ({dtype})...")
        tok, model = _load(local_only=False)

    model.eval()
    return tok, model, dtype
