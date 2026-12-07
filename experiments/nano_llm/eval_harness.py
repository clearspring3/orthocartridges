"""
IMMUTABLE EVALUATION & LOGGING HARNESS.
Do NOT modify during autonomous research experiments.
Evaluates any autoregressive language model on a fixed slice of val.bin
and records exact val_bpb (bits per byte) + hardware metrics to results.tsv.
"""

import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "fineweb_edu_gpt2"
RESULTS_TSV = REPO_ROOT / "experiments" / "nano_llm" / "results.tsv"

# Fixed evaluation slice: 524,288 tokens (1024 non-overlapping blocks of 512)
EVAL_SEQ_LEN = 512
EVAL_NUM_BLOCKS = 1024
EVAL_BATCH_SIZE = 4


def load_meta() -> dict:
    return json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))


def load_memmap(split: str) -> np.memmap:
    path = DATA_DIR / f"{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")
    return np.memmap(path, dtype=np.uint16, mode="r")


@torch.no_grad()
def evaluate_model(
    forward_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    device: str = "cuda",
    seq_len: int = EVAL_SEQ_LEN,
    num_blocks: int = EVAL_NUM_BLOCKS,
    batch_size: int = EVAL_BATCH_SIZE,
) -> dict:
    """Compute exact cross-entropy (nats/tok) and bits-per-byte (val_bpb) on fixed val.bin."""
    meta = load_meta()
    val_data = load_memmap("val")

    needed = num_blocks * seq_len + 1
    assert len(val_data) >= needed, f"val.bin too small: {len(val_data)} < {needed}"

    total_nll = 0.0
    total_tokens = 0
    torch.cuda.empty_cache()
    t0 = time.perf_counter()

    # Pre-slice deterministic non-overlapping blocks
    for start_blk in range(0, num_blocks, batch_size):
        end_blk = min(start_blk + batch_size, num_blocks)
        bsz = end_blk - start_blk
        x_np = np.empty((bsz, seq_len), dtype=np.int64)
        y_np = np.empty((bsz, seq_len), dtype=np.int64)
        for i, blk in enumerate(range(start_blk, end_blk)):
            pos = blk * seq_len
            chunk = val_data[pos : pos + seq_len + 1].astype(np.int64)
            x_np[i] = chunk[:-1]
            y_np[i] = chunk[1:]

        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = forward_logits_fn(x)
            # Slice to real vocab if model pads vocab_size for Tensor Core alignment
            logits = logits[..., : meta["vocab_size"]]
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")

        total_nll += float(loss.item())
        total_tokens += int(y.numel())

    torch.cuda.synchronize()
    eval_secs = time.perf_counter() - t0
    val_loss = total_nll / total_tokens
    val_bpb = val_loss / (math.log(2.0) * meta["val_bytes_per_token"])

    return {
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "eval_tokens": total_tokens,
        "eval_secs": eval_secs,
    }


def current_git_short_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def log_result(
    tag: str,
    val_bpb: float,
    val_loss: float,
    train_loss: float,
    steps: int,
    tokens_seen: int,
    tok_per_sec: float,
    peak_vram_gb: float,
    params_m: float,
    train_secs: float,
    notes: str = "",
) -> Path:
    RESULTS_TSV.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "timestamp\tcommit\ttag\tval_bpb\tval_loss\ttrain_loss\tsteps\t"
        "tokens_seen\ttok_per_sec\tpeak_vram_gb\tparams_m\ttrain_secs\tnotes\n"
    )
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text(header, encoding="utf-8")

    row = (
        f"{datetime.now().isoformat(timespec='seconds')}\t"
        f"{current_git_short_hash()}\t"
        f"{tag}\t"
        f"{val_bpb:.5f}\t"
        f"{val_loss:.5f}\t"
        f"{train_loss:.5f}\t"
        f"{steps}\t"
        f"{tokens_seen}\t"
        f"{tok_per_sec:.0f}\t"
        f"{peak_vram_gb:.2f}\t"
        f"{params_m:.2f}\t"
        f"{train_secs:.1f}\t"
        f"{notes.replace(chr(9), ' ').replace(chr(10), ' ')}\n"
    )
    with RESULTS_TSV.open("a", encoding="utf-8") as f:
        f.write(row)
    return RESULTS_TSV
