"""
REVIEWER PROOF #1: Does 256-token Metacognitive Dual-Memory (+1.9MB LoRA) actually BEAT
giving frozen Qwen3-1.7B an 8x-16x LONGER native KV-cache context window (2048 / 4096 tokens)
on post-cutoff 2026 Python & C++ codebases?
"""

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metacognitive_ttt import MetacognitiveHippocampus  # noqa: E402
from qwen_metacognitive_ttt import (  # noqa: E402
    ElasticLoRATTT,
    MODEL_ID,
    attach_top_layer_fast_lora,
    eval_qwen_stream,
    tokenize_files,
)

# Set HF_HOME in your environment to override the default HuggingFace cache directory.


@torch.no_grad()
def eval_frozen_long_context(
    model,
    tokens: np.ndarray,
    bytes_per_token: float,
    total_eval_tokens: int,
    ctx_len: int,
    device: str = "cuda",
    label: str = "frozen_long",
) -> dict:
    """Evaluate frozen Qwen3-1.7B using full non-overlapping `ctx_len`-token KV-cache windows."""
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    num_chunks = total_eval_tokens // ctx_len
    total_nll = 0.0
    total_toks = 0
    t0 = time.perf_counter()

    for c in range(num_chunks):
        pos = c * ctx_len
        chunk = tokens[pos : pos + ctx_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            # Chunk lm_head in 512-token slices to avoid OOMing 8GB VRAM on 152K vocab!
            for s in range(0, ctx_len, 512):
                logits = model.lm_head(h[:, s : s + 512])
                loss_sum = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y[:, s : s + 512].reshape(-1),
                    reduction="sum",
                ).item()
                total_nll += loss_sum
                total_toks += min(512, ctx_len - s)

    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    val_loss = total_nll / total_toks
    val_bpb = val_loss / (math.log(2.0) * bytes_per_token)
    ppl = math.exp(val_loss)
    print(
        f"[{label:30s}] ctx={ctx_len:4d} | bpb={val_bpb:.5f} | loss={val_loss:.4f} | "
        f"PPL={ppl:5.2f} | peak_vram={peak_gb:.2f}GB | {secs:.1f}s"
    )
    return {"label": label, "ctx": ctx_len, "bpb": val_bpb, "ppl": ppl, "vram": peak_gb, "secs": secs}


def main() -> None:
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map=device, local_files_only=True, use_kernels=False
    )
    model.eval()
    adapters = attach_top_layer_fast_lora(model, n_top_layers=6, rank=8)
    hipp = MetacognitiveHippocampus(model.config.hidden_size, model.config.vocab_size, capacity=16384, device=device)
    ttt = ElasticLoRATTT(model, adapters, lr=2.5e-3, elastic_decay=0.005)

    # Exact same post-cutoff 2026 Python & C++ streams (65,536 tokens = 256*256 = 16*4096)
    import transformers
    tf_models = Path(transformers.__file__).resolve().parent / "models"
    py_files = sorted((Path(__file__).resolve().parents[2] / "experiments").glob("**/*.py"))
    for pat in ["*qwen3_5*/modeling_*.py", "*gemma4*/modeling_*.py", "*gemma3*/modeling_*.py", "*glm4*/modeling_*.py", "*deepseek*/modeling_*.py"]:
        py_files.extend(sorted(tf_models.glob(pat)))
    if len(py_files) < 15:
        py_files.extend(sorted(tf_models.glob("**/modeling_*.py"))[:30])
    py_toks, py_bpt = tokenize_files(tok, py_files, target_tokens=70_000)

    cpp_files = sorted((Path(torch.__file__).resolve().parent / "include" / "ATen").glob("**/*.h"))[:100]
    cpp_toks, cpp_bpt = tokenize_files(tok, cpp_files, target_tokens=70_000)

    total_toks = 65_536  # Divisible cleanly by 256, 1024, 2048, 4096!

    for name, toks, bpt in [("POST-CUTOFF 2026 PYTHON", py_toks, py_bpt), ("POST-CUTOFF TORCH 2.11 C++", cpp_toks, cpp_bpt)]:
        print(f"\n=== {name} ({total_toks:,} exact tokens) ===")
        ttt.reset_to_frozen()
        eval_frozen_long_context(model, toks, bpt, total_toks, ctx_len=256, label="frozen_ctx_256")
        eval_frozen_long_context(model, toks, bpt, total_toks, ctx_len=1024, label="frozen_ctx_1024 (4x ctx)")
        eval_frozen_long_context(model, toks, bpt, total_toks, ctx_len=2048, label="frozen_ctx_2048 (8x ctx)")
        eval_frozen_long_context(model, toks, bpt, total_toks, ctx_len=4096, label="frozen_ctx_4096 (16x ctx)")
        ttt.reset_to_frozen(); hipp.reset()
        eval_qwen_stream(model, toks, bpt, total_toks // 256, hipp=hipp, ttt=ttt, wake_thresh=0.15, label="OURS_256ctx_DualMem_1.9MB")


if __name__ == "__main__":
    main()
