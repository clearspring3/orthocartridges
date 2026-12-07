"""
MUTABLE RESEARCH TARGET: Nano-LLM Frontier Engine (RTX 3070 8GB).
Exp 20: Weight-Tied Adaptive Input + Output Representations fused with:
  - Batched Muon (compiled Newton-Schulz) + momentum warmup
  - ResFormer Value Residuals + ReLU^2 MLP + QK-Norm + x0 skip + zero-init projections
  - True FlashAttention (MHA) + Triton 3.9 torch.compile
  - 0 WD on tied vocab + 1-sqrt WSD cooldown + Late-Tail EMA
  - GPU-resident 60M fresh FineWeb-Edu training shard

Goal: Shatter `val_bpb < 1.400` (Perplexity < 91.7 = 10x leap over Day-1 baseline 917)
within the strict 120-second wall-clock budget on RTX 3070.
"""

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import evaluate_model, load_memmap, log_result


@dataclass
class Config:
    vocab_size: int = 50257
    head_vocab: int = 2046     # +2 cluster pointers = 2048 (Tensor Core aligned)
    tail1_vocab: int = 8192    # next 8,192 tokens (tied rank d/2)
    seq_len: int = 512
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 512
    mlp_hidden: int = 2048
    # Batching
    micro_batch_size: int = 32
    grad_accum_steps: int = 1  # 32 * 1 * 512 = 16,384 tokens / optimizer step
    # Optimizer hyperparams (exp16 winning recipe)
    muon_lr: float = 0.040
    muon_momentum: float = 0.95
    muon_wd: float = 0.01
    vocab_lr: float = 1.5e-2
    scalar_lr: float = 8.0e-3
    min_lr_frac: float = 0.0
    warmup_frac: float = 0.05
    decay_frac: float = 0.25
    beta1: float = 0.85
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 1337


@torch.no_grad()
def batched_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched quintic Newton-Schulz over (K, M, N) matrices in BF16."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)
    norms = x.flatten(1).norm(dim=1).clamp_min(1e-7)[:, None, None]
    x = x / norms
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(1, 2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(1, 2)
    return x


class BatchedMuon(torch.optim.Optimizer):
    """Muon optimizer batching Newton-Schulz across same-shape 2D hidden weights."""

    def __init__(
        self,
        params,
        lr: float = 0.040,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        compile_ns: bool = False,
    ):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.ns_fn = torch.compile(batched_newtonschulz5) if compile_ns else batched_newtonschulz5

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            by_shape: dict[tuple[int, int], list[torch.nn.Parameter]] = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    by_shape[tuple(p.shape)].append(p)

            for (rows, cols), plist in by_shape.items():
                grads = torch.stack([p.grad for p in plist], dim=0)
                bufs = []
                for p in plist:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    bufs.append(st["buf"])
                buf_stack = torch.stack(bufs, dim=0)
                buf_stack.lerp_(grads, 1.0 - beta)
                updates = grads.lerp(buf_stack, beta)
                orths = self.ns_fn(updates, steps=5)
                scale = max(1.0, rows / cols) ** 0.5
                for i, p in enumerate(plist):
                    self.state[p]["buf"].copy_(buf_stack[i])
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orths[i].to(p.dtype), alpha=-lr * scale)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device: str = "cpu"):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos[:, :, : x.shape[2], :].to(x.dtype)
    sin = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class TiedAdaptiveVocab(nn.Module):
    """
    Weight-Tied Adaptive Input + Adaptive Softmax Output over all 50,257 GPT-2 tokens.
    - Head (top 2,046 tokens): full d_model, tied between input embedding & head logits.
    - Tail 1 (next 8,192 tokens): d_model // 2, tied between input & tail1 logits + projection.
    - Tail 2 (remaining 40,019 tokens): d_model // 4, tied between input & tail2 logits + projection.
    Input embedding is 100% branchless (torch.compile / Triton friendly).
    Output loss is 100% exact over all 50,257 tokens (zero approximation).
    """

    def __init__(self, cfg: Config, orig_to_rank: torch.Tensor):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.c1 = cfg.head_vocab
        self.c2 = cfg.head_vocab + cfg.tail1_vocab
        self.t1_size = cfg.tail1_vocab
        self.t2_size = cfg.vocab_size - self.c2

        self.register_buffer("orig_to_rank", orig_to_rank, persistent=False)

        # Head weights: rows 0..c1-1 are tied with head token embeddings; rows c1, c1+1 are cluster pointers
        self.head_weight = nn.Parameter(torch.empty(self.c1 + 2, cfg.d_model))
        self.head_bias = nn.Parameter(torch.zeros(self.c1 + 2))

        # Tail 1: projection (d1, d_model) + tied vocab weight (t1_size, d1)
        d1 = cfg.d_model // 2
        self.tail1_proj = nn.Parameter(torch.empty(d1, cfg.d_model))
        self.tail1_weight = nn.Parameter(torch.empty(self.t1_size, d1))
        self.tail1_bias = nn.Parameter(torch.zeros(self.t1_size))

        # Tail 2: projection (d2, d_model) + tied vocab weight (t2_size, d2)
        d2 = cfg.d_model // 4
        self.tail2_proj = nn.Parameter(torch.empty(d2, cfg.d_model))
        self.tail2_weight = nn.Parameter(torch.empty(self.t2_size, d2))
        self.tail2_bias = nn.Parameter(torch.zeros(self.t2_size))

        nn.init.normal_(self.head_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.tail1_proj, mean=0.0, std=0.02)
        nn.init.normal_(self.tail1_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.tail2_proj, mean=0.0, std=0.02)
        nn.init.normal_(self.tail2_weight, mean=0.0, std=0.02)
        # Initialize cluster pointer biases to log-odds prior (head~72%, tail1~17.5%, tail2~10.5%)
        with torch.no_grad():
            self.head_bias[self.c1] = math.log(0.175 * self.c1 / 0.72)
            self.head_bias[self.c1 + 1] = math.log(0.105 * self.c1 / 0.72)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        """Branchless, Triton-friendly weight-tied adaptive input embedding."""
        r = self.orig_to_rank[idx]
        r_head = r.clamp(max=self.c1 - 1)
        r_t1 = (r - self.c1).clamp(0, self.t1_size - 1)
        r_t2 = (r - self.c2).clamp(0, self.t2_size - 1)

        e_head = F.embedding(r_head, self.head_weight)
        e_t1 = F.embedding(r_t1, self.tail1_weight) @ self.tail1_proj
        e_t2 = F.embedding(r_t2, self.tail2_weight) @ self.tail2_proj

        is_head = (r < self.c1).unsqueeze(-1)
        is_t1 = (r < self.c2).unsqueeze(-1)
        return torch.where(is_head, e_head, torch.where(is_t1, e_t1, e_t2))

    def compute_loss(self, h: torch.Tensor, targets_orig: torch.Tensor) -> torch.Tensor:
        h_flat = h.reshape(-1, h.size(-1))
        r = self.orig_to_rank[targets_orig.reshape(-1)]
        n_tok = r.numel()

        in_t1 = (r >= self.c1) & (r < self.c2)
        in_t2 = r >= self.c2
        head_targets = torch.where(in_t1, self.c1, torch.where(in_t2, self.c1 + 1, r))

        head_logits = F.linear(h_flat, self.head_weight, self.head_bias)
        total_nll = F.cross_entropy(head_logits.float(), head_targets, reduction="sum")

        idx1 = in_t1.nonzero(as_tuple=True)[0]
        if idx1.numel() > 0:
            h1 = F.linear(h_flat[idx1], self.tail1_proj)
            t1_logits = F.linear(h1, self.tail1_weight, self.tail1_bias)
            total_nll = total_nll + F.cross_entropy(t1_logits.float(), r[idx1] - self.c1, reduction="sum")

        idx2 = in_t2.nonzero(as_tuple=True)[0]
        if idx2.numel() > 0:
            h2 = F.linear(h_flat[idx2], self.tail2_proj)
            t2_logits = F.linear(h2, self.tail2_weight, self.tail2_bias)
            total_nll = total_nll + F.cross_entropy(t2_logits.float(), r[idx2] - self.c2, reduction="sum")

        return total_nll / n_tok

    @torch.no_grad()
    def full_log_probs(self, h: torch.Tensor) -> torch.Tensor:
        orig_shape = h.shape[:-1]
        h_flat = h.reshape(-1, h.size(-1))
        head_lp = F.log_softmax(F.linear(h_flat, self.head_weight, self.head_bias).float(), dim=-1)
        t1_lp = head_lp[:, self.c1 : self.c1 + 1] + F.log_softmax(
            F.linear(F.linear(h_flat, self.tail1_proj), self.tail1_weight, self.tail1_bias).float(), dim=-1
        )
        t2_lp = head_lp[:, self.c1 + 1 : self.c1 + 2] + F.log_softmax(
            F.linear(F.linear(h_flat, self.tail2_proj), self.tail2_weight, self.tail2_bias).float(), dim=-1
        )
        ranked_lp = torch.cat([head_lp[:, : self.c1], t1_lp, t2_lp], dim=-1)
        orig_lp = ranked_lp.index_select(-1, self.orig_to_rank)
        return orig_lp.view(*orig_shape, self.vocab_size)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.ZERO_INIT = True
        self.v_lambda = nn.Parameter(torch.tensor(0.5)) if layer_idx > 0 else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if v0 is None:
            v0 = v
        else:
            lam = torch.sigmoid(self.v_lambda).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        q = rms_norm(q)
        k = rms_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y), v0


class ReLU2MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)
        self.fc2.ZERO_INIT = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.mlp = ReLU2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, v0 = self.attn(rms_norm(x), cos, sin, v0)
        x = x + attn_out
        x = x + self.mlp(rms_norm(x))
        return x, v0


class TransformerBody(nn.Module):
    """Compiled transformer trunk taking pre-embedded tokens -> normalized hidden states."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layer,), 0.1))
        cos, sin = precompute_rope(cfg.seq_len, cfg.d_model // cfg.n_head, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rms_norm(x)
        x0 = x
        v0 = None
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            x, v0 = block(x, self.rope_cos, self.rope_sin, v0)
        return rms_norm(x)


class NanoLLM(nn.Module):
    def __init__(self, cfg: Config, orig_to_rank: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.vocab = TiedAdaptiveVocab(cfg, orig_to_rank)
        self.body = TransformerBody(cfg)

        for m in self.body.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "ZERO_INIT", False):
                    nn.init.zeros_(m.weight)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Used by immutable eval_harness.py: returns exact full-vocab log-probs."""
        x = self.vocab.embed(idx)
        h = self.body(x)
        return self.vocab.full_log_probs(h)


def compute_train_freq_ranking(train_np: np.ndarray, vocab_size: int) -> torch.Tensor:
    counts = np.bincount(train_np, minlength=vocab_size)
    order = np.argsort(-counts, kind="stable")
    orig_to_rank = np.empty(vocab_size, dtype=np.int64)
    orig_to_rank[order] = np.arange(vocab_size, dtype=np.int64)
    return torch.from_numpy(orig_to_rank)


def verify_exactness_and_causality(model: NanoLLM, device: str) -> None:
    model.eval()
    with torch.no_grad():
        x = torch.randint(0, model.cfg.vocab_size, (2, 32), device=device)
        y = torch.randint(0, model.cfg.vocab_size, (2, 32), device=device)
        h = model.body(model.vocab.embed(x))
        lp = model.vocab.full_log_probs(h)
        prob_sum_err = (lp.exp().sum(dim=-1) - 1.0).abs().max().item()
        loss_fast = model.vocab.compute_loss(h, y).item()
        loss_full = F.cross_entropy(lp.reshape(-1, model.cfg.vocab_size), y.reshape(-1)).item()
        diff = abs(loss_fast - loss_full)
        assert prob_sum_err < 1e-4, f"Prob sum error too large: {prob_sum_err}"
        assert diff < 1e-4, f"Adaptive loss mismatch: fast={loss_fast} vs full={loss_full}"

        x2 = x.clone()
        x2[:, 16:] = (x2[:, 16:] + 1) % model.cfg.vocab_size
        h2 = model.body(model.vocab.embed(x2))
        causal_err = (h[:, :16] - h2[:, :16]).abs().max().item()
        assert causal_err < 1e-5, f"CAUSALITY LEAK DETECTED: err={causal_err}"
        print(f"Checks PASSED: sum(P) err={prob_sum_err:.2e}, loss err={diff:.2e}, causality err={causal_err:.2e}")


def get_lr_mult(progress: float, cfg: Config) -> float:
    progress = min(max(progress, 0.0), 1.0)
    if progress < cfg.warmup_frac:
        return (progress + 1e-6) / cfg.warmup_frac
    decay_start = 1.0 - cfg.decay_frac
    if progress < decay_start:
        return 1.0
    decay_ratio = (progress - decay_start) / max(1e-6, cfg.decay_frac)
    return cfg.min_lr_frac + (1.0 - math.sqrt(decay_ratio)) * (1.0 - cfg.min_lr_frac)


def sample_batch_gpu(
    data_gpu: torch.Tensor,
    offsets_gpu: torch.Tensor,
    batch_size: int,
    max_start: int,
    gen_gpu: torch.Generator,
):
    starts = torch.randint(0, max_start, (batch_size, 1), device=data_gpu.device, generator=gen_gpu)
    chunks = data_gpu[starts + offsets_gpu].to(dtype=torch.long)
    return chunks[:, :-1].contiguous(), chunks[:, 1:].contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--tokens", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--swa", action="store_true")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--mbs", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--muon-lr", type=float, default=0.040)
    parser.add_argument("--vocab-lr", type=float, default=1.5e-2)
    parser.add_argument("--save-ckpt", type=str, default="", help="Optional path to save final model checkpoint")
    parser.add_argument("--tag", type=str, default="exp20_tied_adaptive_512x6_10x")
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args()

    cfg = Config(
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        mlp_hidden=4 * args.d_model,
        micro_batch_size=args.mbs,
        grad_accum_steps=args.grad_accum,
        muon_lr=args.muon_lr,
        vocab_lr=args.vocab_lr,
    )
    device = "cuda"
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_np_i32 = np.array(load_memmap("train"), dtype=np.int32)
    orig_to_rank = compute_train_freq_ranking(train_np_i32, cfg.vocab_size)
    train_gpu = torch.from_numpy(train_np_i32).to(device)
    offsets_gpu = torch.arange(cfg.seq_len + 1, dtype=torch.long, device=device).unsqueeze(0)
    max_start = len(train_gpu) - cfg.seq_len - 1
    gpu_gen = torch.Generator(device=device).manual_seed(cfg.seed)
    del train_np_i32

    model = NanoLLM(cfg, orig_to_rank).to(device)
    verify_exactness_and_causality(model, device)

    n_params = sum(p.numel() for p in model.parameters())
    params_m = n_params / 1e6

    muon_params, vocab_params, scalar_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("vocab.") and "proj" not in name:
            vocab_params.append(p)
        elif p.dim() >= 2:
            muon_params.append(p)
        else:
            scalar_params.append(p)

    opt_muon = BatchedMuon(
        muon_params,
        lr=cfg.muon_lr,
        momentum=cfg.muon_momentum,
        weight_decay=cfg.muon_wd,
        compile_ns=args.compile,
    )
    opt_adam = torch.optim.AdamW(
        [
            {"params": vocab_params, "lr": cfg.vocab_lr, "weight_decay": 0.0, "base_lr": cfg.vocab_lr},
            {"params": scalar_params, "lr": cfg.scalar_lr, "weight_decay": 0.0, "base_lr": cfg.scalar_lr},
        ],
        betas=(cfg.beta1, cfg.beta2),
        fused=True,
    )
    clip_params = vocab_params + scalar_params

    # Compile embed + body together as one fused Triton forward graph!
    def embed_and_body(idx: torch.Tensor) -> torch.Tensor:
        return model.body(model.vocab.embed(idx))

    if args.compile:
        print("Compiling tied adaptive embed + transformer body with torch.compile (Triton)...")
        compiled_trunk = torch.compile(embed_and_body)
        model.train()
        dx = torch.randint(0, cfg.vocab_size, (cfg.micro_batch_size, cfg.seq_len), device=device)
        dy = torch.randint(0, cfg.vocab_size, (cfg.micro_batch_size, cfg.seq_len), device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dh = compiled_trunk(dx)
            dloss = model.vocab.compute_loss(dh, dy)
        dloss.backward()
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        shape_counts: dict[tuple[int, int], int] = defaultdict(int)
        for p in muon_params:
            shape_counts[tuple(p.shape)] += 1
        for (rows, cols), k in shape_counts.items():
            dummy_g = torch.randn((k, rows, cols), device=device, dtype=torch.float32)
            _ = opt_muon.ns_fn(dummy_g, steps=5)
            del dummy_g
        del dx, dy, dh, dloss
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    else:
        compiled_trunk = embed_and_body
        model.train()

    torch.cuda.reset_peak_memory_stats()

    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.seq_len
    mode_str = f"Target tokens: {args.tokens:,}" if args.tokens > 0 else f"Budget: {args.budget:.0f}s"
    print(f"=== Nano-LLM Run: {args.tag} (TIED ADAPTIVE d={cfg.d_model} L={cfg.n_layer} H={cfg.n_head} compile={args.compile}) ===")
    print(
        f"Params: {params_m:.2f}M (Muon: {sum(p.numel() for p in muon_params)/1e6:.2f}M, "
        f"TiedVocab: {sum(p.numel() for p in vocab_params)/1e6:.2f}M) | Tokens/step: {tokens_per_step:,} | {mode_str}"
    )

    t_start = time.perf_counter()
    step = 0
    tokens_seen = 0
    last_train_loss = float("nan")
    swa_state: list[torch.Tensor] | None = None
    swa_count = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if args.tokens > 0:
            if tokens_seen >= args.tokens:
                break
            progress = tokens_seen / args.tokens
        else:
            if elapsed >= args.budget:
                break
            progress = elapsed / args.budget

        mult = get_lr_mult(progress, cfg)
        mom = 0.85 + min(progress / 0.08, 1.0) * (cfg.muon_momentum - 0.85)
        for pg in opt_muon.param_groups:
            pg["lr"] = cfg.muon_lr * mult
            pg["momentum"] = mom
        for pg in opt_adam.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=device)

        for _ in range(cfg.grad_accum_steps):
            x, y = sample_batch_gpu(train_gpu, offsets_gpu, cfg.micro_batch_size, max_start, gpu_gen)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = compiled_trunk(x)
                loss = model.vocab.compute_loss(h, y)
                loss_scaled = loss / cfg.grad_accum_steps
            loss_scaled.backward()
            step_loss_t += loss.detach() / cfg.grad_accum_steps

        torch.nn.utils.clip_grad_norm_(clip_params, cfg.grad_clip)
        opt_muon.step()
        opt_adam.step()

        step += 1
        tokens_seen += tokens_per_step

        if args.swa and progress >= 0.92 and step % 6 == 0:
            with torch.no_grad():
                params_list = [p.detach() for p in model.parameters()]
                if swa_state is None:
                    swa_state = [p.clone() for p in params_list]
                    swa_count = 1
                else:
                    swa_count += 1
                    torch._foreach_lerp_(swa_state, params_list, 0.25)

        if step == 1 or step % 100 == 0:
            last_train_loss = float(step_loss_t.item())
            now = time.perf_counter() - t_start
            tps = tokens_seen / max(now, 1e-6)
            print(f"  step {step:4d} | t={now:5.1f}s | mult={mult:.2f} | train_loss={last_train_loss:.4f} | {tps:,.0f} tok/s")

    last_train_loss = float(step_loss_t.item())
    torch.cuda.synchronize()
    train_secs = time.perf_counter() - t_start
    tok_per_sec = tokens_seen / max(train_secs, 1e-6)
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    if args.swa and swa_state is not None:
        with torch.no_grad():
            for p, s_p in zip(model.parameters(), swa_state):
                p.copy_(s_p)
        print(f"Applied Late-Tail EMA across {swa_count} cooldown snapshots.")

    model.eval()
    torch.cuda.empty_cache()
    print("\nRunning fixed held-out validation (524,288 tokens)...")
    eval_res = evaluate_model(model, device=device)

    if args.save_ckpt:
        from pathlib import Path
        ckpt_path = Path(args.save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "cfg": cfg.__dict__,
                "orig_to_rank": orig_to_rank.cpu(),
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "val_bpb": eval_res["val_bpb"],
                "val_loss": eval_res["val_loss"],
                "tag": args.tag,
            },
            ckpt_path,
        )
        print(f"Saved frozen checkpoint to: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    tsv_path = log_result(
        tag=args.tag,
        val_bpb=eval_res["val_bpb"],
        val_loss=eval_res["val_loss"],
        train_loss=last_train_loss,
        steps=step,
        tokens_seen=tokens_seen,
        tok_per_sec=tok_per_sec,
        peak_vram_gb=peak_vram_gb,
        params_m=params_m,
        train_secs=train_secs,
        notes=args.notes,
    )

    print("\n=== RESULT SUMMARY ===")
    print(f"val_bpb:      {eval_res['val_bpb']:.5f}   (LOWER IS BETTER)")
    print(f"val_loss:     {eval_res['val_loss']:.5f} nats/tok")
    print(f"train_loss:   {last_train_loss:.5f}")
    print(f"steps:        {step} ({tokens_seen:,} tokens)")
    print(f"throughput:   {tok_per_sec:,.0f} tok/s")
    print(f"peak_vram:    {peak_vram_gb:.2f} GB")
    print(f"logged to:    {tsv_path}")


if __name__ == "__main__":
    main()
