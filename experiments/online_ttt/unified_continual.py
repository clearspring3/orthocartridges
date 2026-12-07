"""
STAGE 1: UNIFIED HIPPOCAMPUS-GATED CORTICAL PLASTICITY + BLIND MULTI-DOMAIN CONTINUAL LEARNING.

Tests the ultimate continual-learning stress test WITHOUT manual resets or human domain labels:
  Stream: FineWeb-Edu (64 blk) -> OOD Python (128 blk) -> OOD C++ (128 blk)
          -> Return to FineWeb-Edu (64 blk) -> Return to OOD Python (64 blk)

Two Original Mechanisms:
  1. Hippocampus-Gated Cortical Plasticity:
     The Metacognitive Hippocampus runs on every block (fast, 0 backprop).
     Cortical fast-weight plasticity (Elastic TTT) SLEEPS (0 backprop!) whenever
     ema_lam < wake_thresh (familiar domain), and WAKES AUTOMATICALLY when sustained
     hippocampal advantage (ema_lam >= wake_thresh) signals a novel/OOD regime!
  2. Blind Domain-Routed Episodic Memory Bank (Self-Organizing Cortical Consolidation):
     Maintains a bank of lightweight fast-weight snapshots keyed by the running
     hidden-state centroid of each discovered regime. When a sudden domain shift is
     detected (centroid cosine drop), the system automatically:
       - Consolidates (saves) the current fast-weight delta into the bank, and
       - Either recalls a previously learned fast-weight episode (if returning to a known
         domain like Python or FineWeb!) OR spawns a clean fresh episode from frozen theta_0!
     ZERO human domain labels! ZERO manual resets!
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nano_llm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from eval_harness import EVAL_SEQ_LEN, load_memmap, load_meta  # noqa: E402
from metacognitive_ttt import (  # noqa: E402
    MetacognitiveHippocampus,
    SubBlockElasticTTT,
    build_ood_torch_cpp_stream,
)
from ttt_lab import CKPT_PATH, build_ood_python_stream, load_frozen_champion  # noqa: E402


class SelfOrganizingMemoryBank:
    """
    Blind Domain-Routed Fast-Weight + Episodic Bank (Zero Human Domain Labels).
    Tracks running hidden-state centroid; detects regime shifts automatically via cosine
    similarity drop; saves/recalls fast-weight deltas + hippocampal gate per regime.
    """

    def __init__(self, ttt: SubBlockElasticTTT, hipp: MetacognitiveHippocampus, shift_thresh: float = 0.72):
        self.ttt = ttt
        self.hipp = hipp
        self.shift_thresh = shift_thresh
        self.slots: list[dict] = []
        self.active_slot: int | None = None
        self.switches: list[tuple[int, str]] = []
        self.pending_shift_c: torch.Tensor | None = None

    @staticmethod
    def _token_signature(x_block: torch.Tensor) -> torch.Tensor:
        """Strictly causal 512-dim hashed unigram+bigram input signature (zero target y, 0.05ms)."""
        t0 = x_block.reshape(-1)
        t1 = F.pad(t0[:-1], (1, 0), value=0)
        b1 = (t0 * 2654435761) & 255
        b2 = (((t1 * 1315423911) ^ (t0 * 2654435761)) & 255) + 256
        sig = torch.zeros(512, device=x_block.device, dtype=torch.float32)
        sig.scatter_add_(0, b1, torch.ones_like(b1, dtype=torch.float32))
        sig.scatter_add_(0, b2, torch.ones_like(b2, dtype=torch.float32))
        return F.normalize(sig.sqrt(), dim=-1)

    @torch.no_grad()
    def _extract_deltas(self) -> list[torch.Tensor]:
        return [(p.detach() - p0).to(torch.bfloat16).cpu() for p, p0 in zip(self.ttt.params, self.ttt.theta0)]

    @torch.no_grad()
    def _apply_deltas(self, deltas: list[torch.Tensor]) -> None:
        for p, p0, d in zip(self.ttt.params, self.ttt.theta0, deltas):
            p.copy_(p0 + d.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def route_before_block(self, block_idx: int, x_block: torch.Tensor) -> bool:
        """Returns True if a regime switch occurred (with 1-block hysteresis against stray docstrings)."""
        cur_c = self._token_signature(x_block)
        if self.active_slot is None:
            self.slots.append(
                {
                    "centroid": cur_c.clone(),
                    "deltas": self._extract_deltas(),
                    "gate_w": self.hipp.gate_w.detach().clone(),
                    "blocks": 1,
                }
            )
            self.active_slot = 0
            return False

        # Find closest existing slot
        sims = [float((cur_c * s["centroid"]).sum().item()) for s in self.slots]
        sim_active = sims[self.active_slot]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        # Stay in active slot if it is the best match and above threshold
        if best_idx == self.active_slot and sim_active >= self.shift_thresh:
            self.pending_shift_c = None
            slot = self.slots[self.active_slot]
            # Smoothly anchor centroid only during the first 16 blocks so it never drifts into another domain!
            if slot["blocks"] < 16:
                slot["centroid"] = F.normalize(0.90 * slot["centroid"] + 0.10 * cur_c, dim=-1)
            slot["blocks"] += 1
            return False

        # Hysteresis: require 2 consecutive off-slot blocks before switching (prevents single-docstring flips)
        if self.pending_shift_c is None:
            self.pending_shift_c = cur_c.clone()
            return False
        avg_c = F.normalize(0.5 * (self.pending_shift_c + cur_c), dim=-1)
        self.pending_shift_c = None

        # Re-evaluate against all slots using the 2-block averaged signature
        avg_sims = [float((avg_c * s["centroid"]).sum().item()) for s in self.slots]
        best_idx = int(np.argmax(avg_sims))
        best_sim = avg_sims[best_idx]
        if best_idx == self.active_slot and best_sim >= self.shift_thresh:
            return False

        # REGIME SWITCH CONFIRMED! Save active slot's consolidated deltas + gate
        self.slots[self.active_slot]["deltas"] = self._extract_deltas()
        self.slots[self.active_slot]["gate_w"] = self.hipp.gate_w.detach().clone()

        if best_sim >= self.shift_thresh and best_idx != self.active_slot:
            self._apply_deltas(self.slots[best_idx]["deltas"])
            self.hipp.gate_w.copy_(self.slots[best_idx]["gate_w"])
            self.active_slot = best_idx
            self.switches.append((block_idx, f"RECALL_SLOT_{best_idx}(sim={best_sim:.3f})"))
            return True
        else:
            self.ttt.reset_to_frozen()
            self.hipp.gate_w.copy_(torch.tensor([5.0, 1.0, 1.0, -2.2], device=self.hipp.device))
            new_idx = len(self.slots)
            self.slots.append(
                {
                    "centroid": avg_c.clone(),
                    "deltas": self._extract_deltas(),
                    "gate_w": self.hipp.gate_w.detach().clone(),
                    "blocks": 2,
                }
            )
            self.active_slot = new_idx
            self.switches.append((block_idx, f"NEW_SLOT_{new_idx}(prev_sim={avg_sims[self.active_slot if new_idx==0 else 0]:.3f})"))
            return True


def run_blind_sequence(
    model: T.NanoLLM,
    segments: list[tuple[str, np.ndarray, float, int]],
    mode: str,  # "frozen", "unified_blind"
    device: str = "cuda",
) -> dict:
    """Run a continuous multi-domain stream with ZERO manual resets between segments."""
    cfg = model.cfg
    hipp = MetacognitiveHippocampus(cfg.d_model, cfg.vocab_size, capacity=16384, device=device)
    ttt = SubBlockElasticTTT(model, base_lr=6e-4, vocab_lr_mult=4.0, elastic_decay=0.008, sub_len=128)
    bank = SelfOrganizingMemoryBank(ttt, hipp, shift_thresh=0.72)

    model.eval()
    ttt.reset_to_frozen()
    hipp.reset()

    ema_lam = 0.0
    wake_thresh = 0.22  # Cortical plasticity wakes ONLY when sustained hippocampal gate >= 0.22!
    global_blk = 0
    seg_results = []
    t_all = time.perf_counter()

    for seg_name, tokens, bpt, n_blks in segments:
        seg_nll = 0.0
        seg_toks = 0
        ttt_awake_blks = 0
        lams = []

        for b in range(n_blks):
            pos = b * EVAL_SEQ_LEN
            chunk = tokens[pos : pos + EVAL_SEQ_LEN + 1].astype(np.int64)
            x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
            y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)

            if mode == "unified_blind":
                # Blind domain detection using 0.05ms causal token signature (zero extra forward pass!)
                switched = bank.route_before_block(global_blk, x[0])
                if switched:
                    ema_lam = 0.0

            # 1. SCORE FIRST (strictly causal)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e = model.vocab.embed(x)
                h = model.body(e)
                base_lp = model.vocab.full_log_probs(h)[0]
                if mode == "unified_blind":
                    final_lp, cache = hipp.query_block(base_lp, h[0], e[0], x[0])
                    cur_lam = cache["mean_lam"]
                    lams.append(cur_lam)
                    ema_lam = 0.75 * ema_lam + 0.25 * cur_lam
                else:
                    final_lp = base_lp
                    cache = None
                nll_sum = F.nll_loss(final_lp, y[0], reduction="sum").item()

            seg_nll += nll_sum
            seg_toks += EVAL_SEQ_LEN

            # 2. ADAPT STRICTLY AFTER SCORING (Hippocampus-Gated Cortical Plasticity!)
            if mode == "unified_blind" and cache is not None:
                hipp.update_after_block(cache, y[0])
                if ema_lam >= wake_thresh:
                    ttt_awake_blks += 1
                    for s in range(0, EVAL_SEQ_LEN, ttt.sub_len):
                        ttt.adapt_subblock(x[:, s : s + ttt.sub_len], y[:, s : s + ttt.sub_len])

            global_blk += 1

        loss = seg_nll / seg_toks
        bpb = loss / (math.log(2.0) * bpt)
        ppl = math.exp(loss)
        avg_lam = sum(lams) / len(lams) if lams else 0.0
        seg_results.append(
            {
                "segment": seg_name,
                "bpb": bpb,
                "ppl": ppl,
                "avg_lam": avg_lam,
                "ttt_awake_pct": 100.0 * ttt_awake_blks / n_blks,
            }
        )

    total_secs = time.perf_counter() - t_all
    ttt.reset_to_frozen()
    return {"segments": seg_results, "switches": bank.switches, "secs": total_secs, "num_slots": len(bank.slots)}


def main() -> None:
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, cfg, ckpt = load_frozen_champion(CKPT_PATH, device=device)
    meta = load_meta()
    val_tokens = np.array(load_memmap("val"), dtype=np.uint16)
    val_bpt = float(meta["val_bytes_per_token"])

    py_tokens, py_bpt = build_ood_python_stream()
    cpp_tokens, cpp_bpt = build_ood_torch_cpp_stream()

    # Non-overlapping halves so RETURN visits are on BRAND-NEW unseen blocks of each domain!
    fw_part1 = val_tokens[: 64 * EVAL_SEQ_LEN + 1]
    fw_part2 = val_tokens[64 * EVAL_SEQ_LEN : 128 * EVAL_SEQ_LEN + 1]
    py_part1 = py_tokens[: 128 * EVAL_SEQ_LEN + 1]
    py_part2 = py_tokens[128 * EVAL_SEQ_LEN : 192 * EVAL_SEQ_LEN + 1]
    cpp_part1 = cpp_tokens[: 128 * EVAL_SEQ_LEN + 1]

    segments = [
        ("1_FineWeb_A", fw_part1, val_bpt, 64),
        ("2_OOD_Python_A", py_part1, py_bpt, 128),
        ("3_OOD_Cpp_A", cpp_part1, cpp_bpt, 128),
        ("4_Return_FineWeb_B", fw_part2, val_bpt, 64),
        ("5_Return_Python_B", py_part2, py_bpt, 64),
    ]

    print("\n=== BLIND CONTINUAL STREAM: FineWeb -> Python -> C++ -> Return FineWeb -> Return Python ===")
    print("(ZERO manual resets, ZERO domain labels, BRAND-NEW unseen tokens on return segments!)\n")
    res_frozen = run_blind_sequence(model, segments, mode="frozen", device=device)
    res_unified = run_blind_sequence(model, segments, mode="unified_blind", device=device)

    print(f"{'Segment':20s} | {'Frozen bpb (PPL)':18s} | {'Unified bpb (PPL)':19s} | {'Gain':8s} | {'lam':5s} | {'TTT Awake'}")
    print("-" * 92)
    for sf, su in zip(res_frozen["segments"], res_unified["segments"]):
        ratio = sf["ppl"] / su["ppl"]
        print(
            f"{sf['segment']:20s} | {sf['bpb']:.4f} ({sf['ppl']:6.2f})   | "
            f"{su['bpb']:.4f} ({su['ppl']:6.2f})    | {ratio:5.2f}x   | {su['avg_lam']:.3f} | {su['ttt_awake_pct']:5.1f}%"
        )
    print(f"\nBlind Self-Organizing Bank: discovered {res_unified['num_slots']} domain slots automatically ({res_unified['secs']:.1f}s)")
    print("Autonomous regime switches:", res_unified["switches"])


if __name__ == "__main__":
    main()
