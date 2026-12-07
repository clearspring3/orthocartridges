"""
THE NEXT LEAP: MODULAR ZERO-SHOT COMPOSITIONAL SKILL CARTRIDGES ON QWEN3-1.7B!

Proves true modular continual skill accumulation on a single 8 GB RTX 3070:
  1. Independently train Cartridge A (`chronoforge`, 10 MB BF16) via Error-Driven Wake-Sleep
     Context-to-Weights Distillation (NEVER sees `vectraflow`!).
  2. Reset to exact frozen Qwen3-1.7B (1ms) and independently train Cartridge B (`vectraflow`,
     10 MB BF16) via the exact same recipe (NEVER sees `chronoforge`!).
  3. Measure exact subspace orthogonality cos(DeltaW_A, DeltaW_B) across all 64 wrapped matrices.
  4. Snap BOTH 10 MB cartridges into frozen Qwen3-1.7B SIMULTANEOUSLY (`W_0 + DeltaW_A + DeltaW_B`)
     with ZERO docs in the prompt and evaluate ALL 26 held-out executable Python unit tests:
       - 10 held-out `chronoforge` unit tests (zero interference check)
       -  8 held-out `vectraflow` unit tests  (zero interference check)
       -  8 ZERO-SHOT CROSS-LIBRARY unit tests requiring BOTH libraries composed inside one function!
     Head-to-head against Frozen Base (0 docs) AND Full-Docs Oracle (BOTH libraries stuffed in prompt!).
"""

import math
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from runtime_env import CKPT_DIR, RESULTS_DIR  # noqa: E402
from qwen_metacognitive_ttt import FastLoRALinear, MODEL_ID, attach_top_layer_fast_lora  # noqa: E402
from qwen_skill_cartridge_data import (  # noqa: E402
    CHRONOFORGE_SOURCE,
    HELD_OUT_TESTS as CF_HELD_OUT,
    PRACTICE_TASKS as CF_PRACTICE,
    extract_python_code,
    load_chronoforge_module,
)
from vectraflow_data import (  # noqa: E402
    CROSS_LIBRARY_TESTS,
    SYSTEM_PROMPT_MULTI,
    VECTRAFLOW_HELD_OUT as VF_HELD_OUT,
    VECTRAFLOW_PRACTICE as VF_PRACTICE,
    VECTRAFLOW_SOURCE,
    load_vectraflow_module,
)

RESULTS_TSV = RESULTS_DIR / "compositional_cartridges_results.tsv"


def run_multi_test(code: str, verify_fn) -> tuple[bool, str]:
    ns: dict = {
        "chronoforge": sys.modules["chronoforge"],
        "vectraflow": sys.modules["vectraflow"],
    }
    try:
        exec(code, ns)
        if "solve" not in ns:
            return False, "missing solve()"
        ok = bool(verify_fn(ns))
        return ok, "PASS" if ok else "assertion_false"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:75]}"


@torch.no_grad()
def generate_solution(
    model,
    tok,
    task_prompt: str,
    context_docs: str | None = None,
    do_sample: bool = False,
    temp: float = 0.5,
) -> str:
    user_content = (
        f"Reference library documentation:\n```python\n{context_docs}\n```\n\nTask:\n{task_prompt}"
        if context_docs
        else task_prompt
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_MULTI},
        {"role": "user", "content": user_content},
    ]
    prompt_str = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tok(prompt_str, return_tensors="pt").to("cuda")
    gen_kwargs = dict(max_new_tokens=220, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)
    out = model.generate(**inputs, **gen_kwargs)
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True)


def build_pair_tensors(tok, task_prompt: str, code: str, context_docs: str):
    assistant_text = f"```python\n{code}\n```"
    s_msgs = [{"role": "system", "content": SYSTEM_PROMPT_MULTI}, {"role": "user", "content": task_prompt}]
    s_prompt = tok.apply_chat_template(s_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    s_full = s_prompt + assistant_text + tok.eos_token
    s_p = len(tok.encode(s_prompt, add_special_tokens=False))
    s_ids = tok.encode(s_full, add_special_tokens=False)

    t_user = f"Reference library documentation:\n```python\n{context_docs}\n```\n\nTask:\n{task_prompt}"
    t_msgs = [{"role": "system", "content": SYSTEM_PROMPT_MULTI}, {"role": "user", "content": t_user}]
    t_prompt = tok.apply_chat_template(t_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    t_full = t_prompt + assistant_text + tok.eos_token
    t_p = len(tok.encode(t_prompt, add_special_tokens=False))
    t_ids = tok.encode(t_full, add_special_tokens=False)

    n_asst = len(s_ids) - s_p
    assert len(t_ids) - t_p == n_asst
    return (
        torch.tensor([s_ids], device="cuda", dtype=torch.long),
        s_p,
        torch.tensor([t_ids], device="cuda", dtype=torch.long),
        t_p,
        n_asst,
    )


def sleep_distill(
    model,
    tok,
    adapters: list[FastLoRALinear],
    verified_pairs: list[tuple[str, str]],
    context_docs: str,
    steps: int = 22,
    lr: float = 3.5e-4,
    kl_weight: float = 0.5,
    kl_temp: float = 1.5,
    reset_first: bool = True,
) -> float:
    saved_B = [m.lora_B.detach().clone() for m in adapters]
    for m in adapters:
        if reset_first:
            m.reset()
        else:
            m.lora_B.data.zero_()
    model.eval()

    compiled_items = []
    with torch.no_grad():
        for task_prompt, code in verified_pairs:
            s_ids, s_p, t_ids, t_p, n_asst = build_pair_tensors(tok, task_prompt, code, context_docs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = model(input_ids=t_ids[:, :-1], use_cache=False).logits
            t_asst = t_logits[0, t_p - 1 : t_p - 1 + n_asst].float()
            top_vals, top_idx = torch.topk(t_asst / kl_temp, k=64, dim=-1)
            t_top_probs = F.softmax(top_vals, dim=-1)
            compiled_items.append((s_ids, s_p, n_asst, top_idx, t_top_probs))

    if not reset_first:
        with torch.no_grad():
            for m, b in zip(adapters, saved_B):
                m.lora_B.copy_(b)

    params = [p for m in adapters for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.02)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for s_ids, s_p, n_asst, top_idx, t_top_probs in compiled_items:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = model(input_ids=s_ids[:, :-1], use_cache=False).logits
            s_asst = s_logits[0, s_p - 1 : s_p - 1 + n_asst].float()
            targets = s_ids[0, s_p : s_p + n_asst]
            ce = F.cross_entropy(s_asst, targets)
            s_top_lp = F.log_softmax(s_asst / kl_temp, dim=-1).gather(-1, top_idx)
            kl = -(t_top_probs * s_top_lp).sum(dim=-1).mean() * (kl_temp ** 2)
            loss = ((1.0 - kl_weight) * ce + kl_weight * kl) / len(compiled_items)
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = step_loss

    model.eval()
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    print(f"    Sleep complete: {len(compiled_items)} pairs, {steps} steps ({secs:.1f}s, loss={last_loss:.4f})")
    return secs


def train_independent_cartridge(
    model,
    tok,
    adapters: list[FastLoRALinear],
    name: str,
    lib_source: str,
    practice_tasks: list[dict],
    save_path: Path,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Train one isolated 10 MB cartridge via 2-Round Error-Driven Wake-Sleep Distillation."""
    print(f"\n================ TRAINING INDEPENDENT CARTRIDGE: `{name}` ================")
    for m in adapters:
        m.reset()

    t_w = time.perf_counter()
    verified_map: dict[int, tuple[str, str]] = {}
    for idx, pt in enumerate(practice_tasks):
        for attempt in range(4):
            raw = generate_solution(model, tok, pt["prompt"], context_docs=lib_source, do_sample=(attempt > 0), temp=0.5)
            code = extract_python_code(raw)
            ok, _ = run_multi_test(code, pt["check"])
            if ok:
                verified_map[idx] = (pt["prompt"], code)
                break
    verified_pairs = list(verified_map.values())
    print(f"  [{name}] Wake 1 verified {len(verified_pairs)} / {len(practice_tasks)} practice tasks ({time.perf_counter()-t_w:.1f}s)")

    sleep_distill(model, tok, adapters, verified_pairs, lib_source, steps=22, lr=3.5e-4, reset_first=True)

    # Round 2: Self-test WITHOUT docs on practice set -> Error-Driven Micro-Sleep!
    hard_pairs = []
    for idx, (p_i, good_code) in verified_map.items():
        raw_s = generate_solution(model, tok, p_i, context_docs=None, do_sample=False)
        ok_s, _ = run_multi_test(extract_python_code(raw_s), practice_tasks[idx]["check"])
        if not ok_s:
            hard_pairs.append((p_i, good_code))
    print(f"  [{name}] Wake 2 self-test caught {len(hard_pairs)} / {len(verified_pairs)} misses -> Micro-Sleep 2")
    if hard_pairs:
        sleep_distill(model, tok, adapters, verified_pairs + hard_pairs, lib_source, steps=16, lr=2.5e-4, reset_first=False)

    # Extract cartridge weights in compact BF16 (~10.0 MB!)
    cartridge = [(m.lora_A.detach().to(torch.bfloat16).cpu(), m.lora_B.detach().to(torch.bfloat16).cpu()) for m in adapters]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "rank": adapters[0].lora_A.size(0), "scale": adapters[0].scale, "weights": cartridge}, save_path)
    print(f"  [{name}] Saved 10MB cartridge to {save_path} ({save_path.stat().st_size/1e6:.2f} MB)")
    return cartridge


class MultiCartridgeLinear(nn.Module):
    """Exact algebraic multi-cartridge wrapper: out = base(x) + sum_k alpha_k * scale_k * (B_k @ A_k @ x)."""

    def __init__(self, base: nn.Linear, scale: float):
        super().__init__()
        self.base = base
        self.scale = scale
        self.active: list[tuple[torch.Tensor, torch.Tensor, float]] = []  # (A, B, weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        for a, b, w in self.active:
            delta = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
            out = out + delta * (self.scale * w)
        return out


def convert_to_multi_cartridge(model: nn.Module, n_top_layers: int = 16, scale: float = 2.0) -> list[MultiCartridgeLinear]:
    layers = model.model.layers
    n_top_layers = min(n_top_layers, len(layers))
    start_idx = len(layers) - n_top_layers
    slots: list[MultiCartridgeLinear] = []
    for idx in range(start_idx, len(layers)):
        blk = layers[idx]
        for attr in ["q_proj", "v_proj", "o_proj"]:
            m = getattr(blk.self_attn, attr)
            base = m.base if isinstance(m, FastLoRALinear) else m
            mc = MultiCartridgeLinear(base, scale=scale)
            setattr(blk.self_attn, attr, mc)
            slots.append(mc)
        md = blk.mlp.down_proj
        base_d = md.base if isinstance(md, FastLoRALinear) else md
        mc_d = MultiCartridgeLinear(base_d, scale=scale)
        blk.mlp.down_proj = mc_d
        slots.append(mc_d)
    return slots


def load_active_cartridges(
    slots: list[MultiCartridgeLinear],
    cartridges_with_weights: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float]],
    device: str = "cuda",
) -> None:
    for i, slot in enumerate(slots):
        dt = slot.base.weight.dtype
        slot.active = [
            (cart[i][0].to(device=device, dtype=dt), cart[i][1].to(device=device, dtype=dt), w)
            for cart, w in cartridges_with_weights
        ]


@torch.no_grad()
def measure_subspace_orthogonality(
    cart_a: list[tuple[torch.Tensor, torch.Tensor]],
    cart_b: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    """Compute mean & max |cos(DeltaW_A, DeltaW_B)| across all 64 wrapped linear matrices."""
    cos_vals = []
    for (aa, ba), (ab, bb) in zip(cart_a, cart_b):
        # Exact inner product <B_a A_a, B_b A_b>_F = tr((B_a^T B_b)(A_b A_a^T)) without forming full (out, in)!
        ba_f, aa_f = ba.float(), aa.float()
        bb_f, ab_f = bb.float(), ab.float()
        ip = torch.sum((ba_f.T @ bb_f) * (aa_f @ ab_f.T)).item()
        na = math.sqrt(max(1e-12, torch.sum((ba_f.T @ ba_f) * (aa_f @ aa_f.T)).item()))
        nb = math.sqrt(max(1e-12, torch.sum((bb_f.T @ bb_f) * (ab_f @ ab_f.T)).item()))
        cos_vals.append(abs(ip / (na * nb)))
    return float(sum(cos_vals) / len(cos_vals)), float(max(cos_vals))


def eval_group(model, tok, tests: list[dict], group_name: str, context_docs: str | None = None) -> tuple[int, int]:
    passed = 0
    rows = []
    for tc in tests:
        raw = generate_solution(model, tok, tc["prompt"], context_docs=context_docs, do_sample=False)
        ok, msg = run_multi_test(extract_python_code(raw), tc["verify"])
        if ok:
            passed += 1
        rows.append((tc["id"], ok, msg))
    print(f"  [{group_name:24s}] {passed:2d} / {len(tests):2d} ({100*passed/len(tests):5.1f}%)")
    for tid, ok, msg in rows:
        if not ok:
            print(f"      [FAIL] {tid:28s} -> {msg}")
    return passed, len(tests)


def main() -> None:
    load_chronoforge_module()
    load_vectraflow_module()
    device = "cuda"
    print(f"Loading {MODEL_ID} from local HF cache...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map=device, local_files_only=True, use_kernels=False
    )
    model.eval()
    adapters = attach_top_layer_fast_lora(model, n_top_layers=16, rank=16)

    # 1. Independently train Cartridge A (`chronoforge`) and Cartridge B (`vectraflow`)
    cart_cf = train_independent_cartridge(
        model, tok, adapters, "chronoforge", CHRONOFORGE_SOURCE, CF_PRACTICE,
        CKPT_DIR / "cartridge_chronoforge.pt",
    )
    cart_vf = train_independent_cartridge(
        model, tok, adapters, "vectraflow", VECTRAFLOW_SOURCE, VF_PRACTICE,
        CKPT_DIR / "cartridge_vectraflow.pt",
    )

    # 2. Measure natural subspace orthogonality between independently learned skill cartridges!
    mean_cos, max_cos = measure_subspace_orthogonality(cart_cf, cart_vf)
    print(f"\n=== SUBSPACE ORTHOGONALITY ACROSS 64 MATRICES (layers 12..27) ===")
    print(f"  Mean |cos(DeltaW_chronoforge, DeltaW_vectraflow)| = {mean_cos:.5f}  (Max = {max_cos:.5f})")

    # 3. Swap into exact algebraic MultiCartridgeLinear slots (zero rank loss!)
    slots = convert_to_multi_cartridge(model, n_top_layers=16, scale=2.0)
    torch.cuda.empty_cache()

    both_docs = CHRONOFORGE_SOURCE + "\n\n" + VECTRAFLOW_SOURCE
    summary = []

    def run_all_26(cond_label: str, active_list: list, context_docs: str | None = None):
        print(f"\n=== CONDITION: {cond_label} ===")
        load_active_cartridges(slots, active_list, device=device)
        p_cf, n_cf = eval_group(model, tok, CF_HELD_OUT, "chronoforge (10)", context_docs=context_docs)
        p_vf, n_vf = eval_group(model, tok, VF_HELD_OUT, "vectraflow  (8)", context_docs=context_docs)
        p_x, n_x = eval_group(model, tok, CROSS_LIBRARY_TESTS, "CROSS-LIB   (8)", context_docs=context_docs)
        tot_p, tot_n = p_cf + p_vf + p_x, n_cf + n_vf + n_x
        print(f"  >>> TOTAL: {tot_p:2d} / {tot_n} ({100*tot_p/tot_n:5.1f}%)")
        summary.append((cond_label, p_cf, n_cf, p_vf, n_vf, p_x, n_x, tot_p, tot_n))

    # Condition 0: Frozen Qwen3-1.7B (ZERO docs)
    run_all_26("0_FROZEN_BASE (0 docs)", [], context_docs=None)

    # Condition 1: Oracle — BOTH library source files stuffed into prompt!
    run_all_26("1_ORACLE_BOTH_DOCS_IN_PROMPT", [], context_docs=both_docs)

    # Condition 2: Single-skill ceilings (Cartridge A alone on CF; Cartridge B alone on VF)
    print("\n=== SINGLE-CARTRIDGE BASELINES (ZERO DOCS) ===")
    load_active_cartridges(slots, [(cart_cf, 1.0)], device=device)
    s_cf, _ = eval_group(model, tok, CF_HELD_OUT, "Single Cart A -> CF")
    load_active_cartridges(slots, [(cart_vf, 1.0)], device=device)
    s_vf, _ = eval_group(model, tok, VF_HELD_OUT, "Single Cart B -> VF")

    # Condition 3 (THE HOLY GRAIL!): BOTH 10 MB CARTRIDGES PLUGGED IN SIMULTANEOUSLY (ZERO DOCS!)
    run_all_26("2_COMPOSED_A+B_SIMULTANEOUS (0 docs!)", [(cart_cf, 1.0), (cart_vf, 1.0)], context_docs=None)

    # Also test gentle damped composition (0.85 + 0.85) in case of mild norm stacking
    run_all_26("3_COMPOSED_0.85A+0.85B (0 docs!)", [(cart_cf, 0.85), (cart_vf, 0.85)], context_docs=None)

    # Condition 4: Instant unplugging -> exact 0.00% catastrophic forgetting
    t_rst = time.perf_counter()
    load_active_cartridges(slots, [], device=device)
    unplug_ms = (time.perf_counter() - t_rst) * 1000.0

    print("\n========================= FINAL 26-TEST COMPOSITIONAL SCOREBOARD =========================")
    print(f"Subspace Orthogonality: mean |cos(dW_A, dW_B)| = {mean_cos:.5f} | Unplug time: {unplug_ms:.3f} ms | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"Single-Cartridge Baselines (0 docs): Cart A -> CF = {s_cf}/10 ({10*s_cf}%) | Cart B -> VF = {s_vf}/8 ({100*s_vf/8:.0f}%)")
    print("-" * 92)
    print(f"{'Condition':38s} | {'CF (10)':8s} | {'VF (8)':7s} | {'CROSS (8)':9s} | {'TOTAL (26)'}")
    print("-" * 92)
    for lbl, pcf, ncf, pvf, nvf, px, nx, tp, tn in summary:
        print(f"{lbl:38s} | {pcf:2d}/{ncf:<5d} | {pvf:2d}/{nvf:<4d} | {px:2d}/{nx:<6d} | {tp:2d}/{tn} ({100*tp/tn:5.1f}%)")

    # Save TSV
    header = "condition\tcf_pass\tcf_tot\tvf_pass\tvf_tot\tcross_pass\tcross_tot\ttot_pass\ttot_n\tmean_cos\n"
    lines = [
        f"{lbl}\t{pcf}\t{ncf}\t{pvf}\t{nvf}\t{px}\t{nx}\t{tp}\t{tn}\t{mean_cos:.5f}\n"
        for lbl, pcf, ncf, pvf, nvf, px, nx, tp, tn in summary
    ]
    RESULTS_TSV.write_text(header + "".join(lines), encoding="utf-8")
    print(f"Saved results to {RESULTS_TSV}")


if __name__ == "__main__":
    main()
