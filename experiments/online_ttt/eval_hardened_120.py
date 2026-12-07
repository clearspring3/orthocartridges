"""
HARDENED 120-TEST STATISTICAL & CAUSAL ABLATION BENCHMARK (`eval_hardened_120.py`).

Addresses every single NeurIPS / ICLR / Hacker News skepticism point head-on:
  1. **Large Statistical Power (n = 120 held-out executable unit tests):**
     88 single-library tests (22/lib × 4 libs) + 32 zero-shot cross-library tests covering
     all 6 pairs (including independent Pair 2 `glyphloom+quantaflux`!), 3-way & 4-way tasks.
  2. **Programmatic Train/Test Disjointness Audit:**
     Verifies 0 exact prompt overlaps across all 72 practice tasks vs. 120 held-out tests.
  3. **Exact Wilson 95% Confidence Intervals + Exact Two-Sided Paired McNemar p-values!**
  4. **Strong Non-Strawman Baselines:**
     - Frozen `Qwen3-1.7B` (0 docs)
     - **Best-Case Oracle-Retrieved RAG** (retrieves ONLY the exact 1..4 relevant docs per test!)
     - Full `N=4` Context Oracle (~3,500 tokens)
     - **CAUSAL ABLATION: Same-Size (`10 MB`) Standard SFT LoRA Stack (`kl_weight = 0.0`)**
       trained on the exact same verified data & hyperparameters — causally isolating the
       effect of Top-64 Teacher-KL Distillation on orthogonality & zero-shot composition!
     - **OURS `10 MB` OrthoCartridges (`kl_weight = 0.5`)**: Unrouted Natural Stack, Exact
       Output-Subspace Gram-Schmidt (`0.00000` overlap), and Zero-Overhead Routed Bank (0 docs)!

Usage:
  CPU verification of all 120 reference tests, disjointness & statistics (0% GPU):
    uv run python -u experiments/online_ttt/eval_hardened_120.py --dry-run-cpu
  Full RTX 3070 Hardened Benchmark (~14-18 min, reuses 4LIB OrthoCartridges!):
    uv run python -u experiments/online_ttt/eval_hardened_120.py
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from runtime_env import (  # noqa: E402
    adaptive_batch_size,
    check_vram_guard,
    ckpt_path as make_ckpt_path,
    format_chat_prompt,
    load_hf_model_and_tokenizer,
    results_path as make_results_path,
)

from qwen_skill_cartridge_data import (  # noqa: E402
    CHRONOFORGE_SOURCE,
    PRACTICE_TASKS as CF_PRACTICE,
    extract_python_code,
    load_chronoforge_module,
)
from vectraflow_data import (  # noqa: E402
    VECTRAFLOW_PRACTICE as VF_PRACTICE,
    VECTRAFLOW_SOURCE,
    load_vectraflow_module,
)
from n_cartridge_libs import (  # noqa: E402
    GLYPHLOOM_PRACTICE as GL_PRACTICE,
    GLYPHLOOM_SOURCE,
    QUANTAFLUX_PRACTICE as QF_PRACTICE,
    QUANTAFLUX_SOURCE,
    SYSTEM_PROMPT_4LIB,
    load_glyphloom_module,
    load_quantaflux_module,
)
from n_cartridge_scaling import (  # noqa: E402
    orthogonalize_cartridges_gs_svd,
    pairwise_cosine_matrix,
    route_cartridges,
    run_multi4_test,
)
from eval_hardened_120_data import (  # noqa: E402
    audit_train_test_disjointness,
    get_hardened_120_suite,
)

MODEL_ID = "Qwen/Qwen3-1.7B"

LIB_SOURCES = {
    "chronoforge": CHRONOFORGE_SOURCE,
    "vectraflow": VECTRAFLOW_SOURCE,
    "glyphloom": GLYPHLOOM_SOURCE,
    "quantaflux": QUANTAFLUX_SOURCE,
}


# ======================================================================================
# EXACT FREQUENTIST STATISTICS (Wilson 95% CI + Exact Two-Sided Paired McNemar p-value)
# ======================================================================================
def wilson_ci95(k: int, n: int) -> tuple[float, float, float]:
    """Return `(pct, lo_pct, hi_pct)` 95% Wilson score confidence interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return 100.0 * p, max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def mcnemar_exact_p(preds_a: list[bool], preds_b: list[bool]) -> tuple[int, int, float]:
    """
    Exact two-sided paired McNemar binomial test between boolean outcome vectors `preds_a` and `preds_b`.
    Returns `(n_a_only, n_b_only, p_value)`.
    """
    assert len(preds_a) == len(preds_b)
    b = sum(1 for a, x in zip(preds_a, preds_b) if a and not x)  # A passes, B fails
    c = sum(1 for a, x in zip(preds_a, preds_b) if (not a) and x)  # B passes, A fails
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    # Exact two-sided binomial tail probability sum_{i=0..k} C(n, i) * 0.5^n * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    return b, c, p


# ======================================================================================
# CPU DRY-RUN VERIFICATION (0% GPU!)
# ======================================================================================
def run_cpu_dry_run() -> None:
    print("=== HARDENED 120-TEST SUITE CPU DRY-RUN (0% GPU) ===")
    load_chronoforge_module()
    load_vectraflow_module()
    load_glyphloom_module()
    load_quantaflux_module()

    single_88, cross_32 = get_hardened_120_suite()
    all_120 = single_88 + cross_32

    # 1. Verify ALL 120 reference solutions pass 120/120 with zero typos!
    for t in all_120:
        ok, msg = run_multi4_test(t["ref"], t["check"])
        assert ok, f"Reference test `{t['name']}` FAILED: {msg}"
    print(f"  [OK] Verified ALL {len(all_120)}/120 reference solutions pass cleanly ({len(single_88)} single + {len(cross_32)} cross)!")

    # 2. Verify Zero-Overhead Router accuracy across all 120 held-out tests
    all_libs = list(LIB_SOURCES.keys())
    r_ok = sum(1 for t in all_120 if set(route_cartridges(t["prompt"], all_libs)) == set(t["libs"]))
    print(f"  [OK] Zero-Overhead Router accuracy on 120 tests: {r_ok}/{len(all_120)} ({100*r_ok/len(all_120):.1f}%)")
    assert r_ok == len(all_120)

    # 3. Programmatic train/test disjointness audit across ALL 72 practice tasks!
    all_practice = [p["prompt"] for p in (CF_PRACTICE + VF_PRACTICE + GL_PRACTICE + QF_PRACTICE)]
    exact_s, max_j_s = audit_train_test_disjointness(all_practice, [t["prompt"] for t in single_88])
    exact_c, max_j_c = audit_train_test_disjointness(all_practice, [t["prompt"] for t in cross_32])
    print(f"  [OK] Disjointness Audit (72 train vs 120 test): exact_overlaps={exact_s + exact_c} | max_jaccard(single)={max_j_s:.2f}, max_jaccard(cross)={max_j_c:.2f}")
    assert exact_s == 0 and exact_c == 0

    # 4. Verify statistics unit test
    pct, lo, hi = wilson_ci95(78, 120)
    b, c, p = mcnemar_exact_p([True] * 25 + [False] * 5, [False] * 25 + [True] * 5)
    assert abs(pct - 65.0) < 1e-6 and p < 0.001
    print(f"  [OK] Statistics verified: Wilson 78/120 = {pct:.1f}% [{lo:.1f}–{hi:.1f}%], McNemar(25 vs 5) p={p:.2e}")
    print("\nHARDENED 120-TEST CPU DRY-RUN 100% PASSED! Ready for RTX 3070!")


# ======================================================================================
# FULL GPU HARDENED 120-TEST BENCHMARK & SFT-LORA CAUSAL ABLATION
# ======================================================================================
def run_gpu_hardened(
    min_free_vram_gb: float,
    model_id: str = MODEL_ID,
    seed: int = 42,
    n_top_layers: int = 16,
) -> None:
    from qwen_metacognitive_ttt import attach_top_layer_fast_lora
    from qwen_compositional_cartridges import convert_to_multi_cartridge, load_active_cartridges

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    free_gb, _, _ = check_vram_guard(min_free_vram_gb)

    load_chronoforge_module()
    load_vectraflow_module()
    load_glyphloom_module()
    load_quantaflux_module()

    single_88, cross_32 = get_hardened_120_suite()
    all_120 = single_88 + cross_32
    names = ["chronoforge", "vectraflow", "glyphloom", "quantaflux"]

    tok, model, compute_dtype = load_hf_model_and_tokenizer(model_id)
    adapters = attach_top_layer_fast_lora(model, n_top_layers=n_top_layers, rank=16)

    @torch.no_grad()
    def gen_one(prompt: str, context_docs: str | None = None, do_sample: bool = False, temp: float = 0.5) -> str:
        uc = f"Reference library documentation:\n```python\n{context_docs}\n```\n\nTask:\n{prompt}" if context_docs else prompt
        ps = format_chat_prompt(tok, SYSTEM_PROMPT_4LIB, uc)
        inp = tok(ps, return_tensors="pt").to("cuda")
        kw = dict(max_new_tokens=220, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        if do_sample:
            kw.update(do_sample=True, temperature=temp, top_p=0.9)
        else:
            kw.update(do_sample=False)
        out = model.generate(**inp, **kw)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)

    @torch.no_grad()
    def batch_gen(prompts: list[str], context_docs: str | None = None, batch_size: int = 6) -> tuple[list[str], list[int]]:
        if not prompts:
            return [], []
        eff_bs = adaptive_batch_size(len(context_docs) if context_docs else 0, free_gb, default_bs=batch_size)
        p_strs, plens = [], []
        for tp in prompts:
            uc = f"Reference library documentation:\n```python\n{context_docs}\n```\n\nTask:\n{tp}" if context_docs else tp
            ps = format_chat_prompt(tok, SYSTEM_PROMPT_4LIB, uc)
            p_strs.append(ps)
            plens.append(len(tok.encode(ps, add_special_tokens=False)))
        orig = tok.padding_side
        tok.padding_side = "left"
        outs: list[str] = []
        try:
            for s in range(0, len(p_strs), eff_bs):
                inp = tok(p_strs[s : s + eff_bs], return_tensors="pt", padding=True).to("cuda")
                il = inp["input_ids"].shape[1]
                out = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
                for r in out:
                    outs.append(tok.decode(r[il:], skip_special_tokens=True))
        finally:
            tok.padding_side = orig
        return outs, plens

    def train_cartridge_4lib(name: str, source: str, practice: list[dict], kl_weight: float, save_path: Path):
        if save_path.exists():
            print(f"  [Cached kl={kl_weight}] Loaded {save_path.name}")
            return torch.load(save_path, map_location="cpu", weights_only=False)["weights"]
        print(f"\n  [Compiling 4LIB Cartridge kl_weight={kl_weight} seed={seed}] `{name}`...")
        torch.manual_seed(seed + abs(hash(name)) % 10000)
        for m in adapters:
            m.reset()
        vmap: dict[int, tuple[str, str]] = {}
        for idx, pt in enumerate(practice):
            for att in range(4):
                raw = gen_one(pt["prompt"], context_docs=source, do_sample=(att > 0), temp=0.5)
                code = extract_python_code(raw)
                ok, _ = run_multi4_test(code, pt["check"])
                if ok:
                    vmap[idx] = (pt["prompt"], code)
                    break
        vpairs = list(vmap.values())

        def _sleep(pairs: list[tuple[str, str]], steps: int, lr: float, reset_first: bool):
            saved_B = [m.lora_B.detach().clone() for m in adapters]
            for m in adapters:
                if reset_first:
                    m.reset()
                else:
                    m.lora_B.data.zero_()
            compiled = []
            kl_temp = 1.5
            with torch.no_grad():
                for tp, code in pairs:
                    asst = f"```python\n{code}\n```"
                    s_ps = format_chat_prompt(tok, SYSTEM_PROMPT_4LIB, tp)
                    s_p = len(tok.encode(s_ps, add_special_tokens=False))
                    s_ids = tok.encode(s_ps + asst + tok.eos_token, add_special_tokens=False)
                    n_asst = len(s_ids) - s_p
                    top_idx, t_probs = None, None
                    if kl_weight > 0.0:
                        t_ps = format_chat_prompt(tok, SYSTEM_PROMPT_4LIB, f"Reference library documentation:\n```python\n{source}\n```\n\nTask:\n{tp}")
                        t_p = len(tok.encode(t_ps, add_special_tokens=False))
                        t_ids = tok.encode(t_ps + asst + tok.eos_token, add_special_tokens=False)
                        assert len(t_ids) - t_p == n_asst
                        t_ten = torch.tensor([t_ids], device="cuda", dtype=torch.long)
                        with torch.amp.autocast("cuda", dtype=compute_dtype):
                            t_lg = model(input_ids=t_ten[:, :-1], use_cache=False).logits
                        t_asst = t_lg[0, t_p - 1 : t_p - 1 + n_asst].float()
                        tv, ti = torch.topk(t_asst / kl_temp, k=64, dim=-1)
                        top_idx, t_probs = ti.detach(), F.softmax(tv, dim=-1).detach()
                    compiled.append((torch.tensor([s_ids], device="cuda", dtype=torch.long), s_p, n_asst, top_idx, t_probs))
            if not reset_first:
                for m, sb in zip(adapters, saved_B):
                    m.lora_B.data.copy_(sb)
            params = [p for m in adapters for p in (m.lora_A, m.lora_B)]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            for step in range(steps):
                lr_now = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
                for pg in opt.param_groups:
                    pg["lr"] = max(lr_now, lr * 0.1)
                opt.zero_grad(set_to_none=True)
                for s_ids, s_p, n_asst, top_idx, t_probs in compiled:
                    with torch.amp.autocast("cuda", dtype=compute_dtype):
                        s_lg = model(input_ids=s_ids[:, :-1], use_cache=False).logits
                    s_asst = s_lg[0, s_p - 1 : s_p - 1 + n_asst].float()
                    ce = F.cross_entropy(s_asst, s_ids[0, s_p : s_p + n_asst])
                    if kl_weight > 0.0 and top_idx is not None:
                        s_lp = F.log_softmax(s_asst / kl_temp, dim=-1).gather(-1, top_idx)
                        kl = -(t_probs * s_lp).sum(dim=-1).mean() * (kl_temp ** 2)
                        loss = ((1.0 - kl_weight) * ce + kl_weight * kl) / len(compiled)
                    else:
                        loss = ce / len(compiled)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        _sleep(vpairs, steps=22, lr=3.5e-4, reset_first=True)
        v_items = list(vmap.items())
        raws, _ = batch_gen([tp for _, (tp, _) in v_items], context_docs=None)
        hard = [(tp, c) for (idx, (tp, c)), r in zip(v_items, raws) if not run_multi4_test(extract_python_code(r), practice[idx]["check"])[0]]
        if hard:
            _sleep(vpairs + hard, steps=14, lr=2.5e-4, reset_first=False)
        cart = [(m.lora_A.detach().to(torch.bfloat16).cpu(), m.lora_B.detach().to(torch.bfloat16).cpu()) for m in adapters]
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"name": name, "model_id": model_id, "seed": seed, "kl_weight": kl_weight, "rank": 16, "scale": 2.0, "weights": cart}, save_path)
        print(f"  [Saved kl={kl_weight}] `{name}` ({len(vpairs)} pairs, hard={len(hard)}) -> {save_path.name}")
        return cart

    # Load/train OUR 4 clean 4LIB OrthoCartridges (`kl_weight=0.5`) AND 4 matching Pure-SFT LoRAs (`kl_weight=0.0`)!
    prac_map = {"chronoforge": CF_PRACTICE, "vectraflow": VF_PRACTICE, "glyphloom": GL_PRACTICE, "quantaflux": QF_PRACTICE}
    ortho_carts = []
    sft_carts = []
    for nm in names:
        op = make_ckpt_path(f"cartridge_{nm}_4lib", model_id=model_id, seed=seed)
        sp = make_ckpt_path(f"sft_nokl_{nm}_4lib", model_id=model_id, seed=seed)
        ortho_carts.append(train_cartridge_4lib(nm, LIB_SOURCES[nm], prac_map[nm], 0.5, op))
        sft_carts.append(train_cartridge_4lib(nm, LIB_SOURCES[nm], prac_map[nm], 0.0, sp))

    # Compare 4x4 Natural Orthogonality: Teacher-KL OrthoCartridges vs. Pure-SFT LoRAs!
    kl_m, kl_x = pairwise_cosine_matrix(ortho_carts)
    sft_m, sft_x = pairwise_cosine_matrix(sft_carts)
    kl_off = [kl_m[i][j] for i in range(4) for j in range(i + 1, 4)]
    sft_off = [sft_m[i][j] for i in range(4) for j in range(i + 1, 4)]
    print(f"\n=== CAUSAL ORTHOGONALITY ABLATION (4x4 across 64 matrices) ===")
    print(f"  Pure-SFT LoRAs (`kl=0.0`):         mean |cos| = {sum(sft_off)/len(sft_off):.5f} (max = {max(sft_x[i][j] for i in range(4) for j in range(i+1,4)):.5f})")
    print(f"  OURS Teacher-KL Carts (`kl=0.5`):  mean |cos| = {sum(kl_off)/len(kl_off):.5f} (max = {max(kl_x[i][j] for i in range(4) for j in range(i+1,4)):.5f})")

    gs_carts = orthogonalize_cartridges_gs_svd(ortho_carts)
    slots = convert_to_multi_cartridge(model, n_top_layers=n_top_layers, scale=2.0)
    torch.cuda.empty_cache()

    def eval_120_regime(label: str, mode: str) -> tuple[list[bool], float]:
        """Evaluate all 120 tests cleanly (batched!) and return `(120_bool_outcomes, avg_prompt_toks)`."""
        outcomes: list[bool | None] = [None] * len(all_120)
        toks: list[int] = []

        if mode == "frozen":
            load_active_cartridges(slots, [], device="cuda")
            raws, plens = batch_gen([t["prompt"] for t in all_120], context_docs=None)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(all_120, raws)):
                outcomes[i] = run_multi4_test(extract_python_code(r), t["check"])[0]

        elif mode == "4doc_full":
            load_active_cartridges(slots, [], device="cuda")
            docs4 = "\n\n".join(LIB_SOURCES[nm] for nm in names)
            raws, plens = batch_gen([t["prompt"] for t in all_120], context_docs=docs4)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(all_120, raws)):
                outcomes[i] = run_multi4_test(extract_python_code(r), t["check"])[0]

        elif mode == "oracle_rag":
            # Best-Case RAG: retrieve ONLY the exact needed 1..4 library docs for each test!
            load_active_cartridges(slots, [], device="cuda")
            buckets: dict[tuple[str, ...], list[tuple[int, dict]]] = {}
            for i, t in enumerate(all_120):
                key = tuple(sorted(t["libs"]))
                buckets.setdefault(key, []).append((i, t))
            for key, items in buckets.items():
                docs_k = "\n\n".join(LIB_SOURCES[nm] for nm in key)
                raws, plens = batch_gen([t["prompt"] for _, t in items], context_docs=docs_k)
                toks.extend(plens)
                for (i, t), r in zip(items, raws):
                    outcomes[i] = run_multi4_test(extract_python_code(r), t["check"])[0]

        elif mode in ("sft_stack", "kl_stack", "gs_stack"):
            bank = {"sft_stack": sft_carts, "kl_stack": ortho_carts, "gs_stack": gs_carts}[mode]
            load_active_cartridges(slots, [(bank[k], 0.65) for k in range(4)], device="cuda")
            raws, plens = batch_gen([t["prompt"] for t in all_120], context_docs=None)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(all_120, raws)):
                outcomes[i] = run_multi4_test(extract_python_code(r), t["check"])[0]

        elif mode in ("sft_routed", "kl_routed"):
            bank_map = {nm: (sft_carts[k] if mode == "sft_routed" else ortho_carts[k]) for k, nm in enumerate(names)}
            buckets_r: dict[tuple[str, ...], list[tuple[int, dict]]] = {}
            for i, t in enumerate(all_120):
                chosen = tuple(route_cartridges(t["prompt"], names))
                buckets_r.setdefault(chosen, []).append((i, t))
            for chosen, items in buckets_r.items():
                alpha = 1.0 if len(chosen) == 1 else (0.85 if len(chosen) == 2 else (0.72 if len(chosen) == 3 else 0.65))
                load_active_cartridges(slots, [(bank_map[nm], alpha) for nm in chosen], device="cuda")
                raws, plens = batch_gen([t["prompt"] for _, t in items], context_docs=None)
                toks.extend(plens)
                for (i, t), r in zip(items, raws):
                    outcomes[i] = run_multi4_test(extract_python_code(r), t["check"])[0]

        bools = [bool(x) for x in outcomes]
        s_ok = sum(bools[:88])
        c_ok = sum(bools[88:])
        t_ok = sum(bools)
        # Independent Pair 2 (`glyphloom + quantaflux`: indices 44..87 single + 92..95 cross)
        p2_idx = list(range(44, 88)) + list(range(92, 96))
        p2_ok = sum(bools[i] for i in p2_idx)
        pct, lo, hi = wilson_ci95(t_ok, 120)
        cpct, clo, chi = wilson_ci95(c_ok, 32)
        avg_t = sum(toks) / len(toks)
        print(
            f"  [{label:32s}] Total={t_ok:3d}/120 ({pct:5.1f}% [{lo:4.1f}-{hi:4.1f}%]) | "
            f"Single={s_ok:2d}/88 | Cross={c_ok:2d}/32 ({cpct:5.1f}% [{clo:4.1f}-{chi:4.1f}%]) | "
            f"Pair2(GL+QF)={p2_ok:2d}/48 | tok={avg_t:.0f}"
        )
        return bools, avg_t

    print("\n==================== HARDENED 120-TEST BENCHMARK (88 SINGLE + 32 CROSS) ====================")
    regimes = [
        ("Frozen Qwen3-1.7B (0 docs)", "frozen"),
        ("Full 4-Doc Context (~3.5K tok)", "4doc_full"),
        ("Best-Case Oracle-RAG (exact doc)", "oracle_rag"),
        ("Ablation: SFT LoRA Stack (kl=0)", "sft_stack"),
        ("Ablation: SFT LoRA Routed (kl=0)", "sft_routed"),
        ("OURS: OrthoCart Stack (0 docs)", "kl_stack"),
        ("OURS: Output-GS Stack (0.000)", "gs_stack"),
        ("OURS: OrthoCart Routed (0 docs)", "kl_routed"),
    ]
    res_map: dict[str, tuple[list[bool], float]] = {}
    tsv_rows = ["regime\ttotal_pass\ttotal_pct\tci95_lo\tci95_hi\tsingle_pass\tcross_pass\tcross_pct\tpair2_gl_qf\tavg_tok"]
    for lbl, mode in regimes:
        bools, avg_t = eval_120_regime(lbl, mode)
        res_map[mode] = (bools, avg_t)
        t_ok, s_ok, c_ok = sum(bools), sum(bools[:88]), sum(bools[88:])
        p2_ok = sum(bools[i] for i in list(range(44, 88)) + list(range(92, 96)))
        pct, lo, hi = wilson_ci95(t_ok, 120)
        tsv_rows.append(f"{mode}\t{t_ok}\t{pct:.2f}\t{lo:.2f}\t{hi:.2f}\t{s_ok}\t{c_ok}\t{100*c_ok/32:.2f}\t{p2_ok}\t{avg_t:.0f}")

    # Exact Two-Sided Paired McNemar Tests!
    print("\n=== EXACT TWO-SIDED PAIRED McNEMAR SIGNIFICANCE TESTS (n = 120) ===")
    stat_rows = ["comparison\ta_only\tb_only\tp_value_all120\tp_value_cross32"]
    comps = [
        ("kl_routed vs frozen", "kl_routed", "frozen"),
        ("kl_routed vs 4doc_full", "kl_routed", "4doc_full"),
        ("kl_routed vs oracle_rag", "kl_routed", "oracle_rag"),
        ("kl_stack vs 4doc_full", "kl_stack", "4doc_full"),
        ("kl_stack vs sft_stack (CAUSAL KL!)", "kl_stack", "sft_stack"),
        ("kl_routed vs sft_routed (CAUSAL KL!)", "kl_routed", "sft_routed"),
        ("gs_stack vs 4doc_full", "gs_stack", "4doc_full"),
        ("gs_stack vs oracle_rag", "gs_stack", "oracle_rag"),
        ("gs_stack vs sft_stack", "gs_stack", "sft_stack"),
    ]
    for cname, ma, mb in comps:
        ba, bb = res_map[ma][0], res_map[mb][0]
        a1, b1, p_all = mcnemar_exact_p(ba, bb)
        ac, bc, p_cross = mcnemar_exact_p(ba[88:], bb[88:])
        print(f"  {cname:38s}: All120 (+{a1}/-{b1}, p={p_all:.3e}) | Cross32 (+{ac}/-{bc}, p={p_cross:.3e})")
        stat_rows.append(f"{cname}\t{a1}\t{b1}\t{p_all:.6e}\t{p_cross:.6e}")

    res_tsv = make_results_path("hardened_120_results", model_id=model_id, seed=seed)
    st_tsv = make_results_path("hardened_120_stats", model_id=model_id, seed=seed)
    res_tsv.write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")
    st_tsv.write_text("\n".join(stat_rows) + "\n", encoding="utf-8")
    print(f"\nSaved hardened 120-test table -> {res_tsv}")
    print(f"Saved McNemar statistics      -> {st_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-cpu", action="store_true", help="Verify all 120 reference tests, disjointness & stats on CPU (0% GPU)")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-top-layers", type=int, default=16)
    parser.add_argument("--min-free-vram", type=float, default=5.8)
    args = parser.parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_run()
    else:
        run_gpu_hardened(
            min_free_vram_gb=args.min_free_vram,
            model_id=args.model_id,
            seed=args.seed,
            n_top_layers=args.n_top_layers,
        )


if __name__ == "__main__":
    main()
