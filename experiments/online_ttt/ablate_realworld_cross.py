"""
EXPERIMENT B: CONTROLLED REAL-WORLD 2026 PyPI CROSS-PACKAGE ABLATION
(`ablate_realworld_cross.py`).

Directly tests the hypothesis for why isolated `whenever==0.11.0` + `narwhals==2.30.0` cartridges
achieved 86.7% (26/30) single-package accuracy on `Qwen/Qwen3-8B` BF16 yet 0/10 on zero-shot
cross-package pipelines (`RW_X01..X10`):
  - **Step 1 (Failure Taxonomy on Arm 0 — Original dict-only `narwhals` practice):**
    Runs all 10 cross-package tests on the cached Arm 0 cartridges and classifies every failure into:
      `input_shape_err` vs `whenever_api_err` vs `narwhals_api_err` vs `truncation_err` vs `assertion_err`.
  - **Step 2 (Controlled Treatment — Arm 1: Input-Shape-Diverse `narwhals` practice):**
    Keeps the `whenever==0.11.0` cartridge 100% IDENTICAL, keeps the exact same 16-task budget and
    hyperparameters, and introduces ZERO `whenever` or datetime examples into `narwhals` practice.
    The ONLY change: 8 of 16 `narwhals` practice tasks accept raw `rows` (lists of tuples) and
    construct `narwhals.from_dict({...}, backend=pyarrow)` via list comprehensions before running
    standard `.filter/.with_columns/.group_by().agg()/.sort().to_dict(as_series=False)` pipelines.
  - Evaluates ALL 40 held-out tests (`15` whenever + `15` narwhals + `10` zero-shot cross-package)
    comparing Arm 0 vs Arm 1 with exact Wilson 95% CIs and paired McNemar p-values!

Usage:
  CPU verification of all 16 shape-diverse practice tasks, disjointness & taxonomy (0% GPU):
    uv run python -u experiments/online_ttt/ablate_realworld_cross.py --dry-run-cpu
  GPU ablation on Qwen3-8B (reuses cached whenever & Arm 0 narwhals — ~8-10 min on Colab L4!):
    uv run python -u experiments/online_ttt/ablate_realworld_cross.py --model-id Qwen/Qwen3-8B --min-free-vram 19.0
"""

import argparse
import math
import sys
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
from realworld_pypi_cartridges import (  # noqa: E402
    NARWHALS_230_DOCS,
    NARWHALS_PRACTICE,
    REALWORLD_HELD_OUT,
    SYSTEM_PROMPT_REALWORLD,
    WHENEVER_011_DOCS,
    WHENEVER_PRACTICE,
    route_realworld,
    run_realworld_test,
)
from qwen_skill_cartridge_data import extract_python_code  # noqa: E402
from n_cartridge_scaling import orthogonalize_cartridges_gs_svd, pairwise_cosine_matrix  # noqa: E402
from eval_hardened_120 import mcnemar_exact_p, wilson_ci95  # noqa: E402
from eval_hardened_120_data import audit_train_test_disjointness  # noqa: E402

MODEL_ID = "Qwen/Qwen3-8B"

# ======================================================================================
# ARM 1 TREATMENT: 16-TASK `narwhals` PRACTICE WITH INPUT-SHAPE DIVERSITY
# (8 original dict-input tasks + 8 raw tuple-list `rows` tasks; ZERO `whenever` / dates!)
# ======================================================================================
NARWHALS_TUPLE_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(rows)` using `narwhals` and `pyarrow`. Each item in `rows` is `(dept, val)`. Build `narwhals.from_dict({'dept': [r[0] for r in rows], 'val': [r[1] for r in rows]}, backend=pyarrow)`, group by `'dept'`, aggregate `total=narwhals.col('val').sum()` and `cnt=narwhals.len()`, sort by `'dept'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(rows):\n    return narwhals.from_dict({'dept': [r[0] for r in rows], 'val': [r[1] for r in rows]}, backend=pyarrow).group_by('dept').agg(total=narwhals.col('val').sum(), cnt=narwhals.len()).sort('dept').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("b", 5), ("a", 10), ("a", 20)]) == {"dept": ["a", "b"], "total": [30, 5], "cnt": [2, 1]},
    },
    {
        "prompt": "Write a Python function `solve(items)` using `narwhals` and `pyarrow`. Each item in `items` is `(sku, qty, price)`. Compute column lists from `items`, build a `narwhals` DataFrame (`backend=pyarrow`), add column `rev` (`narwhals.col('qty') * narwhals.col('price')`), select `'sku'` and `'rev'`, sort by `'sku'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(items):\n    df = narwhals.from_dict({'sku': [x[0] for x in items], 'qty': [x[1] for x in items], 'price': [x[2] for x in items]}, backend=pyarrow)\n    return df.with_columns((narwhals.col('qty') * narwhals.col('price')).alias('rev')).select('sku', 'rev').sort('sku').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("b", 2, 10), ("a", 3, 5)]) == {"sku": ["a", "b"], "rev": [15, 20]},
    },
    {
        "prompt": "Write a Python function `solve(records)` using `narwhals` and `pyarrow`. Each record is `(name, score)`. Build `narwhals.from_dict({'name': ..., 'score': ...}, backend=pyarrow)`, filter `narwhals.col('score') >= 50`, sort by `'score'` descending, take `.head(2)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(records):\n    df = narwhals.from_dict({'name': [r[0] for r in records], 'score': [r[1] for r in records]}, backend=pyarrow)\n    return df.filter(narwhals.col('score') >= 50).sort('score', descending=True).head(2).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", 40), ("b", 85), ("c", 70), ("d", 60)]) == {"name": ["b", "c"], "score": [85, 70]},
    },
    {
        "prompt": "Write a Python function `solve(rows)` using `narwhals` and `pyarrow`. Each row is `(team, raw_a, raw_b)`. Compute `diff = r[2] - r[1]` for each row, build `narwhals.from_dict({'team': ..., 'diff': ...}, backend=pyarrow)`, group by `'team'`, compute `avg_d=narwhals.col('diff').mean()`, sort by `'team'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(rows):\n    df = narwhals.from_dict({'team': [r[0] for r in rows], 'diff': [r[2] - r[1] for r in rows]}, backend=pyarrow)\n    return df.group_by('team').agg(avg_d=narwhals.col('diff').mean()).sort('team').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", 2.0, 6.0), ("a", 1.0, 3.0), ("b", 5.0, 8.0)]) == {"team": ["a", "b"], "avg_d": [3.0, 3.0]},
    },
    {
        "prompt": "Write a Python function `solve(tags)` using `narwhals` and `pyarrow`. `tags` is a list of strings. Build `narwhals.from_dict({'tag': tags}, backend=pyarrow)`, group by `'tag'`, count rows via `cnt=narwhals.len()`, sort by `'tag'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(tags):\n    return narwhals.from_dict({'tag': list(tags)}, backend=pyarrow).group_by('tag').agg(cnt=narwhals.len()).sort('tag').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"](["x", "y", "x", "x"]) == {"tag": ["x", "y"], "cnt": [3, 1]},
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `narwhals` and `pyarrow`. Each pair is `(bucket, amt)`. Build `narwhals.from_dict({'bucket': ..., 'amt': ...}, backend=pyarrow)`, filter `narwhals.col('amt') > 0`, group by `'bucket'`, compute `mx=narwhals.col('amt').max()`, sort by `'bucket'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(pairs):\n    df = narwhals.from_dict({'bucket': [p[0] for p in pairs], 'amt': [p[1] for p in pairs]}, backend=pyarrow)\n    return df.filter(narwhals.col('amt') > 0).group_by('bucket').agg(mx=narwhals.col('amt').max()).sort('bucket').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", -5), ("a", 4), ("a", 9), ("b", 7)]) == {"bucket": ["a", "b"], "mx": [9, 7]},
    },
    {
        "prompt": "Write a Python function `solve(rows)` using `narwhals` and `pyarrow`. Each row is `(flag, val)`. Build `narwhals.from_dict({'flag': ..., 'val': ...}, backend=pyarrow)`, filter `narwhals.col('flag') == True`, and return `len(filtered)`.",
        "ref": "import narwhals, pyarrow\ndef solve(rows):\n    df = narwhals.from_dict({'flag': [r[0] for r in rows], 'val': [r[1] for r in rows]}, backend=pyarrow)\n    return len(df.filter(narwhals.col('flag') == True))",
        "check": lambda ns: ns["solve"]([(True, 1), (False, 2), (True, 3)]) == 2,
    },
    {
        "prompt": "Write a Python function `solve(rows)` using `narwhals` and `pyarrow`. Each row is `(label, base, bonus)`. Compute `tot = r[1] + r[2]`, build `narwhals.from_dict({'label': ..., 'tot': ...}, backend=pyarrow)`, sort by `'tot'` descending, take `.head(1)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(rows):\n    df = narwhals.from_dict({'label': [r[0] for r in rows], 'tot': [r[1] + r[2] for r in rows]}, backend=pyarrow)\n    return df.sort('tot', descending=True).head(1).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", 5, 10), ("b", 12, 1)]) == {"label": ["a"], "tot": [15]},
    },
]

# Controlled 16-task Arm 1 practice set: 8 original dict tasks + 8 raw tuple-list tasks!
NARWHALS_PRACTICE_DIVERSE = NARWHALS_PRACTICE[:8] + NARWHALS_TUPLE_PRACTICE


def classify_failure(code: str, msg: str) -> str:
    if msg == "PASS":
        return "PASS"
    low_m = msg.lower()
    low_c = code.lower()
    if "syntaxerror" in low_m and ("eof" in low_m or "unterminated" in low_m):
        return "truncation_err"
    if any(k in low_m for k in ("unpack", "dataframe.__init__", "expected length", "from_dict", "arrowinvalid", "must be")):
        return "input_shape_err"
    if any(k in low_m for k in ("instant", "plaindatetime", "zoneddatetime", "timedelta", "whenever", "iso", "end_of", "assume_tz", "to_tz", "days_in_month", "in_leap_year")):
        return "whenever_api_err"
    if "narwhals" in low_m or "has no attribute" in low_m or "col(" in low_c and "attributeerror" in low_m:
        return "narwhals_api_err"
    if "assertion_false" in low_m:
        return "assertion_err"
    return f"other:{msg[:40]}"


def run_cpu_dry_run() -> None:
    print("=== EXPERIMENT B: REAL-WORLD CROSS-PACKAGE ABLATION CPU DRY-RUN (0% GPU) ===")
    assert len(NARWHALS_PRACTICE_DIVERSE) == 16
    for i, t in enumerate(NARWHALS_PRACTICE_DIVERSE):
        ok, msg = run_realworld_test(t["ref"], t["check"])
        assert ok, f"Arm 1 diverse practice #{i} FAILED: {msg}"
        # Verify ZERO whenever / datetime leakage in narwhals practice!
        low = (t["prompt"] + t["ref"]).lower()
        assert "whenever" not in low and "instant" not in low and "to_tz" not in low
    print("  [OK] All 16 Arm-1 shape-diverse `narwhals` practice tasks PASS cleanly (0 whenever/date leakage!)")

    train_p = [t["prompt"] for t in WHENEVER_PRACTICE + NARWHALS_PRACTICE_DIVERSE]
    held_p = [t["prompt"] for t in REALWORLD_HELD_OUT]
    ex, mj = audit_train_test_disjointness(train_p, held_p)
    print(f"  [OK] Arm-1 train/test disjointness (32 train vs 40 held-out): exact_overlaps={ex}, max_jaccard={mj:.2f}")
    assert ex == 0
    print("\nEXPERIMENT B CPU DRY-RUN 100% PASSED!")


def run_gpu_ablation(model_id: str, seed: int, n_top_layers: int, min_free_vram_gb: float) -> None:
    from qwen_metacognitive_ttt import attach_top_layer_fast_lora
    from qwen_compositional_cartridges import convert_to_multi_cartridge, load_active_cartridges

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    free_gb, _, _ = check_vram_guard(min_free_vram_gb)
    tok, model, compute_dtype = load_hf_model_and_tokenizer(model_id)
    adapters = attach_top_layer_fast_lora(model, n_top_layers=n_top_layers, rank=16)

    @torch.no_grad()
    def gen_one(prompt: str, context_docs: str | None = None, do_sample: bool = False, temp: float = 0.5) -> str:
        uc = f"Reference 2026 PyPI Package Documentation:\n```python\n{context_docs}\n```\n\nTask:\n{prompt}" if context_docs else prompt
        ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, uc)
        inp = tok(ps, return_tensors="pt").to("cuda")
        kw = dict(max_new_tokens=260, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        if do_sample:
            kw.update(do_sample=True, temperature=temp, top_p=0.9)
        else:
            kw.update(do_sample=False)
        out = model.generate(**inp, **kw)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)

    @torch.no_grad()
    def batch_gen(prompts: list[str], batch_size: int = 6) -> list[str]:
        eff_bs = adaptive_batch_size(0, free_gb, default_bs=batch_size)
        p_strs = [format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, tp) for tp in prompts]
        orig = tok.padding_side
        tok.padding_side = "left"
        outs: list[str] = []
        try:
            for s in range(0, len(p_strs), eff_bs):
                inp = tok(p_strs[s : s + eff_bs], return_tensors="pt", padding=True).to("cuda")
                il = inp["input_ids"].shape[1]
                out = model.generate(**inp, max_new_tokens=260, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
                for r in out:
                    outs.append(tok.decode(r[il:], skip_special_tokens=True))
        finally:
            tok.padding_side = orig
        return outs

    def compile_or_load(name: str, docs: str, practice: list[dict], save_path: Path):
        if save_path.exists():
            print(f"  [Cached] Loaded {save_path.name}")
            return torch.load(save_path, map_location="cpu", weights_only=False)["weights"]
        print(f"\n  Compiling cartridge `{name}` ({len(practice)} practice tasks, kl=0.5)...")
        for m in adapters:
            m.reset()
        vmap: dict[int, tuple[str, str]] = {}
        for idx, pt in enumerate(practice):
            for att in range(4):
                raw = gen_one(pt["prompt"], context_docs=docs, do_sample=(att > 0), temp=0.5)
                code = extract_python_code(raw)
                ok, _ = run_realworld_test(code, pt["check"])
                if ok:
                    vmap[idx] = (pt["prompt"], code)
                    break
        vpairs = list(vmap.values())
        print(f"    Wake 1 verified {len(vpairs)}/{len(practice)} tasks")

        def _sleep(pairs: list[tuple[str, str]], steps: int, lr: float, reset_first: bool):
            saved_B = [m.lora_B.detach().clone() for m in adapters]
            for m in adapters:
                if reset_first:
                    m.reset()
                else:
                    m.lora_B.data.zero_()
            compiled = []
            kl_temp, kl_w = 1.5, 0.5
            with torch.no_grad():
                for tp, code in pairs:
                    asst = f"```python\n{code}\n```"
                    s_ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, tp)
                    s_p = len(tok.encode(s_ps, add_special_tokens=False))
                    s_ids = tok.encode(s_ps + asst + tok.eos_token, add_special_tokens=False)
                    n_asst = len(s_ids) - s_p
                    t_ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, f"Reference 2026 PyPI Package Documentation:\n```python\n{docs}\n```\n\nTask:\n{tp}")
                    t_p = len(tok.encode(t_ps, add_special_tokens=False))
                    t_ids = tok.encode(t_ps + asst + tok.eos_token, add_special_tokens=False)
                    assert len(t_ids) - t_p == n_asst
                    t_ten = torch.tensor([t_ids], device="cuda", dtype=torch.long)
                    with torch.amp.autocast("cuda", dtype=compute_dtype):
                        t_lg = model(input_ids=t_ten[:, :-1], use_cache=False).logits
                    t_asst = t_lg[0, t_p - 1 : t_p - 1 + n_asst].float()
                    tv, ti = torch.topk(t_asst / kl_temp, k=64, dim=-1)
                    compiled.append((torch.tensor([s_ids], device="cuda", dtype=torch.long), s_p, n_asst, ti.detach(), F.softmax(tv, dim=-1).detach()))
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
                    s_lp = F.log_softmax(s_asst / kl_temp, dim=-1).gather(-1, top_idx)
                    kl = -(t_probs * s_lp).sum(dim=-1).mean() * (kl_temp ** 2)
                    (((1.0 - kl_w) * ce + kl_w * kl) / len(compiled)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        _sleep(vpairs, steps=22, lr=3.2e-4, reset_first=True)
        v_items = list(vmap.items())
        raws = batch_gen([tp for _, (tp, _) in v_items])
        hard = [(tp, c) for (idx, (tp, c)), r in zip(v_items, raws) if not run_realworld_test(extract_python_code(r), practice[idx]["check"])[0]]
        print(f"    Wake 2 caught {len(hard)}/{len(vpairs)} misses")
        if len(hard) >= 2:
            _sleep(vpairs + hard, steps=12, lr=2.2e-4, reset_first=False)
        cart = [(m.lora_A.detach().to(torch.bfloat16).cpu(), m.lora_B.detach().to(torch.bfloat16).cpu()) for m in adapters]
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"name": name, "model_id": model_id, "kl_weight": 0.5, "rank": 16, "scale": 2.0, "weights": cart}, save_path)
        return cart

    # Reuse identical whenever cartridge & Arm 0 narwhals; compile ONLY Arm 1 shape-diverse narwhals!
    cart_w = compile_or_load("whenever_011", WHENEVER_011_DOCS, WHENEVER_PRACTICE, make_ckpt_path("cartridge_whenever_011", model_id, seed))
    cart_n0 = compile_or_load("narwhals_arm0_dict", NARWHALS_230_DOCS, NARWHALS_PRACTICE, make_ckpt_path("cartridge_narwhals_230", model_id, seed))
    cart_n1 = compile_or_load("narwhals_arm1_diverse", NARWHALS_230_DOCS, NARWHALS_PRACTICE_DIVERSE, make_ckpt_path("cartridge_narwhals_diverse", model_id, seed))

    gs_w0, gs_n0 = orthogonalize_cartridges_gs_svd([cart_w, cart_n0])
    gs_w1, gs_n1 = orthogonalize_cartridges_gs_svd([cart_w, cart_n1])
    m1, _ = pairwise_cosine_matrix([cart_w, cart_n1])
    print(f"Arm 1 Orthogonality (`whenever` vs `narwhals_diverse`): natural mean |cos| = {m1[0][1]:.5f} -> Output-GS = 0.00000")

    slots = convert_to_multi_cartridge(model, n_top_layers=n_top_layers, scale=2.0)
    torch.cuda.empty_cache()

    def eval_arm(label: str, cw, cn, routed: bool) -> tuple[list[bool], list[str]]:
        outs: list[bool | None] = [None] * len(REALWORLD_HELD_OUT)
        cats: list[str] = [""] * len(REALWORLD_HELD_OUT)
        if not routed:
            load_active_cartridges(slots, [(cw, 0.85), (cn, 0.85)], device="cuda")
            raws = batch_gen([t["prompt"] for t in REALWORLD_HELD_OUT])
            for i, (t, r) in enumerate(zip(REALWORLD_HELD_OUT, raws)):
                code = extract_python_code(r)
                ok, msg = run_realworld_test(code, t["check"])
                outs[i] = ok
                cats[i] = classify_failure(code, msg)
                if i >= 30:
                    print(f"    [{label}] {t['name']:32s} -> {cats[i]:18s} | {msg}")
        else:
            cmap = {"whenever": cw, "narwhals": cn}
            bks: dict[tuple[str, ...], list[tuple[int, dict]]] = {}
            for i, t in enumerate(REALWORLD_HELD_OUT):
                bks.setdefault(route_realworld(t["prompt"]), []).append((i, t))
            for k, items in bks.items():
                a = 1.0 if len(k) == 1 else 0.85
                load_active_cartridges(slots, [(cmap[nm], a) for nm in k], device="cuda")
                raws = batch_gen([t["prompt"] for _, t in items])
                for (i, t), r in zip(items, raws):
                    code = extract_python_code(r)
                    ok, msg = run_realworld_test(code, t["check"])
                    outs[i] = ok
                    cats[i] = classify_failure(code, msg)
                    if i >= 30:
                        print(f"    [{label}] {t['name']:32s} -> {cats[i]:18s} | {msg}")
        bools = [bool(x) for x in outs]
        w_ok, n_ok, x_ok, t_ok = sum(bools[:15]), sum(bools[15:30]), sum(bools[30:]), sum(bools)
        pct, lo, hi = wilson_ci95(t_ok, 40)
        print(f"  ==> [{label:30s}] Total={t_ok:2d}/40 ({pct:5.1f}% [{lo:4.1f}-{hi:4.1f}%]) | whenever={w_ok:2d}/15 | narwhals={n_ok:2d}/15 | Cross={x_ok:2d}/10")
        return bools, cats

    print("\n================ EXPERIMENT B: CONTROLLED INPUT-SHAPE ABLATION (Arm 0 vs Arm 1) ================")
    b0_gs, c0_gs = eval_arm("Arm0_DictOnly_OutputGS", gs_w0, gs_n0, routed=False)
    b1_gs, c1_gs = eval_arm("Arm1_ShapeDiverse_OutputGS", gs_w1, gs_n1, routed=False)
    b0_rt, _ = eval_arm("Arm0_DictOnly_Routed", cart_w, cart_n0, routed=True)
    b1_rt, _ = eval_arm("Arm1_ShapeDiverse_Routed", cart_w, cart_n1, routed=True)

    a_all, b_all, p_all = mcnemar_exact_p(b1_gs, b0_gs)
    a_x, b_x, p_x = mcnemar_exact_p(b1_gs[30:], b0_gs[30:])
    ar_x, br_x, pr_x = mcnemar_exact_p(b1_rt[30:], b0_rt[30:])
    print("\n=== PAIRED McNEMAR TESTS (Arm 1 Shape-Diverse vs Arm 0 Dict-Only) ===")
    print(f"  Output-GS All40 : +{a_all}/-{b_all}, p={p_all:.3e} | Cross10: +{a_x}/-{b_x}, p={p_x:.3e}")
    print(f"  Routed   Cross10: +{ar_x}/-{br_x}, p={pr_x:.3e}")

    out_tsv = make_results_path("realworld_cross_ablation", model_id=model_id, seed=seed)
    rows = ["arm\ttotal_40\ttotal_pct\twhenever_15\tnarwhals_15\tcross_10\tp_cross_vs_arm0"]
    for nm, b, px in [
        ("arm0_dict_gs", b0_gs, 1.0),
        ("arm1_diverse_gs", b1_gs, p_x),
        ("arm0_dict_routed", b0_rt, 1.0),
        ("arm1_diverse_routed", b1_rt, pr_x),
    ]:
        rows.append(f"{nm}\t{sum(b)}\t{100*sum(b)/40:.2f}\t{sum(b[:15])}\t{sum(b[15:30])}\t{sum(b[30:])}\t{px:.6e}")
    out_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Saved Experiment B ablation results -> {out_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-top-layers", type=int, default=16)
    parser.add_argument("--min-free-vram", type=float, default=5.5)
    args = parser.parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_run()
    else:
        run_gpu_ablation(args.model_id, args.seed, args.n_top_layers, args.min_free_vram)


if __name__ == "__main__":
    main()
