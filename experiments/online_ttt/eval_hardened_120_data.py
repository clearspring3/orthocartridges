"""
HARDENED 120-TEST DISJOINT BENCHMARK SUITE (`eval_hardened_120_data.py`).

Addresses small-sample noise & train/test overlap critiques rigorously:
  - **120 Held-Out Executable Unit Tests** across 4 mathematically distinct Python libraries:
      * 22 novel `chronoforge` single-lib tests
      * 22 novel `vectraflow`  single-lib tests
      * 22 novel `glyphloom`   single-lib tests
      * 22 novel `quantaflux`  single-lib tests
      * 32 novel ZERO-SHOT Cross-Library tests covering ALL 6 pairs (including independent
        Pair 1 `CF+VF` AND independent Pair 2 `GL+QF`!), 4 three-way tests, and 4 four-way tests!
  - Every single test ships with an exact reference solution so `--dry-run-cpu` verifies 120/120
    pass deterministically on CPU with zero math typos, AND audits token-level Jaccard similarity
    against all 72 practice prompts to confirm strict train/test disjointness!
"""

from pathlib import Path
import re
import sys

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _cf_single_tests() -> list[dict]:
    tests = []
    # 1-5: Parameterized ForgeVault coalesce with distinct strides, caps, and duplicates
    specs_coal = [
        ("CF01_coal_stride2_cap6", 2, 6.0, [("k1", 2.0), ("k2", 4.0), ("k1", 1.5)], {"k1": 7.0, "k2": 8.0}),
        ("CF02_coal_stride4_cap15", 4, 15.0, [("p", 3.0), ("q", 4.0), ("r", 5.0)], {"q": 16.0, "r": 20.0}),
        ("CF03_coal_stride5_neg_cap", 5, -10.0, [("a", -1.0), ("b", 2.0)], {"a": -5.0, "b": 10.0}),
        ("CF04_coal_empty_after_cap", 2, 100.0, [("x", 5.0), ("y", 10.0)], {}),
        ("CF05_coal_multi_dup_accum", 3, 20.0, [("z", 2.0), ("z", 3.0), ("z", 2.5), ("a", 1.0)], {"z": 22.5}),
    ]
    for name, st, cap, inp, exp in specs_coal:
        tests.append({
            "name": name, "libs": ("chronoforge",),
            "prompt": f"Write a Python function `solve(rows)` using `chronoforge`. Instantiate `chronoforge.ForgeVault('sk_{st}', stride={st})`, inscribe every `(tag, w)` in `rows`, and return `v.coalesce(floor_cap={cap})`.",
            "ref": f"import chronoforge\ndef solve(rows):\n    v = chronoforge.ForgeVault('sk_{st}', stride={st})\n    for t, w in rows: v.inscribe(t, w)\n    return v.coalesce(floor_cap={cap})",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    # 6-9: checksum_sig with diverse separators & salt keys
    specs_sig = [
        ("CF06_sig_slash", "alpha", 2, "/", [("b", 3.0), ("a", 2.0)], "alpha/a|b/10"),
        ("CF07_sig_tilde", "beta", 4, "~", [("z", 1.5), ("m", 2.5)], "beta~m|z~16"),
        ("CF08_sig_arrow", "gamma", 1, "->", [("c", 4.0), ("a", 1.0), ("b", 5.0)], "gamma->a|b|c->10"),
        ("CF09_sig_empty_vault", "void", 3, ":", [], "void::0"),
    ]
    for name, sk, st, sep, inp, exp in specs_sig:
        tests.append({
            "name": name, "libs": ("chronoforge",),
            "prompt": f"Write a Python function `solve(rows)` using `chronoforge`. Create `chronoforge.ForgeVault('{sk}', stride={st})`, inscribe all `(tag, w)` in `rows`, and return `v.checksum_sig(sep='{sep}')`.",
            "ref": f"import chronoforge\ndef solve(rows):\n    v = chronoforge.ForgeVault('{sk}', stride={st})\n    for t, w in rows: v.inscribe(t, w)\n    return v.checksum_sig(sep='{sep}')",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    # 10-13: pulse_series with diverse rings, hops, and aggregations
    tests.extend([
        {
            "name": "CF10_pulse_ring31", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(seed)` using `chronoforge` that returns `chronoforge.pulse_series(seed, 4, mod_ring=31)`.",
            "ref": "import chronoforge\ndef solve(seed):\n    return chronoforge.pulse_series(seed, 4, mod_ring=31)",
            "check": lambda ns: ns["solve"](2) == [2, 27, 16, 1],
        },
        {
            "name": "CF11_pulse_zero_hops", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(seed, n)` using `chronoforge` that returns `sum(chronoforge.pulse_series(seed, n, mod_ring=19))`.",
            "ref": "import chronoforge\ndef solve(seed, n):\n    return sum(chronoforge.pulse_series(seed, n, mod_ring=19))",
            "check": lambda ns: ns["solve"](4, 3) == 22 and ns["solve"](4, 0) == 0,
        },
        {
            "name": "CF12_pulse_max_ring53", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(seed)` using `chronoforge` that computes `seq = chronoforge.pulse_series(seed, 5, mod_ring=53)` and returns `(min(seq), max(seq))`.",
            "ref": "import chronoforge\ndef solve(seed):\n    seq = chronoforge.pulse_series(seed, 5, mod_ring=53)\n    return (min(seq), max(seq))",
            "check": lambda ns: ns["solve"](5) == (5, 48),
        },
        {
            "name": "CF13_pulse_into_vault_sig", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(seed)` using `chronoforge`. Compute `seq = chronoforge.pulse_series(seed, 3, mod_ring=23)`, create `chronoforge.ForgeVault('ps', stride=1)`, inscribe `(f'h{i}', float(val))` for `i, val in enumerate(seq)`, and return `v.checksum_sig(sep=':')`.",
            "ref": "import chronoforge\ndef solve(seed):\n    seq = chronoforge.pulse_series(seed, 3, mod_ring=23)\n    v = chronoforge.ForgeVault('ps', stride=1)\n    for i, val in enumerate(seq): v.inscribe(f'h{i}', float(val))\n    return v.checksum_sig(sep=':')",
            "check": lambda ns: ns["solve"](2) == "ps:h0|h1|h2:24",
        },
    ])
    # 14-18: warp_merge variations
    tests.extend([
        {
            "name": "CF14_warp_merge_coal", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(bias)` using `chronoforge`. Build `v1 = chronoforge.ForgeVault('l', stride=2).inscribe('a', 3.0)` and `v2 = chronoforge.ForgeVault('r', stride=3).inscribe('a', 1.0).inscribe('b', 2.0)`. Merge via `chronoforge.warp_merge(v1, v2, bias_shift=bias)` and return `m.coalesce(floor_cap=7.0)`.",
            "ref": "import chronoforge\ndef solve(bias):\n    v1 = chronoforge.ForgeVault('l', stride=2).inscribe('a', 3.0)\n    v2 = chronoforge.ForgeVault('r', stride=3).inscribe('a', 1.0).inscribe('b', 2.0)\n    return chronoforge.warp_merge(v1, v2, bias_shift=bias).coalesce(floor_cap=7.0)",
            "check": lambda ns: ns["solve"](2.0) == {"a": 11.0, "b": 8.0},
        },
        {
            "name": "CF15_warp_merge_sig", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve()` using `chronoforge`. Create `v1 = chronoforge.ForgeVault('n1', stride=1).inscribe('x', 4.0)` and `v2 = chronoforge.ForgeVault('n2', stride=2).inscribe('y', 3.0)`. Merge via `chronoforge.warp_merge(v1, v2, bias_shift=1.0)` and return `m.checksum_sig(sep='|')`.",
            "ref": "import chronoforge\ndef solve():\n    v1 = chronoforge.ForgeVault('n1', stride=1).inscribe('x', 4.0)\n    v2 = chronoforge.ForgeVault('n2', stride=2).inscribe('y', 3.0)\n    return chronoforge.warp_merge(v1, v2, bias_shift=1.0).checksum_sig(sep='|')",
            "check": lambda ns: ns["solve"]() == "n1+n2|x|y|12",
        },
        {
            "name": "CF16_warp_merge_zero_bias", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve()` using `chronoforge`. Merge `chronoforge.ForgeVault('u', stride=2).inscribe('k', 5.0)` and `chronoforge.ForgeVault('v', stride=2).inscribe('k', 3.0)` with `bias_shift=0.0` and return `m.coalesce(floor_cap=0.0)`.",
            "ref": "import chronoforge\ndef solve():\n    v1 = chronoforge.ForgeVault('u', stride=2).inscribe('k', 5.0)\n    v2 = chronoforge.ForgeVault('v', stride=2).inscribe('k', 3.0)\n    return chronoforge.warp_merge(v1, v2, bias_shift=0.0).coalesce(floor_cap=0.0)",
            "check": lambda ns: ns["solve"]() == {"k": 16.0},
        },
        {
            "name": "CF17_warp_merge_then_pipe", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(min_w)` using `chronoforge`. Merge `chronoforge.ForgeVault('a', stride=1).inscribe('p', 2.0).inscribe('q', 8.0)` and `chronoforge.ForgeVault('b', stride=1).inscribe('q', 2.0)` with `bias_shift=1.0`, wrap in `chronoforge.ChronoPipeline(m)`, call `attach_filter(min_w=min_w)`, and return `emit_manifest(sep=':')`.",
            "ref": "import chronoforge\ndef solve(min_w):\n    v1 = chronoforge.ForgeVault('a', stride=1).inscribe('p', 2.0).inscribe('q', 8.0)\n    v2 = chronoforge.ForgeVault('b', stride=1).inscribe('q', 2.0)\n    m = chronoforge.warp_merge(v1, v2, bias_shift=1.0)\n    return chronoforge.ChronoPipeline(m).attach_filter(min_w=min_w).emit_manifest(sep=':')",
            "check": lambda ns: ns["solve"](5.0) == ("a+b:q:11", 1),
        },
        {
            "name": "CF18_pipe_param_rows", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(rows, min_w)` using `chronoforge`. Create `chronoforge.ForgeVault('cp', stride=3)`, inscribe every `(t, w)` in `rows`, wrap in `chronoforge.ChronoPipeline(v)`, call `attach_filter(min_w=min_w)`, and return `emit_manifest(sep='/')`.",
            "ref": "import chronoforge\ndef solve(rows, min_w):\n    v = chronoforge.ForgeVault('cp', stride=3)\n    for t, w in rows: v.inscribe(t, w)\n    return chronoforge.ChronoPipeline(v).attach_filter(min_w=min_w).emit_manifest(sep='/')",
            "check": lambda ns: ns["solve"]([("a", 1.0), ("b", 4.0), ("c", 5.0)], 10.0) == ("cp/b|c/27", 2),
        },
    ])
    # 19-22: ChronoPipeline edge cases & full compositions
    tests.extend([
        {
            "name": "CF19_pipe_empty_filter", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve()` using `chronoforge`. Create `chronoforge.ForgeVault('hi', stride=2).inscribe('a', 2.0)`, wrap in `chronoforge.ChronoPipeline(v)`, call `attach_filter(min_w=99.0)`, and return `emit_manifest(sep='-')`.",
            "ref": "import chronoforge\ndef solve():\n    v = chronoforge.ForgeVault('hi', stride=2).inscribe('a', 2.0)\n    return chronoforge.ChronoPipeline(v).attach_filter(min_w=99.0).emit_manifest(sep='-')",
            "check": lambda ns: ns["solve"]() == ("hi--0", 0),
        },
        {
            "name": "CF20_pipe_no_filter_default", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(rows)` using `chronoforge`. Create `chronoforge.ForgeVault('nf', stride=2)`, inscribe all `(t, w)` in `rows`, wrap in `chronoforge.ChronoPipeline(v)`, and return `emit_manifest(sep=':')` without calling `attach_filter`.",
            "ref": "import chronoforge\ndef solve(rows):\n    v = chronoforge.ForgeVault('nf', stride=2)\n    for t, w in rows: v.inscribe(t, w)\n    return chronoforge.ChronoPipeline(v).emit_manifest(sep=':')",
            "check": lambda ns: ns["solve"]([("b", 1.0), ("a", 2.0)]) == ("nf:a|b:6", 2),
        },
        {
            "name": "CF21_pulse_and_pipe_combo", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve(seed)` using `chronoforge`. Generate `seq = chronoforge.pulse_series(seed, 4, mod_ring=29)`, create `chronoforge.ForgeVault('pp', stride=1)`, inscribe `(f't{i}', float(x))` for `i, x in enumerate(seq)`, wrap in `chronoforge.ChronoPipeline(v)`, call `attach_filter(min_w=10.0)`, and return `emit_manifest(sep=':')`.",
            "ref": "import chronoforge\ndef solve(seed):\n    seq = chronoforge.pulse_series(seed, 4, mod_ring=29)\n    v = chronoforge.ForgeVault('pp', stride=1)\n    for i, x in enumerate(seq): v.inscribe(f't{i}', float(x))\n    return chronoforge.ChronoPipeline(v).attach_filter(min_w=10.0).emit_manifest(sep=':')",
            "check": lambda ns: ns["solve"](2) == ("pp:t1|t2:55", 2),
        },
        {
            "name": "CF22_double_warp_merge", "libs": ("chronoforge",),
            "prompt": "Write a Python function `solve()` using `chronoforge`. Build `v1 = chronoforge.ForgeVault('a', stride=1).inscribe('k', 2.0)`, `v2 = chronoforge.ForgeVault('b', stride=1).inscribe('k', 3.0)`, `v3 = chronoforge.ForgeVault('c', stride=1).inscribe('k', 4.0)`. Merge `m12 = chronoforge.warp_merge(v1, v2, bias_shift=1.0)`, then merge `m123 = chronoforge.warp_merge(m12, v3, bias_shift=1.0)`, and return `m123.coalesce(floor_cap=0.0)`.",
            "ref": "import chronoforge\ndef solve():\n    v1 = chronoforge.ForgeVault('a', stride=1).inscribe('k', 2.0)\n    v2 = chronoforge.ForgeVault('b', stride=1).inscribe('k', 3.0)\n    v3 = chronoforge.ForgeVault('c', stride=1).inscribe('k', 4.0)\n    m12 = chronoforge.warp_merge(v1, v2, bias_shift=1.0)\n    m123 = chronoforge.warp_merge(m12, v3, bias_shift=1.0)\n    return m123.coalesce(floor_cap=0.0)",
            "check": lambda ns: ns["solve"]() == {"k": 11.0},
        },
    ])
    return tests


def _vf_single_tests() -> list[dict]:
    tests = []
    # 1-5: SignalGrid peak_band
    specs_pk = [
        ("VF01_peak_gain3", "s1", 3.0, 7.0, [1.0, 2.5, 4.0], [7.5, 12.0]),
        ("VF02_peak_gain05", "s2", 0.5, 3.0, [4.0, 6.0, 10.0], [3.0, 5.0]),
        ("VF03_peak_empty", "s3", 2.0, 50.0, [1.0, 2.0], []),
        ("VF04_peak_neg_min", "s4", 2.0, -5.0, [-3.0, -2.0, 1.0], [-4.0, 2.0]),
        ("VF05_peak_all_keep", "s5", 4.0, 0.0, [0.5, 1.5, 2.0], [2.0, 6.0, 8.0]),
    ]
    for name, ch, gain, mv, inp, exp in specs_pk:
        tests.append({
            "name": name, "libs": ("vectraflow",),
            "prompt": f"Write a Python function `solve(vals)` using `vectraflow`. Create `vectraflow.SignalGrid('{ch}', gain={gain})`, push every number in `vals`, and return `g.peak_band(min_val={mv})`.",
            "ref": f"import vectraflow\ndef solve(vals):\n    g = vectraflow.SignalGrid('{ch}', gain={gain})\n    for v in vals: g.push(v)\n    return g.peak_band(min_val={mv})",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    # 6-9: energy_tag variations
    specs_et = [
        ("VF06_etag_colon", "chA", 2.0, ":", [1.0, 2.0, 3.0], "chA:3:12"),
        ("VF07_etag_pipe", "chB", 3.0, "|", [2.0, 4.0], "chB|2|18"),
        ("VF08_etag_empty", "chZ", 2.0, "/", [], "chZ/0/0"),
        ("VF09_etag_round", "chR", 0.5, "@", [3.0, 4.0], "chR@2@4"),
    ]
    for name, ch, gain, dl, inp, exp in specs_et:
        tests.append({
            "name": name, "libs": ("vectraflow",),
            "prompt": f"Write a Python function `solve(vals)` using `vectraflow`. Create `vectraflow.SignalGrid('{ch}', gain={gain})`, push every number in `vals`, and return `g.energy_tag(delim='{dl}')`.",
            "ref": f"import vectraflow\ndef solve(vals):\n    g = vectraflow.SignalGrid('{ch}', gain={gain})\n    for v in vals: g.push(v)\n    return g.energy_tag(delim='{dl}')",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    # 10-13: drift_deltas variations
    tests.extend([
        {
            "name": "VF10_drift_bias0", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow` that returns `vectraflow.drift_deltas(vals, step_bias=0.0)`.",
            "ref": "import vectraflow\ndef solve(vals):\n    return vectraflow.drift_deltas(vals, step_bias=0.0)",
            "check": lambda ns: ns["solve"]([5.0, 9.0, 7.0, 10.0]) == [4.0, -2.0, 3.0],
        },
        {
            "name": "VF11_drift_short_edge", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow` that returns `vectraflow.drift_deltas(vals, step_bias=2.5)`.",
            "ref": "import vectraflow\ndef solve(vals):\n    return vectraflow.drift_deltas(vals, step_bias=2.5)",
            "check": lambda ns: ns["solve"]([1.0, 3.0]) == [4.5] and ns["solve"]([9.0]) == [],
        },
        {
            "name": "VF12_drift_sum_neg_bias", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow` that computes `d = vectraflow.drift_deltas(vals, step_bias=-1.0)` and returns `round(sum(d), 2)`.",
            "ref": "import vectraflow\ndef solve(vals):\n    return round(sum(vectraflow.drift_deltas(vals, step_bias=-1.0)), 2)",
            "check": lambda ns: ns["solve"]([2.0, 5.0, 10.0]) == 6.0,
        },
        {
            "name": "VF13_drift_into_grid_peak", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Compute `d = vectraflow.drift_deltas(vals, step_bias=1.0)`, push every item of `d` into `vectraflow.SignalGrid('dg', gain=2.0)`, and return `g.peak_band(min_val=5.0)`.",
            "ref": "import vectraflow\ndef solve(vals):\n    g = vectraflow.SignalGrid('dg', gain=2.0)\n    for x in vectraflow.drift_deltas(vals, step_bias=1.0): g.push(x)\n    return g.peak_band(min_val=5.0)",
            "check": lambda ns: ns["solve"]([1.0, 2.0, 5.0, 10.0]) == [8.0, 12.0],
        },
    ])
    # 14-18: fold_grids variations
    tests.extend([
        {
            "name": "VF14_fold_unequal_len", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve()` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('a', gain=1.0).push(4.0).push(6.0).push(10.0)` and `g2 = vectraflow.SignalGrid('b', gain=1.0).push(2.0).push(8.0)`. Fold via `vectraflow.fold_grids(g1, g2, damp=0.5)` and return `m.peak_band(0.0)`.",
            "ref": "import vectraflow\ndef solve():\n    g1 = vectraflow.SignalGrid('a', gain=1.0).push(4.0).push(6.0).push(10.0)\n    g2 = vectraflow.SignalGrid('b', gain=1.0).push(2.0).push(8.0)\n    return vectraflow.fold_grids(g1, g2, damp=0.5).peak_band(0.0)",
            "check": lambda ns: ns["solve"]() == [3.0, 7.0],
        },
        {
            "name": "VF15_fold_energy_tag", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(damp)` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('u', gain=2.0).push(2.0).push(3.0)` and `g2 = vectraflow.SignalGrid('v', gain=1.0).push(4.0).push(2.0)`. Fold via `vectraflow.fold_grids(g1, g2, damp=damp)` and return `m.energy_tag(delim=':')`.",
            "ref": "import vectraflow\ndef solve(damp):\n    g1 = vectraflow.SignalGrid('u', gain=2.0).push(2.0).push(3.0)\n    g2 = vectraflow.SignalGrid('v', gain=1.0).push(4.0).push(2.0)\n    return vectraflow.fold_grids(g1, g2, damp=damp).energy_tag(delim=':')",
            "check": lambda ns: ns["solve"](0.5) == "u&v:2:8",
        },
        {
            "name": "VF16_fold_damp1", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve()` using `vectraflow`. Fold `vectraflow.SignalGrid('x', gain=2.0).push(1.0).push(2.0)` and `vectraflow.SignalGrid('y', gain=3.0).push(1.0).push(1.0)` with `damp=1.0` and return `(m.energy_tag(), m.peak_band(6.0))`.",
            "ref": "import vectraflow\ndef solve():\n    g1 = vectraflow.SignalGrid('x', gain=2.0).push(1.0).push(2.0)\n    g2 = vectraflow.SignalGrid('y', gain=3.0).push(1.0).push(1.0)\n    m = vectraflow.fold_grids(g1, g2, damp=1.0)\n    return (m.energy_tag(), m.peak_band(6.0))",
            "check": lambda ns: ns["solve"]() == ("x&y@2@12", [7.0]),
        },
        {
            "name": "VF17_fold_then_ledger", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(cap)` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('p', gain=2.0).push(2.0).push(5.0)` and `g2 = vectraflow.SignalGrid('q', gain=2.0).push(1.0).push(3.0)`. Fold with `damp=0.5`, wrap in `vectraflow.FlowLedger(m)`, call `set_ceiling(cap=cap)`, and return `summary_tuple(delim='|')`.",
            "ref": "import vectraflow\ndef solve(cap):\n    g1 = vectraflow.SignalGrid('p', gain=2.0).push(2.0).push(5.0)\n    g2 = vectraflow.SignalGrid('q', gain=2.0).push(1.0).push(3.0)\n    m = vectraflow.fold_grids(g1, g2, damp=0.5)\n    return vectraflow.FlowLedger(m).set_ceiling(cap=cap).summary_tuple(delim='|')",
            "check": lambda ns: ns["solve"](5.0) == ("p&q|1|3", 3.0),
        },
        {
            "name": "VF18_ledger_param", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals, cap)` using `vectraflow`. Create `vectraflow.SignalGrid('ld', gain=2.0)`, push all `vals`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=cap)`, and return `summary_tuple(delim=':')`.",
            "ref": "import vectraflow\ndef solve(vals, cap):\n    g = vectraflow.SignalGrid('ld', gain=2.0)\n    for v in vals: g.push(v)\n    return vectraflow.FlowLedger(g).set_ceiling(cap=cap).summary_tuple(delim=':')",
            "check": lambda ns: ns["solve"]([1.0, 2.0, 6.0], 5.0) == ("ld:2:6", 3.0),
        },
    ])
    # 19-22: FlowLedger edge cases & pipelines
    tests.extend([
        {
            "name": "VF19_ledger_empty_cap", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve()` using `vectraflow`. Create `vectraflow.SignalGrid('em', gain=3.0).push(5.0)`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=2.0)`, and return `summary_tuple(delim='-')`.",
            "ref": "import vectraflow\ndef solve():\n    g = vectraflow.SignalGrid('em', gain=3.0).push(5.0)\n    return vectraflow.FlowLedger(g).set_ceiling(cap=2.0).summary_tuple(delim='-')",
            "check": lambda ns: ns["solve"]() == ("em-0-0", 0.0),
        },
        {
            "name": "VF20_ledger_no_ceiling", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Create `vectraflow.SignalGrid('nc', gain=1.0)`, push all `vals`, wrap in `vectraflow.FlowLedger(g)`, and return `summary_tuple(delim='/')` without calling `set_ceiling`.",
            "ref": "import vectraflow\ndef solve(vals):\n    g = vectraflow.SignalGrid('nc', gain=1.0)\n    for v in vals: g.push(v)\n    return vectraflow.FlowLedger(g).summary_tuple(delim='/')",
            "check": lambda ns: ns["solve"]([2.0, 4.0, 6.0]) == ("nc/3/12", 4.0),
        },
        {
            "name": "VF21_drift_to_ledger", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Compute `d = vectraflow.drift_deltas(vals, step_bias=1.0)`, push every item of `d` into `vectraflow.SignalGrid('dl', gain=1.0)`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=4.0)`, and return `summary_tuple(delim=':')`.",
            "ref": "import vectraflow\ndef solve(vals):\n    g = vectraflow.SignalGrid('dl', gain=1.0)\n    for x in vectraflow.drift_deltas(vals, step_bias=1.0): g.push(x)\n    return vectraflow.FlowLedger(g).set_ceiling(cap=4.0).summary_tuple(delim=':')",
            "check": lambda ns: ns["solve"]([1.0, 3.0, 5.0, 12.0]) == ("dl:2:6", 3.0),
        },
        {
            "name": "VF22_double_fold", "libs": ("vectraflow",),
            "prompt": "Write a Python function `solve()` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('a', gain=1.0).push(4.0)`, `g2 = vectraflow.SignalGrid('b', gain=1.0).push(6.0)`, `g3 = vectraflow.SignalGrid('c', gain=1.0).push(5.0)`. Fold `m12 = vectraflow.fold_grids(g1, g2, damp=0.5)`, then fold `m123 = vectraflow.fold_grids(m12, g3, damp=0.5)`, and return `m123.peak_band(0.0)`.",
            "ref": "import vectraflow\ndef solve():\n    g1 = vectraflow.SignalGrid('a', gain=1.0).push(4.0)\n    g2 = vectraflow.SignalGrid('b', gain=1.0).push(6.0)\n    g3 = vectraflow.SignalGrid('c', gain=1.0).push(5.0)\n    m12 = vectraflow.fold_grids(g1, g2, damp=0.5)\n    return vectraflow.fold_grids(m12, g3, damp=0.5).peak_band(0.0)",
            "check": lambda ns: ns["solve"]() == [5.0],
        },
    ])
    return tests


def _gl_single_tests() -> list[dict]:
    tests = []
    specs_sl = [
        ("GL01_slice_rep2", "t1", 2, 5, [("a", 2), ("b", 3), ("c", 4)], {"b": 6, "c": 8}),
        ("GL02_slice_rep4", "t2", 4, 10, [("x", 2), ("y", 3)], {"y": 12}),
        ("GL03_slice_dup", "t3", 3, 1, [("a", 1), ("a", 2)], {"a": 9}),
        ("GL04_slice_empty", "t4", 2, 99, [("a", 5)], {}),
        ("GL05_slice_rep1", "t5", 1, 3, [("p", 2), ("q", 3), ("r", 5)], {"q": 3, "r": 5}),
    ]
    for name, pref, rep, mn, inp, exp in specs_sl:
        tests.append({
            "name": name, "libs": ("glyphloom",),
            "prompt": f"Write a Python function `solve(pairs)` using `glyphloom`. Create `glyphloom.LoomTape('{pref}', repeat={rep})`, weave every `(sym, n)` in `pairs`, and return `t.slice_counts(min_n={mn})`.",
            "ref": f"import glyphloom\ndef solve(pairs):\n    t = glyphloom.LoomTape('{pref}', repeat={rep})\n    for s, n in pairs: t.weave(s, n)\n    return t.slice_counts(min_n={mn})",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    specs_rb = [
        ("GL06_ribbon_colon", "rb1", 2, ":", [("b", 2), ("a", 1)], "rb1:a:b:6"),
        ("GL07_ribbon_pipe", "rb2", 3, "|", [("z", 1), ("k", 2)], "rb2|k|z|9"),
        ("GL08_ribbon_slash", "rb3", 1, "/", [("c", 3), ("a", 2), ("b", 1)], "rb3/a/b/c/6"),
        ("GL09_ribbon_empty", "rb0", 2, "-", [], "rb0-0"),
    ]
    for name, pref, rep, gl, inp, exp in specs_rb:
        tests.append({
            "name": name, "libs": ("glyphloom",),
            "prompt": f"Write a Python function `solve(pairs)` using `glyphloom`. Create `glyphloom.LoomTape('{pref}', repeat={rep})`, weave every `(sym, n)` in `pairs`, and return `t.ribbon_code(glue='{gl}')`.",
            "ref": f"import glyphloom\ndef solve(pairs):\n    t = glyphloom.LoomTape('{pref}', repeat={rep})\n    for s, n in pairs: t.weave(s, n)\n    return t.ribbon_code(glue='{gl}')",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    tests.extend([
        {
            "name": "GL10_cipher_step7", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(text)` using `glyphloom` that returns `glyphloom.shift_cipher(text, step=7, mod=26)`.",
            "ref": "import glyphloom\ndef solve(text):\n    return glyphloom.shift_cipher(text, step=7, mod=26)",
            "check": lambda ns: ns["solve"]("ab-Z!") == "hi-Z!",
        },
        {
            "name": "GL11_cipher_mod8", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(text)` using `glyphloom` that returns `glyphloom.shift_cipher(text, step=3, mod=8)`.",
            "ref": "import glyphloom\ndef solve(text):\n    return glyphloom.shift_cipher(text, step=3, mod=8)",
            "check": lambda ns: ns["solve"]("afg") == "dab",
        },
        {
            "name": "GL12_cipher_list_join", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(words)` using `glyphloom` that returns `'-'.join(glyphloom.shift_cipher(w, step=1, mod=26) for w in words)`.",
            "ref": "import glyphloom\ndef solve(words):\n    return '-'.join(glyphloom.shift_cipher(w, step=1, mod=26) for w in words)",
            "check": lambda ns: ns["solve"](["ab", "yz"]) == "bc-za",
        },
        {
            "name": "GL13_cipher_into_tape", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(words)` using `glyphloom`. Create `glyphloom.LoomTape('ci', repeat=2)`, for each `w` in `words` weave `(glyphloom.shift_cipher(w, step=3, mod=26), 1)`, and return `t.ribbon_code(glue=':')`.",
            "ref": "import glyphloom\ndef solve(words):\n    t = glyphloom.LoomTape('ci', repeat=2)\n    for w in words: t.weave(glyphloom.shift_cipher(w, step=3, mod=26), 1)\n    return t.ribbon_code(glue=':')",
            "check": lambda ns: ns["solve"](["b", "a"]) == "ci:d:e:4",
        },
        {
            "name": "GL14_braid_slice", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(pad)` using `glyphloom`. Build `t1 = glyphloom.LoomTape('west', repeat=2).weave('alpha', 2)` and `t2 = glyphloom.LoomTape('east', repeat=1).weave('alpha', 3).weave('beta', 1)`. Braid via `glyphloom.braid_tapes(t1, t2, pad=pad)` and return `(m.ribbon_code(glue=':'), len(m.slice_counts(min_n=5)))`.",
            "ref": "import glyphloom\ndef solve(pad):\n    t1 = glyphloom.LoomTape('west', repeat=2).weave('alpha', 2)\n    t2 = glyphloom.LoomTape('east', repeat=1).weave('alpha', 3).weave('beta', 1)\n    m = glyphloom.braid_tapes(t1, t2, pad=pad)\n    return (m.ribbon_code(glue=':'), len(m.slice_counts(min_n=5)))",
            "check": lambda ns: ns["solve"](2) == ("west_east:alpha:beta:12", 1),
        },
        {
            "name": "GL15_braid_ribbon", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve()` using `glyphloom`. Braid `glyphloom.LoomTape('u', repeat=1).weave('k', 4)` and `glyphloom.LoomTape('v', repeat=2).weave('j', 2)` with `pad=1` and return `m.ribbon_code(glue='/')`.",
            "ref": "import glyphloom\ndef solve():\n    t1 = glyphloom.LoomTape('u', repeat=1).weave('k', 4)\n    t2 = glyphloom.LoomTape('v', repeat=2).weave('j', 2)\n    return glyphloom.braid_tapes(t1, t2, pad=1).ribbon_code(glue='/')",
            "check": lambda ns: ns["solve"]() == "u_v/j/k/10",
        },
        {
            "name": "GL16_braid_pad0", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve()` using `glyphloom`. Braid `glyphloom.LoomTape('m', repeat=3).weave('a', 2)` and `glyphloom.LoomTape('n', repeat=2).weave('a', 2)` with `pad=0` and return `m.slice_counts(min_n=1)`.",
            "ref": "import glyphloom\ndef solve():\n    t1 = glyphloom.LoomTape('m', repeat=3).weave('a', 2)\n    t2 = glyphloom.LoomTape('n', repeat=2).weave('a', 2)\n    return glyphloom.braid_tapes(t1, t2, pad=0).slice_counts(min_n=1)",
            "check": lambda ns: ns["solve"]() == {"a": 10},
        },
        {
            "name": "GL17_braid_then_frame", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(min_n)` using `glyphloom`. Braid `glyphloom.LoomTape('p', repeat=2).weave('a', 1).weave('b', 4)` and `glyphloom.LoomTape('q', repeat=1).weave('b', 2)` with `pad=1`, wrap in `glyphloom.LoomFrame(m)`, call `drop_below(min_n=min_n)`, and return `banner_tuple(glue=':')`.",
            "ref": "import glyphloom\ndef solve(min_n):\n    t1 = glyphloom.LoomTape('p', repeat=2).weave('a', 1).weave('b', 4)\n    t2 = glyphloom.LoomTape('q', repeat=1).weave('b', 2)\n    m = glyphloom.braid_tapes(t1, t2, pad=1)\n    return glyphloom.LoomFrame(m).drop_below(min_n=min_n).banner_tuple(glue=':')",
            "check": lambda ns: ns["solve"](5) == ("p_q:b:11", 1),
        },
        {
            "name": "GL18_frame_param", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(pairs, min_n)` using `glyphloom`. Create `glyphloom.LoomTape('lf', repeat=3)`, weave all `(s, n)` in `pairs`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=min_n)`, and return `banner_tuple(glue='-')`.",
            "ref": "import glyphloom\ndef solve(pairs, min_n):\n    t = glyphloom.LoomTape('lf', repeat=3)\n    for s, n in pairs: t.weave(s, n)\n    return glyphloom.LoomFrame(t).drop_below(min_n=min_n).banner_tuple(glue='-')",
            "check": lambda ns: ns["solve"]([("a", 1), ("b", 3), ("c", 4)], 8) == ("lf-b-c-21", 2),
        },
        {
            "name": "GL19_frame_empty", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve()` using `glyphloom`. Create `glyphloom.LoomTape('em', repeat=2).weave('a', 2)`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=50)`, and return `banner_tuple(glue='~')`.",
            "ref": "import glyphloom\ndef solve():\n    t = glyphloom.LoomTape('em', repeat=2).weave('a', 2)\n    return glyphloom.LoomFrame(t).drop_below(min_n=50).banner_tuple(glue='~')",
            "check": lambda ns: ns["solve"]() == ("em~0", 0),
        },
        {
            "name": "GL20_frame_no_drop", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `glyphloom.LoomTape('nd', repeat=2)`, weave all `(s, n)` in `pairs`, wrap in `glyphloom.LoomFrame(t)`, and return `banner_tuple(glue='|')` without calling `drop_below`.",
            "ref": "import glyphloom\ndef solve(pairs):\n    t = glyphloom.LoomTape('nd', repeat=2)\n    for s, n in pairs: t.weave(s, n)\n    return glyphloom.LoomFrame(t).banner_tuple(glue='|')",
            "check": lambda ns: ns["solve"]([("b", 1), ("a", 2)]) == ("nd|a|b|6", 2),
        },
        {
            "name": "GL21_cipher_to_frame", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve(words)` using `glyphloom`. Create `glyphloom.LoomTape('cf', repeat=2)`, for `i, w` in `enumerate(words)` weave `(glyphloom.shift_cipher(w, step=1, mod=26), i + 1)`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=4)`, and return `banner_tuple(glue=':')`.",
            "ref": "import glyphloom\ndef solve(words):\n    t = glyphloom.LoomTape('cf', repeat=2)\n    for i, w in enumerate(words): t.weave(glyphloom.shift_cipher(w, step=1, mod=26), i + 1)\n    return glyphloom.LoomFrame(t).drop_below(min_n=4).banner_tuple(glue=':')",
            "check": lambda ns: ns["solve"](["a", "b", "c"]) == ("cf:c:d:10", 2),
        },
        {
            "name": "GL22_double_braid", "libs": ("glyphloom",),
            "prompt": "Write a Python function `solve()` using `glyphloom`. Build `t1 = glyphloom.LoomTape('a', repeat=1).weave('k', 2)`, `t2 = glyphloom.LoomTape('b', repeat=1).weave('k', 3)`, `t3 = glyphloom.LoomTape('c', repeat=1).weave('k', 4)`. Braid `m12 = glyphloom.braid_tapes(t1, t2, pad=1)`, then braid `m123 = glyphloom.braid_tapes(m12, t3, pad=1)`, and return `m123.slice_counts(min_n=1)`.",
            "ref": "import glyphloom\ndef solve():\n    t1 = glyphloom.LoomTape('a', repeat=1).weave('k', 2)\n    t2 = glyphloom.LoomTape('b', repeat=1).weave('k', 3)\n    t3 = glyphloom.LoomTape('c', repeat=1).weave('k', 4)\n    m12 = glyphloom.braid_tapes(t1, t2, pad=1)\n    return glyphloom.braid_tapes(m12, t3, pad=1).slice_counts(min_n=1)",
            "check": lambda ns: ns["solve"]() == {"k": 11},
        },
    ])
    return tests


def _qf_single_tests() -> list[dict]:
    tests = []
    specs_am = [
        ("QF01_above_f05", "u1", 0.5, 4.0, [("b", 6.0), ("a", 10.0), ("c", 8.0)], [("a", 5.0), ("c", 4.0)]),
        ("QF02_above_f20", "u2", 2.0, 5.0, [("x", 2.0), ("y", 3.0), ("z", 4.0)], [("y", 6.0), ("z", 8.0)]),
        ("QF03_above_dup", "u3", 0.5, 1.0, [("a", 4.0), ("a", 6.0)], [("a", 5.0)]),
        ("QF04_above_empty", "u4", 1.0, 99.0, [("k", 5.0)], []),
        ("QF05_above_zero_cut", "u5", 0.25, 0.0, [("b", 8.0), ("a", 4.0)], [("a", 1.0), ("b", 2.0)]),
    ]
    for name, un, fac, cut, inp, exp in specs_am:
        tests.append({
            "name": name, "libs": ("quantaflux",),
            "prompt": f"Write a Python function `solve(items)` using `quantaflux`. Create `quantaflux.FluxTank('{un}', factor={fac})`, pour every `(k, amt)` in `items`, and return `t.above_mark(cutoff={cut})`.",
            "ref": f"import quantaflux\ndef solve(items):\n    t = quantaflux.FluxTank('{un}', factor={fac})\n    for k, a in items: t.pour(k, a)\n    return t.above_mark(cutoff={cut})",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    specs_gs = [
        ("QF06_gauge_pipe", "mL", 0.5, "|", [("a", 6.0), ("b", 4.0)], "mL|2|5.0"),
        ("QF07_gauge_slash", "kg", 2.0, "/", [("x", 1.5), ("y", 2.5)], "kg/2/8.0"),
        ("QF08_gauge_empty", "L", 1.0, ":", [], "L:0:0"),
        ("QF09_gauge_hash", "mol", 0.5, "#", [("a", 3.0), ("b", 5.0), ("c", 2.0)], "mol#3#5.0"),
    ]
    for name, un, fac, sep, inp, exp in specs_gs:
        tests.append({
            "name": name, "libs": ("quantaflux",),
            "prompt": f"Write a Python function `solve(items)` using `quantaflux`. Create `quantaflux.FluxTank('{un}', factor={fac})`, pour every `(k, amt)` in `items`, and return `t.gauge_str(sep='{sep}')`.",
            "ref": f"import quantaflux\ndef solve(items):\n    t = quantaflux.FluxTank('{un}', factor={fac})\n    for k, a in items: t.pour(k, a)\n    return t.gauge_str(sep='{sep}')",
            "check": (lambda i=inp, e=exp: lambda ns: ns["solve"](i) == e)(),
        })
    tests.extend([
        {
            "name": "QF10_decay_ratio05", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(start)` using `quantaflux` that returns `quantaflux.decay_hops(start, 4, ratio=0.5)`.",
            "ref": "import quantaflux\ndef solve(start):\n    return quantaflux.decay_hops(start, 4, ratio=0.5)",
            "check": lambda ns: ns["solve"](24.0) == [24.0, 12.0, 6.0, 3.0],
        },
        {
            "name": "QF11_decay_zero_edge", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(start, n)` using `quantaflux` that returns `quantaflux.decay_hops(start, n, ratio=0.25)`.",
            "ref": "import quantaflux\ndef solve(start, n):\n    return quantaflux.decay_hops(start, n, ratio=0.25)",
            "check": lambda ns: ns["solve"](32.0, 3) == [32.0, 8.0, 2.0] and ns["solve"](32.0, 0) == [],
        },
        {
            "name": "QF12_decay_min_max_sum", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(start)` using `quantaflux` that computes `seq = quantaflux.decay_hops(start, 5, ratio=0.5)` and returns `(min(seq), max(seq), round(sum(seq), 2))`.",
            "ref": "import quantaflux\ndef solve(start):\n    seq = quantaflux.decay_hops(start, 5, ratio=0.5)\n    return (min(seq), max(seq), round(sum(seq), 2))",
            "check": lambda ns: ns["solve"](16.0) == (1.0, 16.0, 31.0),
        },
        {
            "name": "QF13_decay_into_tank_above", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(start)` using `quantaflux`. Compute `seq = quantaflux.decay_hops(start, 4, ratio=0.5)`, pour `(f'hop{i}', v)` for `i, v in enumerate(seq)` into `quantaflux.FluxTank('tank', factor=0.5)`, and return `t.above_mark(cutoff=3.0)`.",
            "ref": "import quantaflux\ndef solve(start):\n    t = quantaflux.FluxTank('tank', factor=0.5)\n    for i, v in enumerate(quantaflux.decay_hops(start, 4, ratio=0.5)): t.pour(f'hop{i}', v)\n    return t.above_mark(cutoff=3.0)",
            "check": lambda ns: ns["solve"](16.0) == [("hop0", 8.0), ("hop1", 4.0)],
        },
        {
            "name": "QF14_blend_above", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(off)` using `quantaflux`. Build `a = quantaflux.FluxTank('x', factor=0.5).pour('k', 8.0)` and `b = quantaflux.FluxTank('y', factor=1.0).pour('k', 2.0).pour('m', 1.0)`. Blend via `quantaflux.blend_tanks(a, b, offset=off)` and return `m.above_mark(cutoff=5.0)`.",
            "ref": "import quantaflux\ndef solve(off):\n    a = quantaflux.FluxTank('x', factor=0.5).pour('k', 8.0)\n    b = quantaflux.FluxTank('y', factor=1.0).pour('k', 2.0).pour('m', 1.0)\n    return quantaflux.blend_tanks(a, b, offset=off).above_mark(cutoff=5.0)",
            "check": lambda ns: ns["solve"](1.0) == [("k", 7.0)],
        },
        {
            "name": "QF15_blend_gauge", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve()` using `quantaflux`. Blend `quantaflux.FluxTank('u', factor=1.0).pour('a', 3.0)` and `quantaflux.FluxTank('v', factor=0.5).pour('b', 4.0)` with `offset=2.0` and return `m.gauge_str(sep='-')`.",
            "ref": "import quantaflux\ndef solve():\n    a = quantaflux.FluxTank('u', factor=1.0).pour('a', 3.0)\n    b = quantaflux.FluxTank('v', factor=0.5).pour('b', 4.0)\n    return quantaflux.blend_tanks(a, b, offset=2.0).gauge_str(sep='-')",
            "check": lambda ns: ns["solve"]() == "u/v-2-9.0",
        },
        {
            "name": "QF16_blend_zero_off", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve()` using `quantaflux`. Blend `quantaflux.FluxTank('p', factor=0.5).pour('k', 10.0)` and `quantaflux.FluxTank('q', factor=0.5).pour('k', 6.0)` with `offset=0.0` and return `m.above_mark(cutoff=0.0)`.",
            "ref": "import quantaflux\ndef solve():\n    a = quantaflux.FluxTank('p', factor=0.5).pour('k', 10.0)\n    b = quantaflux.FluxTank('q', factor=0.5).pour('k', 6.0)\n    return quantaflux.blend_tanks(a, b, offset=0.0).above_mark(cutoff=0.0)",
            "check": lambda ns: ns["solve"]() == [("k", 8.0)],
        },
        {
            "name": "QF17_blend_then_audit", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(low)` using `quantaflux`. Blend `quantaflux.FluxTank('a', factor=1.0).pour('p', 2.0).pour('q', 7.0)` and `quantaflux.FluxTank('b', factor=1.0).pour('q', 2.0)` with `offset=1.0`, wrap in `quantaflux.FluxAudit(m)`, call `set_floor(low=low)`, and return `audit_pair(sep=':')`.",
            "ref": "import quantaflux\ndef solve(low):\n    a = quantaflux.FluxTank('a', factor=1.0).pour('p', 2.0).pour('q', 7.0)\n    b = quantaflux.FluxTank('b', factor=1.0).pour('q', 2.0)\n    m = quantaflux.blend_tanks(a, b, offset=1.0)\n    return quantaflux.FluxAudit(m).set_floor(low=low).audit_pair(sep=':')",
            "check": lambda ns: ns["solve"](5.0) == ("a/b:1:10.0", 10.0),
        },
        {
            "name": "QF18_audit_param", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(items, low)` using `quantaflux`. Create `quantaflux.FluxTank('fa', factor=0.5)`, pour all `(k, amt)` in `items`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=low)`, and return `audit_pair(sep='|')`.",
            "ref": "import quantaflux\ndef solve(items, low):\n    t = quantaflux.FluxTank('fa', factor=0.5)\n    for k, a in items: t.pour(k, a)\n    return quantaflux.FluxAudit(t).set_floor(low=low).audit_pair(sep='|')",
            "check": lambda ns: ns["solve"]([("a", 4.0), ("b", 10.0), ("c", 14.0)], 5.0) == ("fa|2|12.0", 7.0),
        },
        {
            "name": "QF19_audit_empty", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve()` using `quantaflux`. Create `quantaflux.FluxTank('em', factor=0.5).pour('a', 4.0)`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=99.0)`, and return `audit_pair(sep='-')`.",
            "ref": "import quantaflux\ndef solve():\n    t = quantaflux.FluxTank('em', factor=0.5).pour('a', 4.0)\n    return quantaflux.FluxAudit(t).set_floor(low=99.0).audit_pair(sep='-')",
            "check": lambda ns: ns["solve"]() == ("em-0-0", 0.0),
        },
        {
            "name": "QF20_audit_no_floor", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `quantaflux.FluxTank('nf', factor=1.0)`, pour all `(k, amt)` in `items`, wrap in `quantaflux.FluxAudit(t)`, and return `audit_pair(sep='/')` without calling `set_floor`.",
            "ref": "import quantaflux\ndef solve(items):\n    t = quantaflux.FluxTank('nf', factor=1.0)\n    for k, a in items: t.pour(k, a)\n    return quantaflux.FluxAudit(t).audit_pair(sep='/')",
            "check": lambda ns: ns["solve"]([("a", 2.0), ("b", 6.0)]) == ("nf/2/8.0", 6.0),
        },
        {
            "name": "QF21_decay_to_audit", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve(start)` using `quantaflux`. Compute `seq = quantaflux.decay_hops(start, 4, ratio=0.5)`, pour `(f'h{i}', v)` for `i, v in enumerate(seq)` into `quantaflux.FluxTank('da', factor=1.0)`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=5.0)`, and return `audit_pair(sep=':')`.",
            "ref": "import quantaflux\ndef solve(start):\n    t = quantaflux.FluxTank('da', factor=1.0)\n    for i, v in enumerate(quantaflux.decay_hops(start, 4, ratio=0.5)): t.pour(f'h{i}', v)\n    return quantaflux.FluxAudit(t).set_floor(low=5.0).audit_pair(sep=':')",
            "check": lambda ns: ns["solve"](16.0) == ("da:2:24.0", 16.0),
        },
        {
            "name": "QF22_double_blend", "libs": ("quantaflux",),
            "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('a', factor=1.0).pour('k', 2.0)`, `b = quantaflux.FluxTank('b', factor=1.0).pour('k', 3.0)`, `c = quantaflux.FluxTank('c', factor=1.0).pour('k', 4.0)`. Blend `m12 = quantaflux.blend_tanks(a, b, offset=1.0)`, then blend `m123 = quantaflux.blend_tanks(m12, c, offset=1.0)`, and return `m123.above_mark(cutoff=0.0)`.",
            "ref": "import quantaflux\ndef solve():\n    a = quantaflux.FluxTank('a', factor=1.0).pour('k', 2.0)\n    b = quantaflux.FluxTank('b', factor=1.0).pour('k', 3.0)\n    c = quantaflux.FluxTank('c', factor=1.0).pour('k', 4.0)\n    m12 = quantaflux.blend_tanks(a, b, offset=1.0)\n    return quantaflux.blend_tanks(m12, c, offset=1.0).above_mark(cutoff=0.0)",
            "check": lambda ns: ns["solve"]() == [("k", 11.0)],
        },
    ])
    return tests


def _cross_32_tests() -> list[dict]:
    """32 unseen zero-shot Cross-Library tests covering ALL 6 pairs (4 each = 24) + 4 three-way + 4 four-way!"""
    return [
        # --- Pair 1: chronoforge + vectraflow (4 tests) ---
        {
            "name": "X01_cf_vf_pulse_grid", "libs": ("chronoforge", "vectraflow"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Compute `seq = chronoforge.pulse_series(2, 3, mod_ring=20)`, create `vectraflow.SignalGrid('cf', gain=2.0)`, push every item of `seq`, and return `g.energy_tag(delim=':')`.",
            "ref": "import chronoforge, vectraflow\ndef solve():\n    g = vectraflow.SignalGrid('cf', gain=2.0)\n    for x in chronoforge.pulse_series(2, 3, mod_ring=20): g.push(float(x))\n    return g.energy_tag(delim=':')",
            "check": lambda ns: ns["solve"]() == "cf:3:22",
        },
        {
            "name": "X02_cf_vf_drift_vault", "libs": ("chronoforge", "vectraflow"),
            "prompt": "Write a Python function `solve(vals)` using BOTH `vectraflow` and `chronoforge`. Compute `d = vectraflow.drift_deltas(vals, step_bias=1.0)`, create `chronoforge.ForgeVault('dv', stride=2)`, inscribe `(f'd{i}', v)` for `i, v in enumerate(d)`, and return `v.checksum_sig(sep='/')`.",
            "ref": "import chronoforge, vectraflow\ndef solve(vals):\n    v = chronoforge.ForgeVault('dv', stride=2)\n    for i, x in enumerate(vectraflow.drift_deltas(vals, step_bias=1.0)): v.inscribe(f'd{i}', x)\n    return v.checksum_sig(sep='/')",
            "check": lambda ns: ns["solve"]([1.0, 3.0, 6.0]) == "dv/d0|d1/14",
        },
        {
            "name": "X03_cf_vf_coal_ledger", "libs": ("chronoforge", "vectraflow"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Create `chronoforge.ForgeVault('k', stride=2).inscribe('a', 2.0).inscribe('b', 5.0)`, get `vals = list(v.coalesce(floor_cap=0.0).values())`, push all `vals` into `vectraflow.SignalGrid('vl', gain=1.0)`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=8.0)`, and return `summary_tuple(delim='|')`.",
            "ref": "import chronoforge, vectraflow\ndef solve():\n    v = chronoforge.ForgeVault('k', stride=2).inscribe('a', 2.0).inscribe('b', 5.0)\n    g = vectraflow.SignalGrid('vl', gain=1.0)\n    for x in v.coalesce(floor_cap=0.0).values(): g.push(x)\n    return vectraflow.FlowLedger(g).set_ceiling(cap=8.0).summary_tuple(delim='|')",
            "check": lambda ns: ns["solve"]() == ("vl|1|4", 4.0),
        },
        {
            "name": "X04_cf_vf_dual_tuple", "libs": ("chronoforge", "vectraflow"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Return `(chronoforge.ForgeVault('a', stride=1).inscribe('x', 5.0).checksum_sig(sep=':'), vectraflow.SignalGrid('b', gain=2.0).push(3.0).energy_tag(delim=':'))`.",
            "ref": "import chronoforge, vectraflow\ndef solve():\n    return (chronoforge.ForgeVault('a', stride=1).inscribe('x', 5.0).checksum_sig(sep=':'), vectraflow.SignalGrid('b', gain=2.0).push(3.0).energy_tag(delim=':'))",
            "check": lambda ns: ns["solve"]() == ("a:x:5", "b:1:6"),
        },
        # --- Pair 2 (INDEPENDENT!): glyphloom + quantaflux (4 tests) ---
        {
            "name": "X05_gl_qf_cipher_tank", "libs": ("glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve(word)` using BOTH `glyphloom` and `quantaflux`. Compute `k = glyphloom.shift_cipher(word, step=3, mod=26)`, create `quantaflux.FluxTank('gq', factor=0.5).pour(k, 12.0)`, and return `t.above_mark(cutoff=1.0)`.",
            "ref": "import glyphloom, quantaflux\ndef solve(word):\n    k = glyphloom.shift_cipher(word, step=3, mod=26)\n    return quantaflux.FluxTank('gq', factor=0.5).pour(k, 12.0).above_mark(cutoff=1.0)",
            "check": lambda ns: ns["solve"]("ab") == [("de", 6.0)],
        },
        {
            "name": "X06_gl_qf_decay_tape", "libs": ("glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `glyphloom`. Compute `seq = quantaflux.decay_hops(8.0, 3, ratio=0.5)`, create `glyphloom.LoomTape('dt', repeat=1)`, weave `(f'd{i}', int(v))` for `i, v in enumerate(seq)`, and return `t.ribbon_code(glue=':')`.",
            "ref": "import glyphloom, quantaflux\ndef solve():\n    t = glyphloom.LoomTape('dt', repeat=1)\n    for i, v in enumerate(quantaflux.decay_hops(8.0, 3, ratio=0.5)): t.weave(f'd{i}', int(v))\n    return t.ribbon_code(glue=':')",
            "check": lambda ns: ns["solve"]() == "dt:d0:d1:d2:14",
        },
        {
            "name": "X07_gl_qf_tape_audit", "libs": ("glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `quantaflux`. Create `glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)`, pour every `(k, float(n))` from `t.slice_counts(min_n=1).items()` into `quantaflux.FluxTank('ga', factor=1.0)`, wrap in `quantaflux.FluxAudit(tank)`, call `set_floor(low=5.0)`, and return `audit_pair(sep='|')`.",
            "ref": "import glyphloom, quantaflux\ndef solve():\n    t = glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)\n    tank = quantaflux.FluxTank('ga', factor=1.0)\n    for k, n in t.slice_counts(min_n=1).items(): tank.pour(k, float(n))\n    return quantaflux.FluxAudit(tank).set_floor(low=5.0).audit_pair(sep='|')",
            "check": lambda ns: ns["solve"]() == ("ga|1|8.0", 8.0),
        },
        {
            "name": "X08_gl_qf_dual_tuple", "libs": ("glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `quantaflux`. Return `(glyphloom.LoomTape('g', repeat=2).weave('a', 3).ribbon_code(glue='-'), quantaflux.FluxTank('q', factor=0.5).pour('a', 8.0).gauge_str(sep=':'))`.",
            "ref": "import glyphloom, quantaflux\ndef solve():\n    return (glyphloom.LoomTape('g', repeat=2).weave('a', 3).ribbon_code(glue='-'), quantaflux.FluxTank('q', factor=0.5).pour('a', 8.0).gauge_str(sep=':'))",
            "check": lambda ns: ns["solve"]() == ("g-a-6", "q:1:4.0"),
        },
        # --- Pair 3: chronoforge + glyphloom (4 tests) ---
        {
            "name": "X09_cf_gl_cipher_vault", "libs": ("chronoforge", "glyphloom"),
            "prompt": "Write a Python function `solve(word)` using BOTH `glyphloom` and `chronoforge`. Compute `tag = glyphloom.shift_cipher(word, step=2, mod=26)`, create `chronoforge.ForgeVault('cg', stride=3).inscribe(tag, 2.0)`, and return `v.checksum_sig(sep=':')`.",
            "ref": "import chronoforge, glyphloom\ndef solve(word):\n    tag = glyphloom.shift_cipher(word, step=2, mod=26)\n    return chronoforge.ForgeVault('cg', stride=3).inscribe(tag, 2.0).checksum_sig(sep=':')",
            "check": lambda ns: ns["solve"]("ab") == "cg:cd:6",
        },
        {
            "name": "X10_cf_gl_pulse_tape", "libs": ("chronoforge", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `glyphloom`. Compute `p = chronoforge.pulse_series(2, 3, mod_ring=20)`, weave `(f'p{i}', v)` for `i, v in enumerate(p)` into `glyphloom.LoomTape('pt', repeat=1)`, and return `t.slice_counts(min_n=5)`.",
            "ref": "import chronoforge, glyphloom\ndef solve():\n    t = glyphloom.LoomTape('pt', repeat=1)\n    for i, v in enumerate(chronoforge.pulse_series(2, 3, mod_ring=20)): t.weave(f'p{i}', v)\n    return t.slice_counts(min_n=5)",
            "check": lambda ns: ns["solve"]() == {"p1": 7},
        },
        {
            "name": "X11_cf_gl_tape_pipe", "libs": ("chronoforge", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `chronoforge`. Create `glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)`, inscribe every `(k, float(n))` from `t.slice_counts(min_n=1).items()` into `chronoforge.ForgeVault('tp', stride=1)`, wrap in `chronoforge.ChronoPipeline(v)`, call `attach_filter(min_w=5.0)`, and return `emit_manifest(sep=':')`.",
            "ref": "import chronoforge, glyphloom\ndef solve():\n    t = glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)\n    v = chronoforge.ForgeVault('tp', stride=1)\n    for k, n in t.slice_counts(min_n=1).items(): v.inscribe(k, float(n))\n    return chronoforge.ChronoPipeline(v).attach_filter(min_w=5.0).emit_manifest(sep=':')",
            "check": lambda ns: ns["solve"]() == ("tp:b:8", 1),
        },
        {
            "name": "X12_cf_gl_dual_tuple", "libs": ("chronoforge", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `glyphloom`. Return `(chronoforge.pulse_series(1, 2, mod_ring=15), glyphloom.shift_cipher('xy', step=2, mod=26))`.",
            "ref": "import chronoforge, glyphloom\ndef solve():\n    return (chronoforge.pulse_series(1, 2, mod_ring=15), glyphloom.shift_cipher('xy', step=2, mod=26))",
            "check": lambda ns: ns["solve"]() == ([1, 5], "za"),
        },
        # --- Pair 4: chronoforge + quantaflux (4 tests) ---
        {
            "name": "X13_cf_qf_decay_vault", "libs": ("chronoforge", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `chronoforge`. Compute `seq = quantaflux.decay_hops(8.0, 3, ratio=0.5)`, inscribe `(f'd{i}', v)` into `chronoforge.ForgeVault('dq', stride=1)`, and return `v.checksum_sig(sep='-')`.",
            "ref": "import chronoforge, quantaflux\ndef solve():\n    v = chronoforge.ForgeVault('dq', stride=1)\n    for i, x in enumerate(quantaflux.decay_hops(8.0, 3, ratio=0.5)): v.inscribe(f'd{i}', x)\n    return v.checksum_sig(sep='-')",
            "check": lambda ns: ns["solve"]() == "dq-d0|d1|d2-14",
        },
        {
            "name": "X14_cf_qf_pulse_tank", "libs": ("chronoforge", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `quantaflux`. Compute `p = chronoforge.pulse_series(2, 3, mod_ring=20)`, pour `(f'p{i}', float(v))` into `quantaflux.FluxTank('pq', factor=1.0)`, and return `t.gauge_str(sep=':')`.",
            "ref": "import chronoforge, quantaflux\ndef solve():\n    t = quantaflux.FluxTank('pq', factor=1.0)\n    for i, v in enumerate(chronoforge.pulse_series(2, 3, mod_ring=20)): t.pour(f'p{i}', float(v))\n    return t.gauge_str(sep=':')",
            "check": lambda ns: ns["solve"]() == "pq:3:11.0",
        },
        {
            "name": "X15_cf_qf_vault_audit", "libs": ("chronoforge", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `quantaflux`. Create `chronoforge.ForgeVault('v', stride=2).inscribe('a', 1.0).inscribe('b', 4.0)`, pour every `(k, val)` from `v.coalesce(floor_cap=0.0).items()` into `quantaflux.FluxTank('va', factor=1.0)`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=5.0)`, and return `audit_pair(sep=':')`.",
            "ref": "import chronoforge, quantaflux\ndef solve():\n    v = chronoforge.ForgeVault('v', stride=2).inscribe('a', 1.0).inscribe('b', 4.0)\n    t = quantaflux.FluxTank('va', factor=1.0)\n    for k, val in v.coalesce(floor_cap=0.0).items(): t.pour(k, val)\n    return quantaflux.FluxAudit(t).set_floor(low=5.0).audit_pair(sep=':')",
            "check": lambda ns: ns["solve"]() == ("va:1:8.0", 8.0),
        },
        {
            "name": "X16_cf_qf_dual_tuple", "libs": ("chronoforge", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `quantaflux`. Return `(chronoforge.ForgeVault('c', stride=2).inscribe('a', 3.0).coalesce(0.0), quantaflux.decay_hops(8.0, 2, ratio=0.5))`.",
            "ref": "import chronoforge, quantaflux\ndef solve():\n    return (chronoforge.ForgeVault('c', stride=2).inscribe('a', 3.0).coalesce(0.0), quantaflux.decay_hops(8.0, 2, ratio=0.5))",
            "check": lambda ns: ns["solve"]() == ({"a": 6.0}, [8.0, 4.0]),
        },
        # --- Pair 5: vectraflow + glyphloom (4 tests) ---
        {
            "name": "X17_vf_gl_cipher_grid", "libs": ("vectraflow", "glyphloom"),
            "prompt": "Write a Python function `solve(word)` using BOTH `glyphloom` and `vectraflow`. Compute `ch = glyphloom.shift_cipher(word, step=1, mod=26)`, create `vectraflow.SignalGrid(ch, gain=2.0).push(3.0).push(2.0)`, and return `g.energy_tag(delim=':')`.",
            "ref": "import vectraflow, glyphloom\ndef solve(word):\n    ch = glyphloom.shift_cipher(word, step=1, mod=26)\n    return vectraflow.SignalGrid(ch, gain=2.0).push(3.0).push(2.0).energy_tag(delim=':')",
            "check": lambda ns: ns["solve"]("ab") == "bc:2:10",
        },
        {
            "name": "X18_vf_gl_drift_tape", "libs": ("vectraflow", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `glyphloom`. Compute `d = vectraflow.drift_deltas([2.0, 5.0, 9.0], step_bias=1.0)`, weave `(f'd{i}', int(v))` into `glyphloom.LoomTape('vg', repeat=1)`, and return `t.ribbon_code(glue='-')`.",
            "ref": "import vectraflow, glyphloom\ndef solve():\n    t = glyphloom.LoomTape('vg', repeat=1)\n    for i, v in enumerate(vectraflow.drift_deltas([2.0, 5.0, 9.0], step_bias=1.0)): t.weave(f'd{i}', int(v))\n    return t.ribbon_code(glue='-')",
            "check": lambda ns: ns["solve"]() == "vg-d0-d1-9",
        },
        {
            "name": "X19_vf_gl_tape_ledger", "libs": ("vectraflow", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `vectraflow`. Create `glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)`, push every value of `t.slice_counts(min_n=1).values()` into `vectraflow.SignalGrid('gl', gain=1.0)`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=5.0)`, and return `summary_tuple(delim=':')`.",
            "ref": "import vectraflow, glyphloom\ndef solve():\n    t = glyphloom.LoomTape('t', repeat=2).weave('a', 1).weave('b', 4)\n    g = vectraflow.SignalGrid('gl', gain=1.0)\n    for x in t.slice_counts(min_n=1).values(): g.push(float(x))\n    return vectraflow.FlowLedger(g).set_ceiling(cap=5.0).summary_tuple(delim=':')",
            "check": lambda ns: ns["solve"]() == ("gl:1:2", 2.0),
        },
        {
            "name": "X20_vf_gl_dual_tuple", "libs": ("vectraflow", "glyphloom"),
            "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `glyphloom`. Return `(vectraflow.drift_deltas([1.0, 4.0], step_bias=0.0), glyphloom.LoomTape('g', repeat=3).weave('a', 2).ribbon_code(glue=':'))`.",
            "ref": "import vectraflow, glyphloom\ndef solve():\n    return (vectraflow.drift_deltas([1.0, 4.0], step_bias=0.0), glyphloom.LoomTape('g', repeat=3).weave('a', 2).ribbon_code(glue=':'))",
            "check": lambda ns: ns["solve"]() == ([3.0], "g:a:6"),
        },
        # --- Pair 6: vectraflow + quantaflux (4 tests) ---
        {
            "name": "X21_vf_qf_decay_grid", "libs": ("vectraflow", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `vectraflow`. Compute `seq = quantaflux.decay_hops(8.0, 3, ratio=0.5)`, push every item into `vectraflow.SignalGrid('dq', gain=2.0)`, and return `g.peak_band(min_val=8.0)`.",
            "ref": "import vectraflow, quantaflux\ndef solve():\n    g = vectraflow.SignalGrid('dq', gain=2.0)\n    for x in quantaflux.decay_hops(8.0, 3, ratio=0.5): g.push(x)\n    return g.peak_band(min_val=8.0)",
            "check": lambda ns: ns["solve"]() == [16.0, 8.0],
        },
        {
            "name": "X22_vf_qf_drift_tank", "libs": ("vectraflow", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `quantaflux`. Compute `d = vectraflow.drift_deltas([1.0, 4.0, 9.0], step_bias=1.0)`, pour `(f'd{i}', v)` into `quantaflux.FluxTank('vq', factor=0.5)`, and return `t.gauge_str(sep=':')`.",
            "ref": "import vectraflow, quantaflux\ndef solve():\n    t = quantaflux.FluxTank('vq', factor=0.5)\n    for i, v in enumerate(vectraflow.drift_deltas([1.0, 4.0, 9.0], step_bias=1.0)): t.pour(f'd{i}', v)\n    return t.gauge_str(sep=':')",
            "check": lambda ns: ns["solve"]() == "vq:2:5.0",
        },
        {
            "name": "X23_vf_qf_tank_ledger", "libs": ("vectraflow", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `vectraflow`. Create `quantaflux.FluxTank('t', factor=1.0).pour('a', 2.0).pour('b', 8.0)`, push every volume `val` from `t.above_mark(cutoff=0.0)` into `vectraflow.SignalGrid('ql', gain=1.0)`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=5.0)`, and return `summary_tuple(delim='/')`.",
            "ref": "import vectraflow, quantaflux\ndef solve():\n    t = quantaflux.FluxTank('t', factor=1.0).pour('a', 2.0).pour('b', 8.0)\n    g = vectraflow.SignalGrid('ql', gain=1.0)\n    for _, val in t.above_mark(cutoff=0.0): g.push(val)\n    return vectraflow.FlowLedger(g).set_ceiling(cap=5.0).summary_tuple(delim='/')",
            "check": lambda ns: ns["solve"]() == ("ql/1/2", 2.0),
        },
        {
            "name": "X24_vf_qf_dual_tuple", "libs": ("vectraflow", "quantaflux"),
            "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `quantaflux`. Return `(vectraflow.SignalGrid('v', gain=1.0).push(5.0).energy_tag(delim=':'), quantaflux.FluxTank('q', factor=1.0).pour('a', 5.0).gauge_str(sep=':'))`.",
            "ref": "import vectraflow, quantaflux\ndef solve():\n    return (vectraflow.SignalGrid('v', gain=1.0).push(5.0).energy_tag(delim=':'), quantaflux.FluxTank('q', factor=1.0).pour('a', 5.0).gauge_str(sep=':'))",
            "check": lambda ns: ns["solve"]() == ("v:1:5", "q:1:5.0"),
        },
        # --- 3-Way Zero-Shot Compositions (4 tests) ---
        {
            "name": "X25_3way_cf_vf_gl", "libs": ("chronoforge", "vectraflow", "glyphloom"),
            "prompt": "Write a Python function `solve()` using `chronoforge`, `vectraflow`, AND `glyphloom`. Compute `ch = glyphloom.shift_cipher('a', step=2, mod=26)`, `p = chronoforge.pulse_series(2, 2, mod_ring=20)`, push `p` into `vectraflow.SignalGrid(ch, gain=1.0)`, and return `g.energy_tag(delim=':')`.",
            "ref": "import chronoforge, vectraflow, glyphloom\ndef solve():\n    ch = glyphloom.shift_cipher('a', step=2, mod=26)\n    g = vectraflow.SignalGrid(ch, gain=1.0)\n    for x in chronoforge.pulse_series(2, 2, mod_ring=20): g.push(float(x))\n    return g.energy_tag(delim=':')",
            "check": lambda ns: ns["solve"]() == "c:2:9",
        },
        {
            "name": "X26_3way_cf_vf_qf", "libs": ("chronoforge", "vectraflow", "quantaflux"),
            "prompt": "Write a Python function `solve()` using `chronoforge`, `vectraflow`, AND `quantaflux`. Compute `p = chronoforge.pulse_series(2, 2, mod_ring=20)`, `d = vectraflow.drift_deltas(p, step_bias=1.0)`, pour `('d0', d[0])` into `quantaflux.FluxTank('tri', factor=0.5)`, and return `t.gauge_str(sep=':')`.",
            "ref": "import chronoforge, vectraflow, quantaflux\ndef solve():\n    p = chronoforge.pulse_series(2, 2, mod_ring=20)\n    d = vectraflow.drift_deltas(p, step_bias=1.0)\n    return quantaflux.FluxTank('tri', factor=0.5).pour('d0', d[0]).gauge_str(sep=':')",
            "check": lambda ns: ns["solve"]() == "tri:1:3.0",
        },
        {
            "name": "X27_3way_cf_gl_qf", "libs": ("chronoforge", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using `chronoforge`, `glyphloom`, AND `quantaflux`. Compute `tag = glyphloom.shift_cipher('a', step=3, mod=26)` and `seq = quantaflux.decay_hops(8.0, 2, ratio=0.5)`. Create `chronoforge.ForgeVault('tri', stride=1).inscribe(tag, sum(seq))`, and return `v.checksum_sig(sep=':')`.",
            "ref": "import chronoforge, glyphloom, quantaflux\ndef solve():\n    tag = glyphloom.shift_cipher('a', step=3, mod=26)\n    seq = quantaflux.decay_hops(8.0, 2, ratio=0.5)\n    return chronoforge.ForgeVault('tri', stride=1).inscribe(tag, sum(seq)).checksum_sig(sep=':')",
            "check": lambda ns: ns["solve"]() == "tri:d:12",
        },
        {
            "name": "X28_3way_vf_gl_qf", "libs": ("vectraflow", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using `vectraflow`, `glyphloom`, AND `quantaflux`. Compute `ch = glyphloom.shift_cipher('ab', step=2, mod=26)` and `seq = quantaflux.decay_hops(8.0, 2, ratio=0.5)`. Push `seq` into `vectraflow.SignalGrid(ch, gain=1.0)` and return `g.energy_tag(delim=':')`.",
            "ref": "import vectraflow, glyphloom, quantaflux\ndef solve():\n    ch = glyphloom.shift_cipher('ab', step=2, mod=26)\n    g = vectraflow.SignalGrid(ch, gain=1.0)\n    for x in quantaflux.decay_hops(8.0, 2, ratio=0.5): g.push(x)\n    return g.energy_tag(delim=':')",
            "check": lambda ns: ns["solve"]() == "cd:2:12",
        },
        # --- 4-Way Full-Stack Zero-Shot Compositions (4 tests) ---
        {
            "name": "X29_4way_all_pipeline_a", "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using ALL FOUR libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`). 1) `ch = glyphloom.shift_cipher('a', step=1, mod=26)`; 2) `p = chronoforge.pulse_series(2, 2, mod_ring=20)`; 3) `d = vectraflow.drift_deltas(p, step_bias=0.0)`; 4) pour `('k', d[0])` into `quantaflux.FluxTank(ch, factor=2.0)` and return `t.gauge_str(sep=':')`.",
            "ref": "import chronoforge, vectraflow, glyphloom, quantaflux\ndef solve():\n    ch = glyphloom.shift_cipher('a', step=1, mod=26)\n    p = chronoforge.pulse_series(2, 2, mod_ring=20)\n    d = vectraflow.drift_deltas(p, step_bias=0.0)\n    return quantaflux.FluxTank(ch, factor=2.0).pour('k', d[0]).gauge_str(sep=':')",
            "check": lambda ns: ns["solve"]() == "b:1:10.0",
        },
        {
            "name": "X30_4way_all_pipeline_b", "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using ALL FOUR libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`). 1) `seq = quantaflux.decay_hops(8.0, 2, ratio=0.5)`; 2) `d = vectraflow.drift_deltas(seq, step_bias=10.0)`; 3) `tag = glyphloom.shift_cipher('b', step=2, mod=26)`; 4) create `chronoforge.ForgeVault('all', stride=2).inscribe(tag, d[0])` and return `v.checksum_sig(sep=':')`.",
            "ref": "import chronoforge, vectraflow, glyphloom, quantaflux\ndef solve():\n    seq = quantaflux.decay_hops(8.0, 2, ratio=0.5)\n    d = vectraflow.drift_deltas(seq, step_bias=10.0)\n    tag = glyphloom.shift_cipher('b', step=2, mod=26)\n    return chronoforge.ForgeVault('all', stride=2).inscribe(tag, d[0]).checksum_sig(sep=':')",
            "check": lambda ns: ns["solve"]() == "all:d:12",
        },
        {
            "name": "X31_4way_all_tuple", "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using ALL FOUR libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`). Return a 4-tuple: `(chronoforge.pulse_series(1, 2, mod_ring=10)[1], vectraflow.drift_deltas([2.0, 5.0], step_bias=0.0)[0], glyphloom.shift_cipher('a', step=3, mod=26), quantaflux.decay_hops(4.0, 2, ratio=0.5)[1])`.",
            "ref": "import chronoforge, vectraflow, glyphloom, quantaflux\ndef solve():\n    return (chronoforge.pulse_series(1, 2, mod_ring=10)[1], vectraflow.drift_deltas([2.0, 5.0], step_bias=0.0)[0], glyphloom.shift_cipher('a', step=3, mod=26), quantaflux.decay_hops(4.0, 2, ratio=0.5)[1])",
            "check": lambda ns: ns["solve"]() == (0, 3.0, "d", 2.0),
        },
        {
            "name": "X32_4way_all_tape", "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux"),
            "prompt": "Write a Python function `solve()` using ALL FOUR libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`). Compute `a = chronoforge.pulse_series(2, 2, mod_ring=20)[1]`, `b = int(vectraflow.drift_deltas([1.0, 4.0], step_bias=0.0)[0])`, `c = int(quantaflux.decay_hops(4.0, 2, ratio=0.5)[1])`. Create `glyphloom.LoomTape('q4', repeat=1).weave('s', a + b + c)` and return `t.ribbon_code(glue=':')`.",
            "ref": "import chronoforge, vectraflow, glyphloom, quantaflux\ndef solve():\n    a = chronoforge.pulse_series(2, 2, mod_ring=20)[1]\n    b = int(vectraflow.drift_deltas([1.0, 4.0], step_bias=0.0)[0])\n    c = int(quantaflux.decay_hops(4.0, 2, ratio=0.5)[1])\n    return glyphloom.LoomTape('q4', repeat=1).weave('s', a + b + c).ribbon_code(glue=':')",
            "check": lambda ns: ns["solve"]() == "q4:s:12",
        },
    ]


def get_hardened_120_suite() -> tuple[list[dict], list[dict]]:
    """Returns `(single_88, cross_32)` totaling 120 held-out executable unit tests!"""
    single_88 = _cf_single_tests() + _vf_single_tests() + _gl_single_tests() + _qf_single_tests()
    cross_32 = _cross_32_tests()
    assert len(single_88) == 88 and len(cross_32) == 32
    return single_88, cross_32


def audit_train_test_disjointness(practice_prompts: list[str], heldout_prompts: list[str]) -> tuple[int, float]:
    """Verify exact prompt uniqueness + compute max word-set Jaccard overlap between train and test."""
    def _toks(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_]+", s.lower()))
    p_set = {p.strip() for p in practice_prompts}
    exact_matches = sum(1 for h in heldout_prompts if h.strip() in p_set)
    p_toks = [_toks(p) for p in practice_prompts]
    max_j = 0.0
    for h in heldout_prompts:
        ht = _toks(h)
        for pt in p_toks:
            j = len(ht & pt) / max(1, len(ht | pt))
            if j > max_j:
                max_j = j
    return exact_matches, max_j
