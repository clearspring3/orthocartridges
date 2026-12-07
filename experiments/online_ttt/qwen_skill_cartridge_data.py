"""Shared unseen `chronoforge` library, disjoint practice tasks, and 10 held-out executable unit tests."""

import re
import sys
import textwrap
import types

SYSTEM_PROMPT = (
    "You are a concise Python programmer. Always start with `import chronoforge` and access "
    "everything via `chronoforge.<Name>` (e.g. `chronoforge.ForgeVault`). "
    "Output ONLY valid Python code inside a ```python block. No thinking or explanation."
)

CHRONOFORGE_SOURCE = textwrap.dedent('''
"""chronoforge v0.9 — Deterministic Vault, Pulse, and Pipeline Micro-Library."""

class ForgeVault:
    """Stores tagged numeric weights scaled by `stride`, keyed by `salt_key`."""
    def __init__(self, salt_key: str, stride: int = 3):
        self.salt_key = str(salt_key)
        self.stride = int(stride)
        self._records: list[tuple[str, float]] = []

    def inscribe(self, tag: str, weight: float) -> "ForgeVault":
        """Append (tag, weight * stride) and return self for chaining."""
        self._records.append((str(tag), float(weight) * self.stride))
        return self

    def coalesce(self, floor_cap: float = 0.0) -> dict[str, float]:
        """Sum scaled weights per tag, keeping only tags with total >= floor_cap."""
        totals: dict[str, float] = {}
        for tag, val in self._records:
            totals[tag] = totals.get(tag, 0.0) + val
        return {k: round(v, 4) for k, v in totals.items() if v >= floor_cap}

    def checksum_sig(self, sep: str = "::") -> str:
        """Return '<salt_key><sep><sorted_tags_joined_by_|><sep><rounded_int_sum>'."""
        merged = self.coalesce(floor_cap=-1e18)
        tags_str = "|".join(sorted(merged.keys()))
        total_int = int(round(sum(merged.values())))
        return f"{self.salt_key}{sep}{tags_str}{sep}{total_int}"


def warp_merge(v1: ForgeVault, v2: ForgeVault, bias_shift: float = 1.5) -> ForgeVault:
    """
    Merge two ForgeVault instances into a new ForgeVault with:
      - salt_key = f"{v1.salt_key}+{v2.salt_key}"
      - stride = 1
      - every tag present in either vault inscribed with (sum_of_totals + bias_shift)
    """
    out = ForgeVault(salt_key=f"{v1.salt_key}+{v2.salt_key}", stride=1)
    m1 = v1.coalesce(floor_cap=-1e18)
    m2 = v2.coalesce(floor_cap=-1e18)
    for tag in sorted(set(m1.keys()) | set(m2.keys())):
        out.inscribe(tag, m1.get(tag, 0.0) + m2.get(tag, 0.0) + float(bias_shift))
    return out


def pulse_series(seed_val: int, hops: int, mod_ring: int = 97) -> list[int]:
    """
    Return a list of length `hops` starting at `seed_val % mod_ring`,
    where each next element is (prev * 7 + 13) % mod_ring.
    """
    if hops <= 0:
        return []
    cur = int(seed_val) % int(mod_ring)
    res = [cur]
    for _ in range(hops - 1):
        cur = (cur * 7 + 13) % int(mod_ring)
        res.append(cur)
    return res


class ChronoPipeline:
    """Filtering and manifest emission wrapper around a ForgeVault."""
    def __init__(self, vault: ForgeVault):
        self.vault = vault
        self._min_w: float = 0.0

    def attach_filter(self, min_w: float) -> "ChronoPipeline":
        """Set minimum coalesced weight threshold and return self."""
        self._min_w = float(min_w)
        return self

    def emit_manifest(self, sep: str = "::") -> tuple[str, int]:
        """Return (checksum_sig_of_kept_tags, count_of_kept_tags)."""
        kept = self.vault.coalesce(floor_cap=self._min_w)
        sub = ForgeVault(salt_key=self.vault.salt_key, stride=1)
        for k, v in kept.items():
            sub.inscribe(k, v)
        return (sub.checksum_sig(sep=sep), len(kept))
''').strip()

# 20 Disjoint practice tasks covering every API surface & edge case (ZERO overlap with HELD_OUT_TESTS!)
PRACTICE_TASKS = [
    {
        "prompt": "Write a Python function `solve(pairs)` using `chronoforge` that creates a ForgeVault with `salt_key='p1'` and `stride=2`, inscribes each `(tag, w)` in `pairs`, and returns `v.coalesce(floor_cap=7.0)`.",
        "check": lambda ns: ns["solve"]([("a", 3.0), ("b", 5.0)]) == {"b": 10.0},
    },
    {
        "prompt": "Write a Python function `solve(s, k)` using `chronoforge` that returns `chronoforge.pulse_series(seed_val=s, hops=k, mod_ring=50)`.",
        "check": lambda ns: ns["solve"](2, 3) == [2, 27, 2] and ns["solve"](5, 0) == [],
    },
    {
        "prompt": "Write a Python function `solve(name, pairs)` using `chronoforge` that creates `ForgeVault(salt_key=name)` with default stride, inscribes each `(t, w)` in `pairs`, and returns `v.checksum_sig(sep='::')`.",
        "check": lambda ns: ns["solve"]("s0", [("m", 2.0), ("n", 1.0)]) == "s0::m|n::9",
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge` that merges `ForgeVault('u', stride=1).inscribe('t', 2.0)` and `ForgeVault('v', stride=1).inscribe('t', 3.0)` via `chronoforge.warp_merge` with `bias_shift=1.0`, and returns `m.coalesce()`.",
        "check": lambda ns: ns["solve"]() == {"t": 6.0},
    },
    {
        "prompt": "Write a Python function `solve(items, min_val)` using `chronoforge` that creates `ForgeVault('z', stride=5)`, inscribes all `(k, w)` in `items`, wraps it in `chronoforge.ChronoPipeline(v)`, calls `.attach_filter(min_w=min_val)`, and returns `.emit_manifest(sep=':')`.",
        "check": lambda ns: ns["solve"]([("k", 2.0), ("j", 1.0)], 8.0) == ("z:k:10", 1),
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge` that creates two vaults `v1 = chronoforge.ForgeVault('x', stride=2).inscribe('p', 4.0)` and `v2 = chronoforge.ForgeVault('y', stride=2).inscribe('q', 3.0)`, merges them via `chronoforge.warp_merge(v1, v2, bias_shift=0.5)`, and returns `(m.checksum_sig(), m.coalesce())`.",
        "check": lambda ns: ns["solve"]() == ("x+y::p|q::15", {"p": 8.5, "q": 6.5}),
    },
    {
        "prompt": "Write a Python function `solve(seed)` using `chronoforge` that generates `seq = chronoforge.pulse_series(seed_val=seed, hops=3, mod_ring=97)`, builds `ForgeVault('ps', stride=1)` inscribing `('v0', seq[0])` and `('v1', seq[1])`, and returns `v.checksum_sig(sep='/')`.",
        "check": lambda ns: ns["solve"](2) == "ps/v0|v1/29",
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge` that builds `v1 = chronoforge.ForgeVault('m1', stride=2).inscribe('a', 3.0)`, `v2 = chronoforge.ForgeVault('m2', stride=2).inscribe('b', 1.0)`, merges with `chronoforge.warp_merge(v1, v2, bias_shift=1.0)`, wraps in `chronoforge.ChronoPipeline(m).attach_filter(min_w=5.0)`, and returns `emit_manifest(sep='|')`.",
        "check": lambda ns: ns["solve"]() == ("m1+m2|a|7", 1),
    },
    {
        "prompt": "Write a Python function `solve(entries)` using `chronoforge`. Create a `ForgeVault` with `salt_key='box'` and `stride=3`, inscribe each `(k, v)` in `entries`, and return `v.coalesce(floor_cap=9.0)`.",
        "check": lambda ns: ns["solve"]([("r", 2.0), ("r", 2.0), ("s", 1.0)]) == {"r": 12.0},
    },
    {
        "prompt": "Write a Python function `solve(tag, w)` using `chronoforge`. Create `ForgeVault(salt_key='one', stride=2)`, inscribe `(tag, w)`, and return its `checksum_sig` with separator `'-'`.",
        "check": lambda ns: ns["solve"]("gold", 4.5) == "one-gold-9",
    },
    {
        "prompt": "Write a Python function `solve(n)` using `chronoforge` that returns `chronoforge.pulse_series(seed_val=7, hops=n, mod_ring=73)`.",
        "check": lambda ns: ns["solve"](0) == [] and ns["solve"](3) == [7, 62, 9],
    },
    {
        "prompt": "Write a Python function `solve(seed, k)` using `chronoforge` that returns the sum of `chronoforge.pulse_series(seed_val=seed, hops=k, mod_ring=61)`.",
        "check": lambda ns: ns["solve"](4, 3) == (4 + 41 + 56),
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge`. Build `v1` (`salt_key='K1'`, `stride=3`) inscribing `('d', 2.0)` and `('e', 1.0)`, and `v2` (`salt_key='K2'`, `stride=2`) inscribing `('e', 4.0)`. Merge with `warp_merge(v1, v2, bias_shift=1.5)` and return `merged.checksum_sig()`.",
        "check": lambda ns: ns["solve"]() == "K1+K2::d|e::20",
    },
    {
        "prompt": "Write a Python function `solve(rows, cutoff)` using `chronoforge`. Build `ForgeVault('p_run', stride=4)`, inscribe each `(tag, w)` from `rows`, pass to `ChronoPipeline`, call `attach_filter(min_w=cutoff)`, and return `emit_manifest(sep='::')`.",
        "check": lambda ns: ns["solve"]([("u", 1.0), ("v", 3.0)], 8.0) == ("p_run::v::12", 1),
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge`. Create `ForgeVault('chain', stride=2)`, inscribe `'k'` with `3.0`, `'k'` with `4.0`, and `'m'` with `1.0`. Return `v.coalesce(floor_cap=5.0)`.",
        "check": lambda ns: ns["solve"]() == {"k": 14.0},
    },
    {
        "prompt": "Write a Python function `solve(a_key, b_key)` using `chronoforge`. Create v1 (`a_key`, stride=2) with `('q', 5.0)`, v2 (`b_key`, stride=3) with `('q', 1.0)` and `('r', 2.0)`. Merge with `warp_merge(v1, v2, bias_shift=0.0)`, wrap in `ChronoPipeline`, attach filter `min_w=10.0`, and return `emit_manifest(sep='/')`.",
        "check": lambda ns: ns["solve"]("X", "Y") == ("X+Y/q/13", 1),
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge`. Generate `s = pulse_series(seed_val=3, hops=2, mod_ring=97)`. Create `ForgeVault('pv', stride=1)`, inscribe `('a', s[0])` and `('b', s[1])`, and return `v.checksum_sig()`.",
        "check": lambda ns: ns["solve"]() == "pv::a|b::37",
    },
    {
        "prompt": "Write a Python function `solve(key, pairs)` using `chronoforge`. Create `ForgeVault(salt_key=key, stride=1)`, inscribe all `(tag, w)` in `pairs`, and return `v.checksum_sig(sep='|')`.",
        "check": lambda ns: ns["solve"]("sig", [("b", 4.0), ("a", 6.0)]) == "sig|a|b|10",
    },
    {
        "prompt": "Write a Python function `solve()` using `chronoforge`. Create v1 (`'T1'`, stride=1) with `('n', 5.0)` and v2 (`'T2'`, stride=2) with `('n', 2.0)`. Merge with `warp_merge(v1, v2, bias_shift=2.0)` and return `(merged.checksum_sig(sep=':'), merged.coalesce())`.",
        "check": lambda ns: ns["solve"]() == ("T1+T2:n:11", {"n": 11.0}),
    },
    {
        "prompt": "Write a Python function `solve(data)` using `chronoforge`. Create `ForgeVault('fin', stride=2)`, inscribe all `(k, w)` in `data`, wrap in `ChronoPipeline`, attach filter `min_w=6.0`, and return `emit_manifest(sep='-')`.",
        "check": lambda ns: ns["solve"]([("p", 1.0), ("q", 4.0)]) == ("fin-q-8", 1),
    },
]

# 10 COMPLETELY HELD-OUT EXECUTABLE UNIT TESTS (ZERO DOCS IN PROMPT!)
HELD_OUT_TESTS = [
    {
        "id": "T1_vault_coalesce_basic",
        "prompt": "Write a Python function `solve(items)` using the `chronoforge` library. Create a `ForgeVault` with `salt_key='vaultA'` and `stride=4`, inscribe every `(tag, weight)` pair in `items`, and return the coalesced dict keeping only tags with total >= 12.0.",
        "verify": lambda ns: ns["solve"]([("oak", 2.0), ("pine", 3.5), ("oak", 1.5)]) == {"oak": 14.0, "pine": 14.0}
        and ns["solve"]([("tiny", 1.0), ("big", 4.0)]) == {"big": 16.0},
    },
    {
        "id": "T2_checksum_sig_custom_sep",
        "prompt": "Write a Python function `solve(salt, pairs)` using `chronoforge`. Create a `ForgeVault` with `salt_key=salt` and default `stride`, inscribe all `(tag, w)` in `pairs`, and return its `checksum_sig` using separator `'/'`.",
        "verify": lambda ns: ns["solve"]("nebula", [("z", 2.0), ("a", 3.0)]) == "nebula/a|z/15",
    },
    {
        "id": "T3_warp_merge_signature",
        "prompt": "Write a Python function `solve()` using `chronoforge`. Build vault1 (`salt_key='L'`, `stride=2`) inscribing `('cpu', 5.0)` and vault2 (`salt_key='R'`, `stride=3`) inscribing `('gpu', 4.0)` and `('cpu', 1.0)`. Merge them with `warp_merge` using `bias_shift=2.0`, and return `(merged.checksum_sig(), merged.coalesce())`.",
        "verify": lambda ns: ns["solve"]() == ("L+R::cpu|gpu::29", {"cpu": 15.0, "gpu": 14.0}),
    },
    {
        "id": "T4_pulse_series_ring",
        "prompt": "Write a Python function `solve(seed, n)` using `chronoforge` that returns the sum of `pulse_series` with `seed_val=seed`, `hops=n`, and `mod_ring=89`.",
        "verify": lambda ns: ns["solve"](10, 5) == sum([10, 83, 60, 77, 18]) and ns["solve"](3, 1) == 3,
    },
    {
        "id": "T5_pipeline_manifest_filter",
        "prompt": "Write a Python function `solve(records, threshold)` using `chronoforge`. Create `ForgeVault(salt_key='pipeX', stride=2)`, inscribe all `(tag, w)` from `records`, wrap it in `ChronoPipeline`, attach filter `min_w=threshold`, and return `emit_manifest(sep='::')`.",
        "verify": lambda ns: ns["solve"]([("a", 2.0), ("b", 6.0), ("c", 5.0)], 10.0) == ("pipeX::b|c::22", 2),
    },
    {
        "id": "T6_pulse_into_vault",
        "prompt": "Write a Python function `solve()` using `chronoforge`. Generate `seq = pulse_series(seed_val=1, hops=3, mod_ring=97)`. Create `ForgeVault('seqV', stride=1)` and inscribe `('t0', seq[0])`, `('t1', seq[1])`, `('t2', seq[2])`. Return `v.checksum_sig()`.",
        "verify": lambda ns: ns["solve"]() == "seqV::t0|t1|t2::77",
    },
    {
        "id": "T7_merge_then_pipeline",
        "prompt": "Write a Python function `solve()` using `chronoforge`. Create v1 (`'A'`, stride=2) with `('x', 3.0)` and `('y', 1.0)`; v2 (`'B'`, stride=2) with `('y', 4.0)`. Call `warp_merge(v1, v2, bias_shift=0.5)`, pass the merged vault to `ChronoPipeline`, attach filter `min_w=8.0`, and return `emit_manifest(sep='-')`.",
        "verify": lambda ns: ns["solve"]() == ("A+B-y-10", 1),
    },
    {
        "id": "T8_chained_inscribe_dup_tags",
        "prompt": "Write a Python function `solve()` using `chronoforge`. Create `ForgeVault('dup', stride=5)`, inscribe `'alpha'` with `1.0`, `'alpha'` with `2.0`, and `'beta'` with `0.5`. Return `v.coalesce(floor_cap=5.0)`.",
        "verify": lambda ns: ns["solve"]() == {"alpha": 15.0},
    },
    {
        "id": "T9_zero_hops_edge_case",
        "prompt": "Write a Python function `solve(h)` using `chronoforge` that returns `pulse_series(seed_val=42, hops=h, mod_ring=97)`.",
        "verify": lambda ns: ns["solve"](0) == [] and ns["solve"](2) == [42, 16],
    },
    {
        "id": "T10_full_composition",
        "prompt": "Write a Python function `solve(key1, key2)` using `chronoforge`. Create v1 (`key1`, stride=3) inscribing `('k', 2.0)`, v2 (`key2`, stride=2) inscribing `('k', 5.0)` and `('m', 1.0)`. Merge with `warp_merge(v1, v2, bias_shift=1.0)`. Wrap in `ChronoPipeline`, attach filter `min_w=10.0`, and return `emit_manifest(sep='|')`.",
        "verify": lambda ns: ns["solve"]("P", "Q") == ("P+Q|k|17", 1),
    },
]


def load_chronoforge_module():
    mod = types.ModuleType("chronoforge")
    exec(CHRONOFORGE_SOURCE, mod.__dict__)
    sys.modules["chronoforge"] = mod
    return mod


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[0].strip()
    m = re.search(r"((?:import chronoforge.*\n)?def solve.*)", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_test_code(code: str, verify_fn) -> tuple[bool, str]:
    ns: dict = {"chronoforge": sys.modules["chronoforge"]}
    try:
        exec(code, ns)
        if "solve" not in ns:
            return False, "missing solve()"
        ok = bool(verify_fn(ns))
        return ok, "PASS" if ok else "assertion_false"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:80]}"
