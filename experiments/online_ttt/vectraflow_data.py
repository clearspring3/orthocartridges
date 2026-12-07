"""
Second 100% unseen Python library (`vectraflow`) + 20 disjoint practice tasks +
8 held-out `vectraflow` executable unit tests +
8 ZERO-SHOT CROSS-LIBRARY (`chronoforge` + `vectraflow`) composition executable unit tests!
"""

import sys
import textwrap
import types

VECTRAFLOW_SOURCE = textwrap.dedent('''
"""vectraflow v0.4 — Compact Signal Grid, Drift Window, and Ledger Micro-Library."""

class SignalGrid:
    """1D numeric signal buffer with fixed scaling `gain` and label `channel`."""
    def __init__(self, channel: str, gain: float = 2.0):
        self.channel = str(channel)
        self.gain = float(gain)
        self._pts: list[float] = []

    def push(self, val: float) -> "SignalGrid":
        """Append (val * gain) to the grid and return self for chaining."""
        self._pts.append(round(float(val) * self.gain, 4))
        return self

    def peak_band(self, min_val: float = 0.0) -> list[float]:
        """Return all stored scaled points >= min_val in insertion order."""
        return [p for p in self._pts if p >= float(min_val)]

    def energy_tag(self, delim: str = "@") -> str:
        """Return '<channel><delim><count><delim><rounded_int_sum>'."""
        total_int = int(round(sum(self._pts)))
        return f"{self.channel}{delim}{len(self._pts)}{delim}{total_int}"


def fold_grids(g1: SignalGrid, g2: SignalGrid, damp: float = 0.5) -> SignalGrid:
    """
    Combine two SignalGrid instances into a new SignalGrid with:
      - channel = f"{g1.channel}&{g2.channel}"
      - gain = 1.0
      - elementwise sum of overlapping points multiplied by `damp`
        (length = min(len(g1._pts), len(g2._pts)))
    """
    out = SignalGrid(channel=f"{g1.channel}&{g2.channel}", gain=1.0)
    n = min(len(g1._pts), len(g2._pts))
    for i in range(n):
        out.push((g1._pts[i] + g2._pts[i]) * float(damp))
    return out


def drift_deltas(values: list[float], step_bias: float = 1.0) -> list[float]:
    """
    For a list [v0, v1, ..., vn-1], return [(v_{i+1} - v_i) + step_bias] for i=0..n-2.
    Returns [] if len(values) < 2.
    """
    if len(values) < 2:
        return []
    return [round((float(values[i + 1]) - float(values[i])) + float(step_bias), 4) for i in range(len(values) - 1)]


class FlowLedger:
    """Windowed aggregator wrapping a SignalGrid."""
    def __init__(self, grid: SignalGrid):
        self.grid = grid
        self._cap: float = 1e18

    def set_ceiling(self, cap: float) -> "FlowLedger":
        """Keep only scaled points <= cap when summarizing; return self."""
        self._cap = float(cap)
        return self

    def summary_tuple(self, delim: str = "@") -> tuple[str, float]:
        """Return (energy_tag_of_capped_points, round(mean_of_capped_points, 2) or 0.0)."""
        kept = [p for p in self.grid._pts if p <= self._cap]
        sub = SignalGrid(channel=self.grid.channel, gain=1.0)
        for p in kept:
            sub.push(p)
        mean_val = round(sum(kept) / len(kept), 2) if kept else 0.0
        return (sub.energy_tag(delim=delim), mean_val)
''').strip()

SYSTEM_PROMPT_MULTI = (
    "You are a concise Python programmer. Always import the required library (`import chronoforge` "
    "and/or `import vectraflow`) and access everything via `<module>.<Name>` (e.g. `chronoforge.ForgeVault`, "
    "`vectraflow.SignalGrid`). Output ONLY valid Python code inside a ```python block. No thinking or explanation."
)

# 20 Disjoint practice tasks for `vectraflow` ONLY (ZERO mention of chronoforge!)
VECTRAFLOW_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(nums)` using `vectraflow`. Create a `SignalGrid` with `channel='ch1'` and `gain=2.0`, push every value in `nums`, and return `g.peak_band(min_val=5.0)`.",
        "check": lambda ns: ns["solve"]([1.0, 3.0, 4.0]) == [6.0, 8.0],
    },
    {
        "prompt": "Write a Python function `solve(name, nums)` using `vectraflow`. Create `SignalGrid(channel=name, gain=3.0)`, push every value in `nums`, and return `g.energy_tag(delim='@')`.",
        "check": lambda ns: ns["solve"]("sigA", [1.0, 2.0]) == "sigA@2@9",
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `vectraflow` that returns `vectraflow.drift_deltas(vals, step_bias=2.0)`.",
        "check": lambda ns: ns["solve"]([10.0, 13.0, 12.0]) == [5.0, 1.0] and ns["solve"]([5.0]) == [],
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('a', gain=2.0).push(2.0).push(4.0)` and `g2 = vectraflow.SignalGrid('b', gain=1.0).push(6.0).push(2.0)`. Call `vectraflow.fold_grids(g1, g2, damp=0.5)` and return `m.peak_band(0.0)`.",
        "check": lambda ns: ns["solve"]() == [5.0, 5.0],
    },
    {
        "prompt": "Write a Python function `solve(nums, cap)` using `vectraflow`. Create `SignalGrid('led', gain=2.0)`, push all `nums`, wrap in `vectraflow.FlowLedger(g)`, call `set_ceiling(cap=cap)`, and return `summary_tuple(delim=':')`.",
        "check": lambda ns: ns["solve"]([1.0, 3.0, 10.0], 8.0) == ("led:2:8", 4.0),
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Build `g1 = vectraflow.SignalGrid('x', gain=1.0).push(4.0).push(8.0)` and `g2 = vectraflow.SignalGrid('y', gain=2.0).push(3.0).push(1.0)`. Merge via `vectraflow.fold_grids(g1, g2, damp=0.5)` and return `(m.energy_tag(), m.peak_band(0.0))`.",
        "check": lambda ns: ns["solve"]() == ("x&y@2@10", [5.0, 5.0]),
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Compute `d = vectraflow.drift_deltas(vals, step_bias=1.0)`, push every item of `d` into `SignalGrid('dr', gain=1.0)`, and return `g.energy_tag(delim='/')`.",
        "check": lambda ns: ns["solve"]([2.0, 5.0, 9.0]) == "dr/2/9",
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Create `g1` (`'m1'`, gain=2.0) pushing `2.0, 6.0`; `g2` (`'m2'`, gain=2.0) pushing `1.0, 3.0`. Fold with `vectraflow.fold_grids(g1, g2, damp=0.5)`, wrap in `vectraflow.FlowLedger(m)`, call `set_ceiling(cap=5.0)`, and return `summary_tuple(delim='|')`.",
        "check": lambda ns: ns["solve"]() == ("m1&m2|1|3", 3.0),
    },
    {
        "prompt": "Write a Python function `solve(vals, lo)` using `vectraflow`. Create `SignalGrid('band', gain=4.0)`, push every value in `vals`, and return `g.peak_band(min_val=lo)`.",
        "check": lambda ns: ns["solve"]([1.0, 2.5, 0.5], 6.0) == [10.0],
    },
    {
        "prompt": "Write a Python function `solve(ch, x)` using `vectraflow`. Create `SignalGrid(channel=ch, gain=2.5)`, push `x`, and return `g.energy_tag(delim='#')`.",
        "check": lambda ns: ns["solve"]("s1", 4.0) == "s1#1#10",
    },
    {
        "prompt": "Write a Python function `solve(seq)` using `vectraflow` that returns the sum of `vectraflow.drift_deltas(seq, step_bias=0.5)`.",
        "check": lambda ns: ns["solve"]([1.0, 4.0, 6.0]) == 6.0,
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Create `SignalGrid('c', gain=3.0)`, push `1.0`, `2.0`, `3.0`, and return `g.energy_tag(delim='-')`.",
        "check": lambda ns: ns["solve"]() == "c-3-18",
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `vectraflow`. Build `g1 = vectraflow.SignalGrid(a, gain=1.0).push(6.0).push(2.0)` and `g2 = vectraflow.SignalGrid(b, gain=1.0).push(4.0).push(8.0)`. Fold with `vectraflow.fold_grids(g1, g2, damp=1.0)` and return `m.energy_tag()`.",
        "check": lambda ns: ns["solve"]("A", "B") == "A&B@2@20",
    },
    {
        "prompt": "Write a Python function `solve(nums)` using `vectraflow`. Create `SignalGrid('L', gain=1.0)`, push all `nums`, wrap in `FlowLedger`, call `set_ceiling(cap=10.0)`, and return `summary_tuple(delim='@')`.",
        "check": lambda ns: ns["solve"]([4.0, 6.0, 20.0]) == ("L@2@10", 5.0),
    },
    {
        "prompt": "Write a Python function `solve(nums)` using `vectraflow` that returns `vectraflow.drift_deltas(nums, step_bias=0.0)`.",
        "check": lambda ns: ns["solve"]([5.0, 8.0, 10.0]) == [3.0, 2.0] and ns["solve"]([]) == [],
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Create `g1` (`'P'`, gain=2.0) pushing `5.0, 1.0`, `g2` (`'Q'`, gain=2.0) pushing `3.0, 2.0`. Fold with `damp=0.5`, wrap in `FlowLedger`, call `set_ceiling(cap=5.0)`, and return `summary_tuple(delim='/')`.",
        "check": lambda ns: ns["solve"]() == ("P&Q/1/3", 3.0),
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Compute `d = vectraflow.drift_deltas(vals, step_bias=2.0)`, push each item of `d` into `SignalGrid('k', gain=2.0)`, and return `g.peak_band(min_val=5.0)`.",
        "check": lambda ns: ns["solve"]([1.0, 2.0, 5.0]) == [6.0, 10.0],
    },
    {
        "prompt": "Write a Python function `solve(nums)` using `vectraflow`. Push all `nums` into `SignalGrid('empty_cap', gain=2.0)`, wrap in `FlowLedger`, call `set_ceiling(cap=1.0)`, and return `summary_tuple()`.",
        "check": lambda ns: ns["solve"]([5.0, 6.0]) == ("empty_cap@0@0", 0.0),
    },
    {
        "prompt": "Write a Python function `solve()` using `vectraflow`. Create `g1 = vectraflow.SignalGrid('u', gain=1.0).push(2.0).push(4.0).push(6.0)` and `g2 = vectraflow.SignalGrid('v', gain=1.0).push(8.0).push(6.0)`. Call `vectraflow.fold_grids(g1, g2, damp=0.5)` and return `m.energy_tag(delim=':')`.",
        "check": lambda ns: ns["solve"]() == "u&v:2:10",
    },
    {
        "prompt": "Write a Python function `solve(ch, vals)` using `vectraflow`. Push all `vals` into `SignalGrid(ch, gain=1.5)`, wrap in `FlowLedger`, call `set_ceiling(cap=10.0)`, and return `summary_tuple(delim='-')`.",
        "check": lambda ns: ns["solve"]("rf", [2.0, 4.0, 10.0]) == ("rf-2-9", 4.5),
    },
]

# 8 HELD-OUT `vectraflow` UNIT TESTS (ZERO DOCS IN PROMPT!)
VECTRAFLOW_HELD_OUT = [
    {
        "id": "V1_grid_peak_band",
        "prompt": "Write a Python function `solve(values)` using `vectraflow`. Create a `SignalGrid` with `channel='radar'` and `gain=3.0`, push every number in `values`, and return `g.peak_band(min_val=9.0)`.",
        "verify": lambda ns: ns["solve"]([1.0, 3.0, 4.0, 2.0]) == [9.0, 12.0],
    },
    {
        "id": "V2_energy_tag_custom_delim",
        "prompt": "Write a Python function `solve(ch, values)` using `vectraflow`. Create `SignalGrid(channel=ch)` with default `gain`, push every item in `values`, and return its `energy_tag` using delimiter `'/'`.",
        "verify": lambda ns: ns["solve"]("beta", [2.0, 3.5, 1.5]) == "beta/3/14",
    },
    {
        "id": "V3_fold_grids_tuple",
        "prompt": "Write a Python function `solve()` using `vectraflow`. Create `g1` (`channel='N'`, `gain=2.0`) pushing `3.0, 5.0` and `g2` (`channel='S'`, `gain=1.0`) pushing `4.0, 2.0`. Call `fold_grids(g1, g2, damp=0.5)` and return `(merged.energy_tag(), merged.peak_band(0.0))`.",
        "verify": lambda ns: ns["solve"]() == ("N&S@2@11", [5.0, 6.0]),
    },
    {
        "id": "V4_drift_deltas_sum",
        "prompt": "Write a Python function `solve(seq)` using `vectraflow` that returns the sum of `drift_deltas(seq, step_bias=1.5)`.",
        "verify": lambda ns: ns["solve"]([2.0, 5.0, 4.0, 8.0]) == 10.5 and ns["solve"]([9.0]) == 0,
    },
    {
        "id": "V5_ledger_ceiling_summary",
        "prompt": "Write a Python function `solve(vals, limit)` using `vectraflow`. Create `SignalGrid('core', gain=2.0)`, push all `vals`, wrap in `FlowLedger`, call `set_ceiling(cap=limit)`, and return `summary_tuple(delim='@')`.",
        "verify": lambda ns: ns["solve"]([2.0, 4.0, 9.0], 10.0) == ("core@2@12", 6.0),
    },
    {
        "id": "V6_drift_into_grid",
        "prompt": "Write a Python function `solve()` using `vectraflow`. Compute `d = drift_deltas([1.0, 4.0, 6.0, 10.0], step_bias=1.0)`. Push all items of `d` into `SignalGrid('dgrid', gain=1.0)` and return `g.energy_tag()`.",
        "verify": lambda ns: ns["solve"]() == "dgrid@3@12",  # [4, 3, 5] -> sum 12
    },
    {
        "id": "V7_fold_then_ledger",
        "prompt": "Write a Python function `solve()` using `vectraflow`. Build `g1` (`'E'`, gain=2.0) pushing `2.0, 8.0` and `g2` (`'W'`, gain=2.0) pushing `1.0, 4.0`. Fold with `fold_grids(g1, g2, damp=0.5)`, wrap in `FlowLedger`, call `set_ceiling(cap=6.0)`, and return `summary_tuple(delim='-')`.",
        "verify": lambda ns: ns["solve"]() == ("E&W-1-3", 3.0),  # [3.0, 12.0] -> kept [3.0]
    },
    {
        "id": "V8_ledger_empty_edge",
        "prompt": "Write a Python function `solve(vals)` using `vectraflow`. Push all `vals` into `SignalGrid('zero', gain=3.0)`, wrap in `FlowLedger`, call `set_ceiling(cap=2.0)`, and return `summary_tuple(delim=':')`.",
        "verify": lambda ns: ns["solve"]([2.0, 5.0]) == ("zero:0:0", 0.0) and ns["solve"]([0.5, 2.0]) == ("zero:1:2", 1.5),
    },
]

# ======================================================================================
# 8 ZERO-SHOT CROSS-LIBRARY COMPOSITION TESTS (`chronoforge` + `vectraflow` TOGETHER!)
# NEITHER cartridge EVER saw the other library during training!
# ======================================================================================
CROSS_LIBRARY_TESTS = [
    {
        "id": "X1_pulse_to_signal_grid",
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Generate `seq = chronoforge.pulse_series(seed_val=2, hops=3, mod_ring=20)`. Push every number in `seq` into `vectraflow.SignalGrid('p2g', gain=1.0)` and return `g.energy_tag()`.",
        "verify": lambda ns: ns["solve"]() == "p2g@3@11",  # [2, 7, 2] -> sum 11
    },
    {
        "id": "X2_drift_to_forge_vault",
        "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `chronoforge`. Compute `d = vectraflow.drift_deltas([2.0, 5.0, 9.0], step_bias=1.0)`. Create `chronoforge.ForgeVault('d2v', stride=2)`, inscribe `('s0', d[0])` and `('s1', d[1])`, and return `v.checksum_sig()`.",
        "verify": lambda ns: ns["solve"]() == "d2v::s0|s1::18",  # d=[4,5] -> scaled [8,10] -> sum 18
    },
    {
        "id": "X3_vault_coalesce_to_ledger",
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Create `chronoforge.ForgeVault('cv', stride=2)` inscribing `('a', 2.0)`, `('b', 5.0)`, `('c', 1.0)`. Get `vals = v.coalesce(floor_cap=0.0).values()`. Push every value in `vals` into `vectraflow.SignalGrid('v2l', gain=1.0)`, wrap in `vectraflow.FlowLedger`, call `set_ceiling(cap=5.0)`, and return `summary_tuple()`.",
        "verify": lambda ns: ns["solve"]() == ("v2l@2@6", 3.0),  # {a:4, b:10, c:2} -> <=5 gives [4,2] -> mean 3.0
    },
    {
        "id": "X4_grid_peak_to_pipeline",
        "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `chronoforge`. Create `vectraflow.SignalGrid('sg', gain=2.0)` pushing `1.0`, `4.0`, `6.0`. Get `peaks = g.peak_band(min_val=5.0)`. Create `chronoforge.ForgeVault('g2p', stride=1)` inscribing `('p0', peaks[0])` and `('p1', peaks[1])`, wrap in `chronoforge.ChronoPipeline`, call `attach_filter(min_w=10.0)`, and return `emit_manifest(sep=':')`.",
        "verify": lambda ns: ns["solve"]() == ("g2p:p1:12", 1),  # peaks=[8.0, 12.0] -> kept p1=12.0
    },
    {
        "id": "X5_dual_tags_tuple",
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Create `v = chronoforge.ForgeVault('V', stride=3).inscribe('k', 2.0)` and `g = vectraflow.SignalGrid('G', gain=2.0).push(3.0).push(2.0)`. Return `(v.checksum_sig(sep='/'), g.energy_tag(delim='/'))`.",
        "verify": lambda ns: ns["solve"]() == ("V/k/6", "G/2/10"),
    },
    {
        "id": "X6_fold_and_warp_counts",
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Merge `v1 = chronoforge.ForgeVault('A', stride=1).inscribe('x', 4.0)` and `v2 = chronoforge.ForgeVault('B', stride=1).inscribe('y', 6.0)` via `chronoforge.warp_merge(v1, v2, bias_shift=0.0)`. Fold `g1 = vectraflow.SignalGrid('C', gain=1.0).push(2.0)` and `g2 = vectraflow.SignalGrid('D', gain=1.0).push(4.0)` via `vectraflow.fold_grids(g1, g2, damp=0.5)`. Return `(vm.checksum_sig(), gm.energy_tag())`.",
        "verify": lambda ns: ns["solve"]() == ("A+B::x|y::10", "C&D@1@3"),
    },
    {
        "id": "X7_pulse_drift_pipeline",
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `vectraflow`. Compute `seq = chronoforge.pulse_series(seed_val=1, hops=3, mod_ring=50)` and `d = vectraflow.drift_deltas(seq, step_bias=0.0)`. Create `chronoforge.ForgeVault('pd', stride=1)` inscribing `('d0', d[0])` and `('d1', d[1])`. Return `v.coalesce(floor_cap=-100.0)`.",
        "verify": lambda ns: ns["solve"]() == {"d0": 19.0, "d1": -17.0},  # seq=[1, 20, 3] -> d=[19.0, -17.0]
    },
    {
        "id": "X8_end_to_end_ledger_manifest",
        "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `chronoforge`. Create `g = vectraflow.SignalGrid('s', gain=2.0).push(2.0).push(5.0)` and get `tag, avg = vectraflow.FlowLedger(g).set_ceiling(cap=20.0).summary_tuple()`. Create `v = chronoforge.ForgeVault('m', stride=2).inscribe('avg', avg)` and return `(tag, v.checksum_sig())`.",
        "verify": lambda ns: ns["solve"]() == ("s@2@14", "m::avg::14"),  # pts=[4,10], avg=7.0 -> vault 14
    },
]


def load_vectraflow_module():
    mod = types.ModuleType("vectraflow")
    exec(VECTRAFLOW_SOURCE, mod.__dict__)
    sys.modules["vectraflow"] = mod
    return mod
