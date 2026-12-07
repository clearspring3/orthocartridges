"""
KNOCKOUT 1 DATA: Two additional 100% unseen, mathematically disjoint Python micro-libraries
(`glyphloom` and `quantaflux`) to scale our Compositional Skill Cartridge benchmark from
N = 2 -> N = 4 simultaneous cartridges (1 -> 2 -> 3 -> 4 scaling law!):

  - Library 1: `chronoforge` (already in `qwen_skill_cartridge_data.py`: 20 practice, 10 held-out)
  - Library 2: `vectraflow`  (already in `vectraflow_data.py`:           20 practice,  8 held-out)
  - Library 3: `glyphloom`   (HERE: 16 practice, 8 held-out)
  - Library 4: `quantaflux`  (HERE: 16 practice, 8 held-out)
  - Plus 8 NEW Multi-Library Zero-Shot Cross-Composition Tests (including 2-way, 3-way, and 4-way!)

Total Held-Out Evaluation Suite across N=4 libraries:
  10 (CF) + 8 (VF) + 8 (GL) + 8 (QF) + 8 (CF+VF Cross) + 8 (4-Lib Cross) = 50 Executable Unit Tests!
"""

import sys
import textwrap
import types

# ======================================================================================
# LIBRARY 3: `glyphloom` — Compact Glyph Tape, Braider, and Cipher Micro-Library
# ======================================================================================
GLYPHLOOM_SOURCE = textwrap.dedent('''
"""glyphloom v0.2 — Compact Glyph Tape, Braider, and Shift Cipher Micro-Library."""

class LoomTape:
    """Counts repeated glyph symbols scaled by integer `repeat` under label `prefix`."""
    def __init__(self, prefix: str, repeat: int = 2):
        self.prefix = str(prefix)
        self.repeat = int(repeat)
        self._counts: dict[str, int] = {}

    def weave(self, sym: str, count: int) -> "LoomTape":
        """Add (int(count) * repeat) occurrences of `sym` and return self."""
        key = str(sym)
        self._counts[key] = self._counts.get(key, 0) + int(count) * self.repeat
        return self

    def slice_counts(self, min_n: int = 1) -> dict[str, int]:
        """Return {sym: total} for all symbols with total >= min_n."""
        return {k: v for k, v in self._counts.items() if v >= int(min_n)}

    def ribbon_code(self, glue: str = "-") -> str:
        """Return '<prefix><glue><sorted_syms_joined_by_glue><glue><sum_counts>'."""
        keys = sorted(self._counts.keys())
        total = sum(self._counts.values())
        return glue.join([self.prefix] + keys + [str(total)])


def braid_tapes(t1: LoomTape, t2: LoomTape, pad: int = 1) -> LoomTape:
    """
    Merge two LoomTape instances into a new LoomTape with:
      - prefix = f"{t1.prefix}_{t2.prefix}"
      - repeat = 1
      - every symbol present in either tape woven with (sum_of_counts + int(pad))
    """
    out = LoomTape(prefix=f"{t1.prefix}_{t2.prefix}", repeat=1)
    keys = sorted(set(t1._counts.keys()) | set(t2._counts.keys()))
    for k in keys:
        out.weave(k, t1._counts.get(k, 0) + t2._counts.get(k, 0) + int(pad))
    return out


def shift_cipher(text: str, step: int, mod: int = 26) -> str:
    """
    Shift lowercase ASCII letters 'a'..'z' forward by `step` modulo `mod`
    (within the first `mod` letters of the alphabet; non-lowercase chars kept unchanged).
    """
    out = []
    m = int(mod)
    for ch in str(text):
        if "a" <= ch <= "z":
            idx = (ord(ch) - ord("a") + int(step)) % m
            out.append(chr(ord("a") + idx))
        else:
            out.append(ch)
    return "".join(out)


class LoomFrame:
    """Filtered manifest wrapper around a LoomTape."""
    def __init__(self, tape: LoomTape):
        self.tape = tape
        self._min_n: int = 0

    def drop_below(self, min_n: int) -> "LoomFrame":
        """Filter out symbols with total < min_n when emitting banner; return self."""
        self._min_n = int(min_n)
        return self

    def banner_tuple(self, glue: str = "-") -> tuple[str, int]:
        """Return (ribbon_code_of_kept_symbols, number_of_kept_symbols)."""
        kept = self.tape.slice_counts(min_n=self._min_n)
        sub = LoomTape(prefix=self.tape.prefix, repeat=1)
        for k, v in kept.items():
            sub.weave(k, v)
        return (sub.ribbon_code(glue=glue), len(kept))
''').strip()

# ======================================================================================
# LIBRARY 4: `quantaflux` — Compact Tank Accumulator, Decay Curve, and Audit Micro-Library
# ======================================================================================
QUANTAFLUX_SOURCE = textwrap.dedent('''
"""quantaflux v0.3 — Compact Tank Accumulator, Decay Hops, and Audit Micro-Library."""

class FluxTank:
    """Accumulates keyed numeric volumes scaled by `factor` under unit label `unit`."""
    def __init__(self, unit: str, factor: float = 0.5):
        self.unit = str(unit)
        self.factor = float(factor)
        self._vols: dict[str, float] = {}

    def pour(self, key: str, amt: float) -> "FluxTank":
        """Add round(float(amt) * factor, 4) to `key` and return self."""
        k = str(key)
        self._vols[k] = round(self._vols.get(k, 0.0) + float(amt) * self.factor, 4)
        return self

    def above_mark(self, cutoff: float = 0.0) -> list[tuple[str, float]]:
        """Return sorted list of (key, vol) pairs where vol >= cutoff."""
        return sorted([(k, v) for k, v in self._vols.items() if v >= float(cutoff)])

    def gauge_str(self, sep: str = ":") -> str:
        """Return '<unit><sep><num_keys><sep><round(sum_vols, 1)>'."""
        tot = round(sum(self._vols.values()), 1)
        return f"{self.unit}{sep}{len(self._vols)}{sep}{tot}"


def blend_tanks(a: FluxTank, b: FluxTank, offset: float = 2.0) -> FluxTank:
    """
    Combine two FluxTank instances into a new FluxTank with:
      - unit = f"{a.unit}/{b.unit}"
      - factor = 1.0
      - every key present in either tank poured with (vol_a + vol_b + float(offset))
    """
    out = FluxTank(unit=f"{a.unit}/{b.unit}", factor=1.0)
    keys = sorted(set(a._vols.keys()) | set(b._vols.keys()))
    for k in keys:
        out.pour(k, a._vols.get(k, 0.0) + b._vols.get(k, 0.0) + float(offset))
    return out


def decay_hops(start: float, steps: int, ratio: float = 0.5) -> list[float]:
    """
    Return a list of length `steps` starting at round(start, 2) where
    x_{i+1} = round(x_i * ratio, 2). Returns [] if steps <= 0.
    """
    if int(steps) <= 0:
        return []
    seq = [round(float(start), 2)]
    for _ in range(int(steps) - 1):
        seq.append(round(seq[-1] * float(ratio), 2))
    return seq


class FluxAudit:
    """Floor-filtered audit wrapper around a FluxTank."""
    def __init__(self, tank: FluxTank):
        self.tank = tank
        self._floor: float = -1e18

    def set_floor(self, low: float) -> "FluxAudit":
        """Keep only entries with volume >= low when auditing; return self."""
        self._floor = float(low)
        return self

    def audit_pair(self, sep: str = ":") -> tuple[str, float]:
        """Return (gauge_str_of_kept_entries, round(max_kept_vol, 2) or 0.0)."""
        kept = self.tank.above_mark(cutoff=self._floor)
        sub = FluxTank(unit=self.tank.unit, factor=1.0)
        for k, v in kept:
            sub.pour(k, v)
        mx = round(max((v for _, v in kept), default=0.0), 2)
        return (sub.gauge_str(sep=sep), mx)
''').strip()

SYSTEM_PROMPT_4LIB = (
    "You are a concise Python programmer. Always import the required library/libraries "
    "(`chronoforge`, `vectraflow`, `glyphloom`, and/or `quantaflux`) and access everything via `<module>.<Name>` "
    "(e.g. `chronoforge.ForgeVault`, `vectraflow.SignalGrid`, `glyphloom.LoomTape`, `quantaflux.FluxTank`). "
    "Output ONLY valid Python code inside a ```python block. No thinking or explanation."
)


def load_glyphloom_module() -> types.ModuleType:
    mod = types.ModuleType("glyphloom")
    exec(GLYPHLOOM_SOURCE, mod.__dict__)
    sys.modules["glyphloom"] = mod
    return mod


def load_quantaflux_module() -> types.ModuleType:
    mod = types.ModuleType("quantaflux")
    exec(QUANTAFLUX_SOURCE, mod.__dict__)
    sys.modules["quantaflux"] = mod
    return mod


# ======================================================================================
# 16 DISJOINT PRACTICE TASKS FOR `glyphloom`
# ======================================================================================
GLYPHLOOM_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `LoomTape(prefix='p1', repeat=2)`, weave each `(sym, count)` in `pairs`, and return `t.slice_counts(min_n=5)`.",
        "check": lambda ns: ns["solve"]([("a", 2), ("b", 3)]) == {"b": 6},
    },
    {
        "prompt": "Write a Python function `solve(pref, pairs)` using `glyphloom`. Create `LoomTape(prefix=pref, repeat=3)`, weave each `(sym, count)` in `pairs`, and return `t.ribbon_code(glue='-')`.",
        "check": lambda ns: ns["solve"]("loom", [("z", 1), ("a", 2)]) == "loom-a-z-9",
    },
    {
        "prompt": "Write a Python function `solve(text)` using `glyphloom` that returns `glyphloom.shift_cipher(text, step=3, mod=26)`.",
        "check": lambda ns: ns["solve"]("abc-z") == "def-c",
    },
    {
        "prompt": "Write a Python function `solve()` using `glyphloom`. Build `t1 = glyphloom.LoomTape('x', repeat=2).weave('a', 2)` and `t2 = glyphloom.LoomTape('y', repeat=1).weave('a', 3).weave('b', 1)`. Braid via `glyphloom.braid_tapes(t1, t2, pad=2)` and return `m.slice_counts(min_n=1)`.",
        "check": lambda ns: ns["solve"]() == {"a": 9, "b": 3},
    },
    {
        "prompt": "Write a Python function `solve(pairs, min_n)` using `glyphloom`. Create `LoomTape('frm', repeat=2)`, weave all `(s, c)` in `pairs`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=min_n)`, and return `banner_tuple(glue=':')`.",
        "check": lambda ns: ns["solve"]([("k", 1), ("m", 4)], 5) == ("frm:m:8", 1),
    },
    {
        "prompt": "Write a Python function `solve()` using `glyphloom`. Build `t1 = glyphloom.LoomTape('a', repeat=1).weave('q', 5)` and `t2 = glyphloom.LoomTape('b', repeat=2).weave('q', 1)`. Braid with `pad=1` and return `m.ribbon_code(glue='/')`.",
        "check": lambda ns: ns["solve"]() == "a_b/q/8",
    },
    {
        "prompt": "Write a Python function `solve(word)` using `glyphloom`. Compute `enc = glyphloom.shift_cipher(word, step=2, mod=10)`, weave `(enc, 3)` into `LoomTape('sh', repeat=2)`, and return `t.ribbon_code(glue='|')`.",
        "check": lambda ns: ns["solve"]("ab") == "sh|cd|6",
    },
    {
        "prompt": "Write a Python function `solve()` using `glyphloom`. Create `t1 = glyphloom.LoomTape('u', repeat=2).weave('a', 1).weave('b', 3)` and `t2 = glyphloom.LoomTape('v', repeat=1).weave('b', 2)`. Braid with `pad=0`, wrap in `glyphloom.LoomFrame(m)`, call `drop_below(5)`, and return `banner_tuple(glue='-')`.",
        "check": lambda ns: ns["solve"]() == ("u_v-b-8", 1),
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `LoomTape('dup', repeat=2)`, weave all `(s, c)` in `pairs`, and return `t.slice_counts(min_n=1)`.",
        "check": lambda ns: ns["solve"]([("a", 1), ("a", 2)]) == {"a": 6},
    },
    {
        "prompt": "Write a Python function `solve(text, step)` using `glyphloom` that returns `glyphloom.shift_cipher(text, step=step, mod=5)`.",
        "check": lambda ns: ns["solve"]("ade", 2) == "cab",
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `LoomTape('emp', repeat=1)`, weave all `(s, c)` in `pairs`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(100)`, and return `banner_tuple(glue='~')`.",
        "check": lambda ns: ns["solve"]([("x", 3)]) == ("emp~0", 0),
    },
    {
        "prompt": "Write a Python function `solve()` using `glyphloom`. Create `t1 = glyphloom.LoomTape('m1', repeat=3).weave('k', 2)` and `t2 = glyphloom.LoomTape('m2', repeat=2).weave('j', 1)`. Braid with `pad=3` and return `(m.ribbon_code(glue=':'), m.slice_counts(min_n=6))`.",
        "check": lambda ns: ns["solve"]() == ("m1_m2:j:k:14", {"k": 9}),
    },
    {
        "prompt": "Write a Python function `solve(words)` using `glyphloom`. Create `LoomTape('w', repeat=1)`, for each `w` in `words` weave `(glyphloom.shift_cipher(w, 1, 26), 2)`, and return `t.slice_counts(min_n=1)`.",
        "check": lambda ns: ns["solve"](["a", "b"]) == {"b": 2, "c": 2},
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `LoomTape('r', repeat=4)`, weave all `(s, c)` in `pairs`, and return `t.ribbon_code(glue='*')`.",
        "check": lambda ns: ns["solve"]([("b", 1), ("a", 2)]) == "r*a*b*12",
    },
    {
        "prompt": "Write a Python function `solve()` using `glyphloom`. Create `LoomTape('solo', repeat=2).weave('p', 3).weave('q', 1)`, wrap in `LoomFrame`, call `drop_below(4)`, and return `banner_tuple(glue='/')`.",
        "check": lambda ns: ns["solve"]() == ("solo/p/6", 1),
    },
    {
        "prompt": "Write a Python function `solve(text)` using `glyphloom`. Shift `text` with `step=4, mod=26`, weave `(shifted, 1)` into `LoomTape('c', repeat=5)`, and return `t.slice_counts(min_n=1)`.",
        "check": lambda ns: ns["solve"]("ab") == {"ef": 5},
    },
]

# ======================================================================================
# 8 HELD-OUT TESTS FOR `glyphloom`
# ======================================================================================
GLYPHLOOM_HELD_OUT = [
    {
        "name": "G1_tape_slice_counts",
        "prompt": "Write a Python function `solve(pairs)` using `glyphloom`. Create `LoomTape('g1', repeat=3)`, weave every `(sym, count)` in `pairs`, and return `t.slice_counts(min_n=7)`.",
        "check": lambda ns: ns["solve"]([("a", 2), ("b", 3), ("c", 4)]) == {"b": 9, "c": 12},
    },
    {
        "name": "G2_ribbon_code_glue",
        "prompt": "Write a Python function `solve(pref, pairs)` using `glyphloom`. Create `LoomTape(prefix=pref, repeat=2)`, weave every `(sym, count)` in `pairs`, and return `t.ribbon_code(glue='|')`.",
        "check": lambda ns: ns["solve"]("tap", [("c", 2), ("a", 3)]) == "tap|a|c|10",
    },
    {
        "name": "G3_braid_tapes_tuple",
        "prompt": "Write a Python function `solve()` using `glyphloom`. Build `t1 = glyphloom.LoomTape('p', repeat=2).weave('a', 3)` and `t2 = glyphloom.LoomTape('q', repeat=3).weave('a', 1).weave('b', 2)`. Braid via `glyphloom.braid_tapes(t1, t2, pad=2)` and return `(m.ribbon_code(glue='-'), m.slice_counts(min_n=9))`.",
        "check": lambda ns: ns["solve"]() == ("p_q-a-b-19", {"a": 11}),
    },
    {
        "name": "G4_shift_cipher_mod",
        "prompt": "Write a Python function `solve(text)` using `glyphloom` that returns `glyphloom.shift_cipher(text, step=5, mod=12)`.",
        "check": lambda ns: ns["solve"]("a-j-Z") == "f-c-Z",
    },
    {
        "name": "G5_frame_drop_banner",
        "prompt": "Write a Python function `solve(pairs, min_n)` using `glyphloom`. Create `LoomTape('fr', repeat=2)`, weave all `(s, c)` in `pairs`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=min_n)`, and return `banner_tuple(glue=':')`.",
        "check": lambda ns: ns["solve"]([("x", 1), ("y", 4), ("z", 3)], 6) == ("fr:y:z:14", 2),
    },
    {
        "name": "G6_cipher_into_tape",
        "prompt": "Write a Python function `solve(words)` using `glyphloom`. Create `LoomTape('enc', repeat=2)`, for each `w` in `words` weave `(glyphloom.shift_cipher(w, step=2, mod=26), 2)`, and return `t.ribbon_code(glue='/')`.",
        "check": lambda ns: ns["solve"](["b", "a"]) == "enc/c/d/8",
    },
    {
        "name": "G7_braid_then_frame",
        "prompt": "Write a Python function `solve()` using `glyphloom`. Build `t1 = glyphloom.LoomTape('a', repeat=2).weave('k', 2).weave('m', 1)` and `t2 = glyphloom.LoomTape('b', repeat=2).weave('k', 3)`. Braid via `glyphloom.braid_tapes(t1, t2, pad=1)`, wrap in `glyphloom.LoomFrame(m)`, call `drop_below(min_n=5)`, and return `banner_tuple(glue='-')`.",
        "check": lambda ns: ns["solve"]() == ("a_b-k-11", 1),
    },
    {
        "name": "G8_frame_empty_edge",
        "prompt": "Write a Python function `solve()` using `glyphloom`. Create `LoomTape('zero', repeat=2).weave('a', 1)`, wrap in `glyphloom.LoomFrame(t)`, call `drop_below(min_n=50)`, and return `banner_tuple(glue='#')`.",
        "check": lambda ns: ns["solve"]() == ("zero#0", 0),
    },
]

# ======================================================================================
# 16 DISJOINT PRACTICE TASKS FOR `quantaflux`
# ======================================================================================
QUANTAFLUX_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `FluxTank(unit='L', factor=0.5)`, pour each `(k, amt)` in `items`, and return `t.above_mark(cutoff=3.0)`.",
        "check": lambda ns: ns["solve"]([("b", 4.0), ("a", 8.0)]) == [("a", 4.0)],
    },
    {
        "prompt": "Write a Python function `solve(unit, items)` using `quantaflux`. Create `FluxTank(unit=unit, factor=2.0)`, pour each `(k, amt)` in `items`, and return `t.gauge_str(sep=':')`.",
        "check": lambda ns: ns["solve"]("mL", [("x", 1.5), ("y", 2.0)]) == "mL:2:7.0",
    },
    {
        "prompt": "Write a Python function `solve(start, steps)` using `quantaflux` that returns `quantaflux.decay_hops(start, steps, ratio=0.5)`.",
        "check": lambda ns: ns["solve"](16.0, 4) == [16.0, 8.0, 4.0, 2.0] and ns["solve"](10.0, 0) == [],
    },
    {
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('t1', factor=1.0).pour('k', 3.0)` and `b = quantaflux.FluxTank('t2', factor=0.5).pour('k', 4.0).pour('m', 2.0)`. Blend via `quantaflux.blend_tanks(a, b, offset=1.0)` and return `m.above_mark(0.0)`.",
        "check": lambda ns: ns["solve"]() == [("k", 6.0), ("m", 2.0)],
    },
    {
        "prompt": "Write a Python function `solve(items, low)` using `quantaflux`. Create `FluxTank('aud', factor=1.0)`, pour all `(k, amt)` in `items`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=low)`, and return `audit_pair(sep='|')`.",
        "check": lambda ns: ns["solve"]([("a", 2.0), ("b", 7.0), ("c", 5.0)], 4.0) == ("aud|2|12.0", 7.0),
    },
    {
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('u1', factor=0.5).pour('x', 8.0)` and `b = quantaflux.FluxTank('u2', factor=1.0).pour('x', 1.0)`. Blend with `offset=2.0` and return `m.gauge_str(sep='-')`.",
        "check": lambda ns: ns["solve"]() == "u1/u2-1-7.0",
    },
    {
        "prompt": "Write a Python function `solve(start)` using `quantaflux`. Compute `seq = quantaflux.decay_hops(start, 3, ratio=0.5)`, pour `(f'h{i}', v)` for `i, v in enumerate(seq)` into `FluxTank('dc', factor=1.0)`, and return `t.gauge_str(sep=':')`.",
        "check": lambda ns: ns["solve"](8.0) == "dc:3:14.0",
    },
    {
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('a', factor=1.0).pour('p', 2.0).pour('q', 6.0)` and `b = quantaflux.FluxTank('b', factor=1.0).pour('q', 1.0)`. Blend with `offset=1.0`, wrap in `quantaflux.FluxAudit(m)`, call `set_floor(low=5.0)`, and return `audit_pair(sep=':')`.",
        "check": lambda ns: ns["solve"]() == ("a/b:1:8.0", 8.0),
    },
    {
        "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `FluxTank('sum', factor=0.5)`, pour all `(k, amt)` in `items`, and return `t.above_mark(0.0)`.",
        "check": lambda ns: ns["solve"]([("a", 4.0), ("a", 6.0)]) == [("a", 5.0)],
    },
    {
        "prompt": "Write a Python function `solve(start, steps)` using `quantaflux` that returns `quantaflux.decay_hops(start, steps, ratio=0.25)`.",
        "check": lambda ns: ns["solve"](16.0, 3) == [16.0, 4.0, 1.0],
    },
    {
        "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `FluxTank('empty', factor=1.0)`, pour all `(k, amt)` in `items`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=999.0)`, and return `audit_pair(sep='/')`.",
        "check": lambda ns: ns["solve"]([("a", 1.0)]) == ("empty/0/0.0", 0.0),
    },
    {
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('x', factor=2.0).pour('k', 2.0)` and `b = quantaflux.FluxTank('y', factor=1.0).pour('j', 3.0)`. Blend with `offset=1.0` and return `(m.gauge_str(sep=':'), m.above_mark(cutoff=4.5))`.",
        "check": lambda ns: ns["solve"]() == ("x/y:2:9.0", [("k", 5.0)]),
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `quantaflux`. Create `FluxTank('v', factor=1.0)`, pour `(f'v{i}', v)` for `i, v in enumerate(vals)`, and return `t.above_mark(cutoff=3.0)`.",
        "check": lambda ns: ns["solve"]([1.0, 4.0, 5.0]) == [("v1", 4.0), ("v2", 5.0)],
    },
    {
        "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `FluxTank('kg', factor=0.5)`, pour all `(k, amt)` in `items`, and return `t.gauge_str(sep='#')`.",
        "check": lambda ns: ns["solve"]([("a", 3.0), ("b", 5.0)]) == "kg#2#4.0",
    },
    {
        "prompt": "Write a Python function `solve()` using `quantaflux`. Create `FluxTank('solo', factor=0.5).pour('a', 10.0).pour('b', 4.0)`, wrap in `FluxAudit`, call `set_floor(low=3.0)`, and return `audit_pair(sep='-')`.",
        "check": lambda ns: ns["solve"]() == ("solo-1-5.0", 5.0),
    },
    {
        "prompt": "Write a Python function `solve(start)` using `quantaflux` that computes `quantaflux.decay_hops(start, 3, ratio=0.5)` and returns `round(sum(seq), 2)`.",
        "check": lambda ns: ns["solve"](20.0) == 35.0,
    },
]

# ======================================================================================
# 8 HELD-OUT TESTS FOR `quantaflux`
# ======================================================================================
QUANTAFLUX_HELD_OUT = [
    {
        "name": "Q1_tank_above_mark",
        "prompt": "Write a Python function `solve(items)` using `quantaflux`. Create `FluxTank('q1', factor=0.5)`, pour every `(k, amt)` in `items`, and return `t.above_mark(cutoff=4.0)`.",
        "check": lambda ns: ns["solve"]([("b", 6.0), ("a", 10.0), ("c", 8.0)]) == [("a", 5.0), ("c", 4.0)],
    },
    {
        "name": "Q2_gauge_str_sep",
        "prompt": "Write a Python function `solve(unit, items)` using `quantaflux`. Create `FluxTank(unit=unit, factor=0.5)`, pour every `(k, amt)` in `items`, and return `t.gauge_str(sep='|')`.",
        "check": lambda ns: ns["solve"]("mol", [("a", 4.0), ("b", 6.0)]) == "mol|2|5.0",
    },
    {
        "name": "Q3_blend_tanks_tuple",
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('p', factor=0.5).pour('k', 6.0)` and `b = quantaflux.FluxTank('q', factor=1.0).pour('k', 2.0).pour('m', 1.0)`. Blend via `quantaflux.blend_tanks(a, b, offset=1.0)` and return `(m.gauge_str(sep=':'), m.above_mark(cutoff=3.0))`.",
        "check": lambda ns: ns["solve"]() == ("p/q:2:8.0", [("k", 6.0)]),
    },
    {
        "name": "Q4_decay_hops_sum",
        "prompt": "Write a Python function `solve(start)` using `quantaflux`. Compute `seq = quantaflux.decay_hops(start, 4, ratio=0.5)` and return `(seq, round(sum(seq), 2))`.",
        "check": lambda ns: ns["solve"](16.0) == ([16.0, 8.0, 4.0, 2.0], 30.0),
    },
    {
        "name": "Q5_audit_floor_pair",
        "prompt": "Write a Python function `solve(items, low)` using `quantaflux`. Create `FluxTank('au', factor=0.5)`, pour all `(k, amt)` in `items`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=low)`, and return `audit_pair(sep=':')`.",
        "check": lambda ns: ns["solve"]([("a", 4.0), ("b", 12.0), ("c", 8.0)], 4.0) == ("au:2:10.0", 6.0),
    },
    {
        "name": "Q6_decay_into_tank",
        "prompt": "Write a Python function `solve(start)` using `quantaflux`. Compute `seq = quantaflux.decay_hops(start, 3, ratio=0.5)`, pour `(f'd{i}', v)` for `i, v in enumerate(seq)` into `FluxTank('dk', factor=1.0)`, and return `t.gauge_str(sep='/')`.",
        "check": lambda ns: ns["solve"](12.0) == "dk/3/21.0",
    },
    {
        "name": "Q7_blend_then_audit",
        "prompt": "Write a Python function `solve()` using `quantaflux`. Build `a = quantaflux.FluxTank('a', factor=1.0).pour('x', 3.0).pour('y', 1.0)` and `b = quantaflux.FluxTank('b', factor=1.0).pour('x', 2.0)`. Blend via `quantaflux.blend_tanks(a, b, offset=2.0)`, wrap in `quantaflux.FluxAudit(m)`, call `set_floor(low=4.0)`, and return `audit_pair(sep='-')`.",
        "check": lambda ns: ns["solve"]() == ("a/b-1-7.0", 7.0),
    },
    {
        "name": "Q8_audit_empty_edge",
        "prompt": "Write a Python function `solve()` using `quantaflux`. Create `FluxTank('nil', factor=0.5).pour('a', 2.0)`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=100.0)`, and return `audit_pair(sep='|')`.",
        "check": lambda ns: ns["solve"]() == ("nil|0|0.0", 0.0),
    },
]

# ======================================================================================
# 8 MULTI-LIBRARY ZERO-SHOT CROSS-COMPOSITION TESTS (N=3 & N=4 SIMULTANEOUS STACK!)
# ======================================================================================
MULTI_4LIB_CROSS_TESTS = [
    {
        "name": "M1_gl_cipher_to_qf_tank",
        "libs": ("glyphloom", "quantaflux"),
        "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `quantaflux`. Compute `k = glyphloom.shift_cipher('ab', step=2, mod=26)`, create `quantaflux.FluxTank('gl', factor=0.5)`, pour `(k, 10.0)`, and return `t.gauge_str(sep=':')`.",
        "check": lambda ns: ns["solve"]() == "gl:1:5.0",
    },
    {
        "name": "M2_qf_decay_to_vf_grid",
        "libs": ("quantaflux", "vectraflow"),
        "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `vectraflow`. Compute `seq = quantaflux.decay_hops(8.0, 3, ratio=0.5)`, create `vectraflow.SignalGrid('dec', gain=1.0)`, push every item in `seq`, and return `g.energy_tag(delim='@')`.",
        "check": lambda ns: ns["solve"]() == "dec@3@14",
    },
    {
        "name": "M3_cf_pulse_to_gl_tape",
        "libs": ("chronoforge", "glyphloom"),
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `glyphloom`. Compute `nums = chronoforge.pulse_series(2, 3, mod_ring=20)`, create `glyphloom.LoomTape('pl', repeat=1)`, weave `(f'n{i}', v)` for `i, v in enumerate(nums)`, and return `t.ribbon_code(glue='-')`.",
        "check": lambda ns: ns["solve"]() == "pl-n0-n1-n2-11",
    },
    {
        "name": "M4_gl_tape_to_cf_vault",
        "libs": ("glyphloom", "chronoforge"),
        "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `chronoforge`. Create `glyphloom.LoomTape('t', repeat=2).weave('a', 2).weave('b', 3)`, get `d = t.slice_counts(min_n=1)`, create `chronoforge.ForgeVault('gl', stride=1)`, inscribe every `(k, float(v))` from `d.items()`, and return `v.checksum_sig(sep=':')`.",
        "check": lambda ns: ns["solve"]() == "gl:a|b:10",
    },
    {
        "name": "M5_vf_deltas_to_qf_audit",
        "libs": ("vectraflow", "quantaflux"),
        "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `quantaflux`. Compute `ds = vectraflow.drift_deltas([2.0, 5.0, 9.0], step_bias=1.0)`, create `quantaflux.FluxTank('dr', factor=1.0)`, pour `(f's{i}', v)` for `i, v in enumerate(ds)`, wrap in `quantaflux.FluxAudit(t)`, call `set_floor(low=4.5)`, and return `audit_pair(sep=':')`.",
        "check": lambda ns: ns["solve"]() == ("dr:1:5.0", 5.0),
    },
    {
        "name": "M6_3way_cf_vf_gl",
        "libs": ("chronoforge", "vectraflow", "glyphloom"),
        "prompt": "Write a Python function `solve()` using `chronoforge`, `vectraflow`, AND `glyphloom`. Compute `p = chronoforge.pulse_series(2, 3, mod_ring=20)` and `ds = vectraflow.drift_deltas(p, step_bias=0.0)`. Create `glyphloom.LoomTape('tri', repeat=1)`, weave `('sum', int(sum(ds)))`, and return `t.ribbon_code(glue=':')`.",
        "check": lambda ns: ns["solve"]() == "tri:sum:0",
    },
    {
        "name": "M7_3way_gl_qf_vf",
        "libs": ("glyphloom", "quantaflux", "vectraflow"),
        "prompt": "Write a Python function `solve()` using `glyphloom`, `quantaflux`, AND `vectraflow`. Compute `ch = glyphloom.shift_cipher('ab', step=1, mod=26)` and `seq = quantaflux.decay_hops(4.0, 2, ratio=0.5)`. Create `vectraflow.SignalGrid(ch, gain=2.0)`, push every item in `seq`, and return `g.energy_tag(delim=':')`.",
        "check": lambda ns: ns["solve"]() == "bc:2:12",
    },
    {
        "name": "M8_4way_all_four_cartridges",
        "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux"),
        "prompt": "Write a Python function `solve()` using ALL FOUR libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`). 1) `ch = glyphloom.shift_cipher('a', step=2, mod=26)`; 2) `p = chronoforge.pulse_series(2, 2, mod_ring=20)`; 3) `ds = vectraflow.drift_deltas(p, step_bias=1.0)`; 4) create `quantaflux.FluxTank(ch, factor=1.0)`, pour `('d0', ds[0])`, and return `t.gauge_str(sep=':')`.",
        "check": lambda ns: ns["solve"]() == "c:1:6.0",
    },
]
