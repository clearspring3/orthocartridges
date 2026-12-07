"""
UPGRADE 2 DATA (`n8_cartridge_libs.py`): Four additional 100% unseen, mathematically disjoint
Python micro-libraries (Libs 5..8) extending our Compositional Skill Cartridge Scaling Law from
N = 4 -> N = 8 simultaneous 10 MB cartridges (`8x8` = 28-pair orthogonality matrix!):

  - Lib 1: `chronoforge` (`qwen_skill_cartridge_data.py`: 20 practice, 10 held-out)
  - Lib 2: `vectraflow`  (`vectraflow_data.py`:           20 practice,  8 held-out)
  - Lib 3: `glyphloom`   (`n_cartridge_libs.py`:          16 practice,  8 held-out)
  - Lib 4: `quantaflux`  (`n_cartridge_libs.py`:          16 practice,  8 held-out)
  - Lib 5: `prismgrid`   (HERE:                           16 practice,  8 held-out)
  - Lib 6: `echoledger`  (HERE:                           16 practice,  8 held-out)
  - Lib 7: `veloxring`   (HERE:                           16 practice,  8 held-out)
  - Lib 8: `cryptonode`  (HERE:                           16 practice,  8 held-out)
  - Plus 16 NEW Multi-Library Zero-Shot Cross Tests (pairs across 5..8, cross-halves 1..4 x 5..8,
    4-way across 5..8, and an 8-WAY FULL-STACK test invoking ALL 8 libraries in one `solve()`!)

Total Evaluation Suite at N = 8:
  66 Single-Library + 32 Zero-Shot Cross-Library = **98 Executable Unit Tests**!
"""

import sys
import textwrap
import types

SYSTEM_PROMPT_N8 = (
    "You are a concise Python programmer. Always start your code with `import <library>` "
    "for every library named in the task and access every class/function via `<library>.<Name>` "
    "(for example: `import mylib` then `mylib.MyClass(...)`). "
    "Output ONLY valid Python code inside a ```python block. No thinking or explanation."
)

# ======================================================================================
# LIBRARY 5: `prismgrid` — Spectral Tile Accumulator, Ramp & View Micro-Library
# ======================================================================================
PRISMGRID_SOURCE = textwrap.dedent('''
"""prismgrid v0.1 — Spectral Tile Accumulator, Ramp & View Micro-Library."""

class PrismTile:
    """Accumulates painted spectral channels scaled by integer `weight` under `tag`."""
    def __init__(self, tag: str, weight: int = 2):
        self.tag = str(tag)
        self.weight = int(weight)
        self._cells: dict[str, int] = {}

    def paint(self, ch: str, cells: int) -> "PrismTile":
        """Add (int(cells) * self.weight) to channel `ch` and return self."""
        key = str(ch)
        self._cells[key] = self._cells.get(key, 0) + int(cells) * self.weight
        return self

    def band_totals(self, floor: int = 1) -> dict[str, int]:
        """Return sorted {ch: total} for channels with total >= floor."""
        return {k: v for k, v in sorted(self._cells.items()) if v >= int(floor)}

    def chroma_sig(self, sep: str = ":") -> str:
        """Return '<tag><sep><sorted_keys_joined_by_|><sep><sum_values>' (or 'empty' if none)."""
        keys = sorted(self._cells.keys())
        kstr = "|".join(keys) if keys else "empty"
        return f"{self.tag}{sep}{kstr}{sep}{sum(self._cells.values())}"


def merge_tiles(t1: PrismTile, t2: PrismTile, tag: str = "merged") -> PrismTile:
    """Merge two PrismTile instances into a new PrismTile (weight=1) summing channels."""
    out = PrismTile(tag, weight=1)
    for k, v in t1._cells.items():
        out._cells[k] = out._cells.get(k, 0) + v
    for k, v in t2._cells.items():
        out._cells[k] = out._cells.get(k, 0) + v
    return out


def prism_ramp(start: int, count: int, step: int = 3, cap: int = 17) -> list[int]:
    """Return [(start + i * step) % cap for i in range(count)]."""
    return [(int(start) + i * int(step)) % int(cap) for i in range(int(count))]


class PrismView:
    """Filterable summary view over a PrismTile."""
    def __init__(self, tile: PrismTile):
        self.tile = tile
        self._floor = 0

    def clip_min(self, floor: int) -> "PrismView":
        """Keep only channels with total >= floor and return self."""
        self._floor = int(floor)
        return self

    def view_tuple(self, sep: str = ":") -> tuple[str, int]:
        """Return ('<tag><sep><kept_count><sep><kept_sum>', kept_sum)."""
        kept = self.tile.band_totals(floor=self._floor)
        total = sum(kept.values())
        return (f"{self.tile.tag}{sep}{len(kept)}{sep}{total}", total)
''').strip()

# ======================================================================================
# LIBRARY 6: `echoledger` — Harmonic Ledger, Parity Wave & Audit Micro-Library
# ======================================================================================
ECHOLEDGER_SOURCE = textwrap.dedent('''
"""echoledger v0.1 — Harmonic Ledger, Parity Wave & Audit Micro-Library."""

class EchoBook:
    """Append-only keyed integer ledger scaled by `scale` under `owner`."""
    def __init__(self, owner: str, scale: int = 1):
        self.owner = str(owner)
        self.scale = int(scale)
        self._entries: dict[str, int] = {}

    def record(self, key: str, amt: int) -> "EchoBook":
        """Add (int(amt) * self.scale) to entry `key` and return self."""
        k = str(key)
        self._entries[k] = self._entries.get(k, 0) + int(amt) * self.scale
        return self

    def positive_map(self) -> dict[str, int]:
        """Return sorted {key: val} for all entries strictly > 0."""
        return {k: v for k, v in sorted(self._entries.items()) if v > 0}

    def digest_line(self, joiner: str = "|") -> str:
        """Return '<owner><joiner><num_keys><joiner><sum_values>'."""
        return f"{self.owner}{joiner}{len(self._entries)}{joiner}{sum(self._entries.values())}"


def fold_books(b1: EchoBook, b2: EchoBook, owner: str = "joint") -> EchoBook:
    """Combine two EchoBook ledgers into a new EchoBook (scale=1) summing entries."""
    out = EchoBook(owner, scale=1)
    for k, v in b1._entries.items():
        out._entries[k] = out._entries.get(k, 0) + v
    for k, v in b2._entries.items():
        out._entries[k] = out._entries.get(k, 0) + v
    return out


def parity_wave(vals: list[int], offset: int = 1) -> list[int]:
    """Shift even values by +offset and odd values by -offset."""
    off = int(offset)
    return [int(v) + off if int(v) % 2 == 0 else int(v) - off for v in vals]


class EchoAudit:
    """Upper-bounded audit view over an EchoBook."""
    def __init__(self, book: EchoBook):
        self.book = book
        self._hi: int | None = None

    def set_cap(self, hi: int) -> "EchoAudit":
        """Keep only entries with value <= hi and return self."""
        self._hi = int(hi)
        return self

    def summary_pair(self, joiner: str = ":") -> tuple[str, int]:
        """Return ('<owner><joiner><kept_count><joiner><kept_sum>', kept_sum)."""
        kept = {
            k: v for k, v in self.book._entries.items()
            if self._hi is None or v <= self._hi
        }
        total = sum(kept.values())
        return (f"{self.book.owner}{joiner}{len(kept)}{joiner}{total}", total)
''').strip()

# ======================================================================================
# LIBRARY 7: `veloxring` — Strided Ring Buffer, Hops & Meter Micro-Library
# ======================================================================================
VELOXRING_SOURCE = textwrap.dedent('''
"""veloxring v0.1 — Strided Ring Buffer, Modular Hops & Meter Micro-Library."""

class RingSlot:
    """Sequential integer buffer scaling pushed values by `stride` under `label`."""
    def __init__(self, label: str, stride: int = 2):
        self.label = str(label)
        self.stride = int(stride)
        self._buf: list[int] = []

    def push_val(self, val: int) -> "RingSlot":
        """Append (int(val) * self.stride) to buffer and return self."""
        self._buf.append(int(val) * self.stride)
        return self

    def top_window(self, k: int = 2) -> list[int]:
        """Return the k largest buffered integers in descending order."""
        return sorted(self._buf, reverse=True)[: int(k)]

    def ring_badge(self, delim: str = "-") -> str:
        """Return '<label><delim><count><delim><sum>'."""
        return f"{self.label}{delim}{len(self._buf)}{delim}{sum(self._buf)}"


def zip_rings(r1: RingSlot, r2: RingSlot, label: str = "zipped") -> RingSlot:
    """Elementwise-sum overlapping entries of two RingSlot buffers into a new RingSlot (stride=1)."""
    out = RingSlot(label, stride=1)
    for a, b in zip(r1._buf, r2._buf):
        out._buf.append(a + b)
    return out


def stride_hops(seed: int, n: int, mult: int = 2, mod_n: int = 19) -> list[int]:
    """Generate length-n sequence: x_0 = seed % mod_n, x_{i+1} = (x_i * mult + 1) % mod_n."""
    res: list[int] = []
    cur = int(seed) % int(mod_n)
    for _ in range(int(n)):
        res.append(cur)
        cur = (cur * int(mult) + 1) % int(mod_n)
    return res


class RingMeter:
    """Threshold filter over a RingSlot."""
    def __init__(self, ring: RingSlot):
        self.ring = ring
        self._min_v: int | None = None

    def set_threshold(self, min_v: int) -> "RingMeter":
        """Keep only buffered values >= min_v and return self."""
        self._min_v = int(min_v)
        return self

    def meter_pair(self, delim: str = ":") -> tuple[str, int]:
        """Return ('<label><delim><kept_count><delim><kept_sum>', kept_sum)."""
        kept = [v for v in self.ring._buf if self._min_v is None or v >= self._min_v]
        total = sum(kept)
        return (f"{self.ring.label}{delim}{len(kept)}{delim}{total}", total)
''').strip()

# ======================================================================================
# LIBRARY 8: `cryptonode` — Biased Node Vault, Hash Steps & Guard Micro-Library
# ======================================================================================
CRYPTONODE_SOURCE = textwrap.dedent('''
"""cryptonode v0.1 — Biased Node Vault, Hash Steps & Guard Micro-Library."""

class NodeVault:
    """Slot ledger adding integer `bias` to every minted point under `node_id`."""
    def __init__(self, node_id: str, bias: int = 0):
        self.node_id = str(node_id)
        self.bias = int(bias)
        self._ledger: dict[str, int] = {}

    def mint(self, slot: str, pts: int) -> "NodeVault":
        """Add (int(pts) + self.bias) to `slot` and return self."""
        key = str(slot)
        self._ledger[key] = self._ledger.get(key, 0) + int(pts) + self.bias
        return self

    def above_cut(self, cut: int = 1) -> dict[str, int]:
        """Return sorted {slot: val} for all slots with val >= cut."""
        return {k: v for k, v in sorted(self._ledger.items()) if v >= int(cut)}

    def beacon_code(self, sep: str = "/") -> str:
        """Return '<node_id><sep><num_slots><sep><sum_values>'."""
        return f"{self.node_id}{sep}{len(self._ledger)}{sep}{sum(self._ledger.values())}"


def fuse_nodes(n1: NodeVault, n2: NodeVault, node_id: str = "fused") -> NodeVault:
    """Merge two NodeVault ledgers into a new NodeVault (bias=0) summing slot values."""
    out = NodeVault(node_id, bias=0)
    for k, v in n1._ledger.items():
        out._ledger[k] = out._ledger.get(k, 0) + v
    for k, v in n2._ledger.items():
        out._ledger[k] = out._ledger.get(k, 0) + v
    return out


def hash_steps(text: str, salt: int = 3, mod_m: int = 31) -> list[int]:
    """Map each ASCII letter a..z to (((ord(c)-ord('a')+1) * salt) % mod_m)."""
    return [((ord(c) - ord("a") + 1) * int(salt)) % int(mod_m) for c in str(text).lower() if "a" <= c <= "z"]


class NodeGuard:
    """Lower-bounded audit guard over a NodeVault."""
    def __init__(self, vault: NodeVault):
        self.vault = vault
        self._lo: int | None = None

    def set_min(self, lo: int) -> "NodeGuard":
        """Keep only slots with value >= lo and return self."""
        self._lo = int(lo)
        return self

    def guard_tuple(self, sep: str = ":") -> tuple[str, int]:
        """Return ('<node_id><sep><kept_count><sep><kept_sum>', kept_sum)."""
        kept = {
            k: v for k, v in self.vault._ledger.items()
            if self._lo is None or v >= self._lo
        }
        total = sum(kept.values())
        return (f"{self.vault.node_id}{sep}{len(kept)}{sep}{total}", total)
''').strip()


def _load_src_module(mod_name: str, src: str) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    exec(compile(src, f"<{mod_name}>", "exec"), mod.__dict__)
    sys.modules[mod_name] = mod
    return mod


def load_prismgrid_module() -> types.ModuleType:
    return _load_src_module("prismgrid", PRISMGRID_SOURCE)


def load_echoledger_module() -> types.ModuleType:
    return _load_src_module("echoledger", ECHOLEDGER_SOURCE)


def load_veloxring_module() -> types.ModuleType:
    return _load_src_module("veloxring", VELOXRING_SOURCE)


def load_cryptonode_module() -> types.ModuleType:
    return _load_src_module("cryptonode", CRYPTONODE_SOURCE)


# ======================================================================================
# PRACTICE TASKS (16 per library = 64 practice tasks for Libs 5..8)
# ======================================================================================
PRISMGRID_PRACTICE = [
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `PrismTile('rgb', weight=2)`, paints `('r', 3)` and `('b', 1)`, and returns `t.chroma_sig(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.PrismTile('rgb', weight=2).paint('r', 3).paint('b', 1).chroma_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "rgb:b|r:8",
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `prismgrid` that builds `PrismTile('p', weight=3)`, paints each `(ch, n)` in `pairs`, and returns `t.band_totals(floor=6)`.",
        "ref": "import prismgrid\ndef solve(pairs):\n    t = prismgrid.PrismTile('p', weight=3)\n    for ch, n in pairs:\n        t.paint(ch, n)\n    return t.band_totals(floor=6)",
        "check": lambda ns: ns["solve"]([("a", 1), ("b", 2), ("c", 3)]) == {"b": 6, "c": 9},
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `PrismTile('x', weight=1).paint('k', 2).paint('k', 3)` and returns `t.band_totals(floor=1)`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.PrismTile('x', weight=1).paint('k', 2).paint('k', 3).band_totals(floor=1)",
        "check": lambda ns: ns["solve"]() == {"k": 5},
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that returns `prismgrid.PrismTile('nil', weight=2).chroma_sig(sep='/')`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.PrismTile('nil', weight=2).chroma_sig(sep='/')",
        "check": lambda ns: ns["solve"]() == "nil/empty/0",
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `t1 = PrismTile('a', weight=2).paint('r', 2)` and `t2 = PrismTile('b', weight=1).paint('r', 3).paint('g', 1)`, merges via `merge_tiles(t1, t2, tag='ab')`, and returns `m.chroma_sig(sep='-')`.",
        "ref": "import prismgrid\ndef solve():\n    t1 = prismgrid.PrismTile('a', weight=2).paint('r', 2)\n    t2 = prismgrid.PrismTile('b', weight=1).paint('r', 3).paint('g', 1)\n    return prismgrid.merge_tiles(t1, t2, tag='ab').chroma_sig(sep='-')",
        "check": lambda ns: ns["solve"]() == "ab-g|r-8",
    },
    {
        "prompt": "Write a Python function `solve(start, count)` using `prismgrid` that returns `prismgrid.prism_ramp(start, count, step=3, cap=17)`.",
        "ref": "import prismgrid\ndef solve(start, count):\n    return prismgrid.prism_ramp(start, count, step=3, cap=17)",
        "check": lambda ns: ns["solve"](10, 4) == [10, 13, 16, 2],
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that returns `sum(prismgrid.prism_ramp(2, 4, step=4, cap=10))`.",
        "ref": "import prismgrid\ndef solve():\n    return sum(prismgrid.prism_ramp(2, 4, step=4, cap=10))",
        "check": lambda ns: ns["solve"]() == 12,
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that builds `t = PrismTile('v', weight=2).paint('a', 1).paint('b', 4).paint('c', 3)`, wraps in `PrismView(t).clip_min(5)`, and returns `view_tuple(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    t = prismgrid.PrismTile('v', weight=2).paint('a', 1).paint('b', 4).paint('c', 3)\n    return prismgrid.PrismView(t).clip_min(5).view_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("v:2:14", 14),
    },
    {
        "prompt": "Write a Python function `solve(items, floor)` using `prismgrid` that paints all `(k, v)` into `PrismTile('f', weight=1)` and returns `PrismView(t).clip_min(floor).view_tuple(sep='|')`.",
        "ref": "import prismgrid\ndef solve(items, floor):\n    t = prismgrid.PrismTile('f', weight=1)\n    for k, v in items:\n        t.paint(k, v)\n    return prismgrid.PrismView(t).clip_min(floor).view_tuple(sep='|')",
        "check": lambda ns: ns["solve"]([("x", 2), ("y", 7), ("z", 5)], 5) == ("f|2|12", 12),
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that builds `seq = prism_ramp(1, 3, step=2, cap=10)`, paints `(f'c{i}', v)` into `PrismTile('rmp', weight=1)`, and returns `t.chroma_sig(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    t = prismgrid.PrismTile('rmp', weight=1)\n    for i, v in enumerate(prismgrid.prism_ramp(1, 3, step=2, cap=10)):\n        t.paint(f'c{i}', v)\n    return t.chroma_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "rmp:c0|c1|c2:9",
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `prismgrid` that merges `PrismTile('t1', weight=2).paint('k', a)` and `PrismTile('t2', weight=3).paint('k', b)` with `tag='sum'` and returns `m.band_totals(floor=1)['k']`.",
        "ref": "import prismgrid\ndef solve(a, b):\n    t1 = prismgrid.PrismTile('t1', weight=2).paint('k', a)\n    t2 = prismgrid.PrismTile('t2', weight=3).paint('k', b)\n    return prismgrid.merge_tiles(t1, t2, tag='sum').band_totals(floor=1)['k']",
        "check": lambda ns: ns["solve"](2, 4) == 16,
    },
    {
        "prompt": "Write a Python function `solve(w)` using `prismgrid` that creates `PrismTile('w', weight=w).paint('z', 2).paint('a', 1)` and returns `t.chroma_sig(sep='#')`.",
        "ref": "import prismgrid\ndef solve(w):\n    return prismgrid.PrismTile('w', weight=w).paint('z', 2).paint('a', 1).chroma_sig(sep='#')",
        "check": lambda ns: ns["solve"](4) == "w#a|z#12",
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `PrismTile('q', weight=5).paint('m', 1).paint('n', 2)` and returns `PrismView(t).clip_min(10).view_tuple(sep='@')[1]`.",
        "ref": "import prismgrid\ndef solve():\n    t = prismgrid.PrismTile('q', weight=5).paint('m', 1).paint('n', 2)\n    return prismgrid.PrismView(t).clip_min(10).view_tuple(sep='@')[1]",
        "check": lambda ns: ns["solve"]() == 10,
    },
    {
        "prompt": "Write a Python function `solve()` using `prismgrid` that merges two tiles `PrismTile('x', 1).paint('a', 4)` and `PrismTile('y', 1).paint('b', 9)` with `tag='xy'`, wraps in `PrismView(m).clip_min(5)`, and returns `view_tuple(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    m = prismgrid.merge_tiles(prismgrid.PrismTile('x', 1).paint('a', 4), prismgrid.PrismTile('y', 1).paint('b', 9), tag='xy')\n    return prismgrid.PrismView(m).clip_min(5).view_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("xy:1:9", 9),
    },
    {
        "prompt": "Write a Python function `solve(n)` using `prismgrid` that returns `len([v for v in prismgrid.prism_ramp(0, n, step=5, cap=12) if v >= 6])`.",
        "ref": "import prismgrid\ndef solve(n):\n    return len([v for v in prismgrid.prism_ramp(0, n, step=5, cap=12) if v >= 6])",
        "check": lambda ns: ns["solve"](4) == 1,
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `prismgrid` that builds `PrismTile('mix', weight=2)`, paints `(ch, c)` from `pairs`, and returns `(len(t.band_totals(floor=4)), t.chroma_sig(sep=':'))`.",
        "ref": "import prismgrid\ndef solve(pairs):\n    t = prismgrid.PrismTile('mix', weight=2)\n    for ch, c in pairs:\n        t.paint(ch, c)\n    return (len(t.band_totals(floor=4)), t.chroma_sig(sep=':'))",
        "check": lambda ns: ns["solve"]([("a", 1), ("b", 3)]) == (1, "mix:a|b:8"),
    },
]

ECHOLEDGER_PRACTICE = [
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that builds `EchoBook('ops', scale=2).record('a', 3).record('b', 1)` and returns `b.digest_line(joiner='|')`.",
        "ref": "import echoledger\ndef solve():\n    return echoledger.EchoBook('ops', scale=2).record('a', 3).record('b', 1).digest_line(joiner='|')",
        "check": lambda ns: ns["solve"]() == "ops|2|8",
    },
    {
        "prompt": "Write a Python function `solve(entries)` using `echoledger` that records each `(k, v)` into `EchoBook('e', scale=1)` and returns `b.positive_map()`.",
        "ref": "import echoledger\ndef solve(entries):\n    b = echoledger.EchoBook('e', scale=1)\n    for k, v in entries:\n        b.record(k, v)\n    return b.positive_map()",
        "check": lambda ns: ns["solve"]([("b", 4), ("a", -2), ("c", 0), ("a", 5)]) == {"a": 3, "b": 4},
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that folds `EchoBook('a', scale=2).record('x', 3)` and `EchoBook('b', scale=1).record('x', 4).record('y', 2)` via `fold_books(..., owner='ab')` and returns `m.digest_line(joiner=':')`.",
        "ref": "import echoledger\ndef solve():\n    b1 = echoledger.EchoBook('a', scale=2).record('x', 3)\n    b2 = echoledger.EchoBook('b', scale=1).record('x', 4).record('y', 2)\n    return echoledger.fold_books(b1, b2, owner='ab').digest_line(joiner=':')",
        "check": lambda ns: ns["solve"]() == "ab:2:12",
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `echoledger` that returns `echoledger.parity_wave(vals, offset=2)`.",
        "ref": "import echoledger\ndef solve(vals):\n    return echoledger.parity_wave(vals, offset=2)",
        "check": lambda ns: ns["solve"]([1, 2, 3, 4]) == [-1, 4, 1, 6],
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that creates `b = EchoBook('aud', scale=1).record('p', 5).record('q', 12).record('r', 8)`, wraps in `EchoAudit(b).set_cap(9)`, and returns `summary_pair(joiner=':')`.",
        "ref": "import echoledger\ndef solve():\n    b = echoledger.EchoBook('aud', scale=1).record('p', 5).record('q', 12).record('r', 8)\n    return echoledger.EchoAudit(b).set_cap(9).summary_pair(joiner=':')",
        "check": lambda ns: ns["solve"]() == ("aud:2:13", 13),
    },
    {
        "prompt": "Write a Python function `solve(vals, hi)` using `echoledger` that runs `w = parity_wave(vals, offset=1)`, records `(f'k{i}', v)` into `EchoBook('pw', scale=1)`, and returns `EchoAudit(b).set_cap(hi).summary_pair(joiner='|')`.",
        "ref": "import echoledger\ndef solve(vals, hi):\n    b = echoledger.EchoBook('pw', scale=1)\n    for i, v in enumerate(echoledger.parity_wave(vals, offset=1)):\n        b.record(f'k{i}', v)\n    return echoledger.EchoAudit(b).set_cap(hi).summary_pair(joiner='|')",
        "check": lambda ns: ns["solve"]([2, 5, 8], 5) == ("pw|2|7", 7),
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that creates `EchoBook('z', scale=3).record('k', 2).record('k', -1)` and returns `b.positive_map()`.",
        "ref": "import echoledger\ndef solve():\n    return echoledger.EchoBook('z', scale=3).record('k', 2).record('k', -1).positive_map()",
        "check": lambda ns: ns["solve"]() == {"k": 3},
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that returns `sum(echoledger.parity_wave([2, 4, 5], offset=3))`.",
        "ref": "import echoledger\ndef solve():\n    return sum(echoledger.parity_wave([2, 4, 5], offset=3))",
        "check": lambda ns: ns["solve"]() == 14,
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `echoledger` that folds `EchoBook('l', 1).record('s', a)` and `EchoBook('r', 2).record('s', b)` with `owner='lr'` and returns `m.positive_map().get('s', 0)`.",
        "ref": "import echoledger\ndef solve(a, b):\n    m = echoledger.fold_books(echoledger.EchoBook('l', 1).record('s', a), echoledger.EchoBook('r', 2).record('s', b), owner='lr')\n    return m.positive_map().get('s', 0)",
        "check": lambda ns: ns["solve"](3, 4) == 11,
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that creates `EchoBook('nil', scale=1)` and returns `EchoAudit(b).set_cap(10).summary_pair(joiner='/')`.",
        "ref": "import echoledger\ndef solve():\n    return echoledger.EchoAudit(echoledger.EchoBook('nil', scale=1)).set_cap(10).summary_pair(joiner='/')",
        "check": lambda ns: ns["solve"]() == ("nil/0/0", 0),
    },
    {
        "prompt": "Write a Python function `solve(s)` using `echoledger` that creates `EchoBook('sc', scale=s).record('a', 1).record('b', 2)` and returns `b.digest_line(joiner='-')`.",
        "ref": "import echoledger\ndef solve(s):\n    return echoledger.EchoBook('sc', scale=s).record('a', 1).record('b', 2).digest_line(joiner='-')",
        "check": lambda ns: ns["solve"](5) == "sc-2-15",
    },
    {
        "prompt": "Write a Python function `solve(items)` using `echoledger` that records all `(k, v)` into `EchoBook('pos', scale=1)` and returns `len(b.positive_map())`.",
        "ref": "import echoledger\ndef solve(items):\n    b = echoledger.EchoBook('pos', scale=1)\n    for k, v in items:\n        b.record(k, v)\n    return len(b.positive_map())",
        "check": lambda ns: ns["solve"]([("a", -1), ("b", 0), ("c", 4), ("d", 2)]) == 2,
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that folds `EchoBook('u', 1).record('a', 3)` and `EchoBook('v', 1).record('b', 15)` with `owner='uv'` and returns `EchoAudit(m).set_cap(10).summary_pair(joiner=':')`.",
        "ref": "import echoledger\ndef solve():\n    m = echoledger.fold_books(echoledger.EchoBook('u', 1).record('a', 3), echoledger.EchoBook('v', 1).record('b', 15), owner='uv')\n    return echoledger.EchoAudit(m).set_cap(10).summary_pair(joiner=':')",
        "check": lambda ns: ns["solve"]() == ("uv:1:3", 3),
    },
    {
        "prompt": "Write a Python function `solve(vals)` using `echoledger` that applies `parity_wave(vals, offset=1)` twice and returns the resulting list.",
        "ref": "import echoledger\ndef solve(vals):\n    return echoledger.parity_wave(echoledger.parity_wave(vals, offset=1), offset=1)",
        "check": lambda ns: ns["solve"]([2, 5]) == [2, 5],
    },
    {
        "prompt": "Write a Python function `solve()` using `echoledger` that builds `EchoBook('t', scale=2).record('x', 4).record('y', 1)` and returns `EchoAudit(b).set_cap(5).summary_pair(joiner=':')[1]`.",
        "ref": "import echoledger\ndef solve():\n    b = echoledger.EchoBook('t', scale=2).record('x', 4).record('y', 1)\n    return echoledger.EchoAudit(b).set_cap(5).summary_pair(joiner=':')[1]",
        "check": lambda ns: ns["solve"]() == 2,
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `echoledger` that records `(k, v)` into `EchoBook('mix', scale=1)` and returns `(b.digest_line(joiner=':'), sum(b.positive_map().values()))`.",
        "ref": "import echoledger\ndef solve(pairs):\n    b = echoledger.EchoBook('mix', scale=1)\n    for k, v in pairs:\n        b.record(k, v)\n    return (b.digest_line(joiner=':'), sum(b.positive_map().values()))",
        "check": lambda ns: ns["solve"]([("a", -2), ("b", 5), ("c", 3)]) == ("mix:3:6", 8),
    },
]

VELOXRING_PRACTICE = [
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that creates `RingSlot('r0', stride=2).push_val(3).push_val(5)` and returns `r.ring_badge(delim='-')`.",
        "ref": "import veloxring\ndef solve():\n    return veloxring.RingSlot('r0', stride=2).push_val(3).push_val(5).ring_badge(delim='-')",
        "check": lambda ns: ns["solve"]() == "r0-2-16",
    },
    {
        "prompt": "Write a Python function `solve(nums, k)` using `veloxring` that pushes each item in `nums` into `RingSlot('w', stride=1)` and returns `r.top_window(k=k)`.",
        "ref": "import veloxring\ndef solve(nums, k):\n    r = veloxring.RingSlot('w', stride=1)\n    for v in nums:\n        r.push_val(v)\n    return r.top_window(k=k)",
        "check": lambda ns: ns["solve"]([4, 9, 2, 7], 2) == [9, 7],
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that creates `r1 = RingSlot('a', stride=2).push_val(1).push_val(4)` and `r2 = RingSlot('b', stride=1).push_val(5).push_val(2)`, zips them via `zip_rings(r1, r2, label='z')`, and returns `z.ring_badge(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    r1 = veloxring.RingSlot('a', stride=2).push_val(1).push_val(4)\n    r2 = veloxring.RingSlot('b', stride=1).push_val(5).push_val(2)\n    return veloxring.zip_rings(r1, r2, label='z').ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "z:2:17",
    },
    {
        "prompt": "Write a Python function `solve(seed, n)` using `veloxring` that returns `veloxring.stride_hops(seed, n, mult=2, mod_n=19)`.",
        "ref": "import veloxring\ndef solve(seed, n):\n    return veloxring.stride_hops(seed, n, mult=2, mod_n=19)",
        "check": lambda ns: ns["solve"](2, 4) == [2, 5, 11, 4],
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that builds `r = RingSlot('m', stride=2).push_val(1).push_val(4).push_val(3)` and returns `RingMeter(r).set_threshold(6).meter_pair(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    r = veloxring.RingSlot('m', stride=2).push_val(1).push_val(4).push_val(3)\n    return veloxring.RingMeter(r).set_threshold(6).meter_pair(delim=':')",
        "check": lambda ns: ns["solve"]() == ("m:2:14", 14),
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that pushes every value of `stride_hops(1, 4, mult=2, mod_n=15)` into `RingSlot('hp', stride=1)` and returns `r.ring_badge(delim='|')`.",
        "ref": "import veloxring\ndef solve():\n    r = veloxring.RingSlot('hp', stride=1)\n    for v in veloxring.stride_hops(1, 4, mult=2, mod_n=15):\n        r.push_val(v)\n    return r.ring_badge(delim='|')",
        "check": lambda ns: ns["solve"]() == "hp|4|11",
    },
    {
        "prompt": "Write a Python function `solve(nums, lo)` using `veloxring` that pushes `nums` into `RingSlot('f', stride=1)` and returns `RingMeter(r).set_threshold(lo).meter_pair(delim='/')`.",
        "ref": "import veloxring\ndef solve(nums, lo):\n    r = veloxring.RingSlot('f', stride=1)\n    for v in nums:\n        r.push_val(v)\n    return veloxring.RingMeter(r).set_threshold(lo).meter_pair(delim='/')",
        "check": lambda ns: ns["solve"]([2, 6, 9, 1], 6) == ("f/2/15", 15),
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that returns `veloxring.RingSlot('empty', stride=3).ring_badge(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    return veloxring.RingSlot('empty', stride=3).ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "empty:0:0",
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that zips `RingSlot('a', 1).push_val(2).push_val(9).push_val(1)` and `RingSlot('b', 1).push_val(3).push_val(1)` with `label='ab'` and returns `z.top_window(k=1)`.",
        "ref": "import veloxring\ndef solve():\n    r1 = veloxring.RingSlot('a', 1).push_val(2).push_val(9).push_val(1)\n    r2 = veloxring.RingSlot('b', 1).push_val(3).push_val(1)\n    return veloxring.zip_rings(r1, r2, label='ab').top_window(k=1)",
        "check": lambda ns: ns["solve"]() == [10],
    },
    {
        "prompt": "Write a Python function `solve(s)` using `veloxring` that creates `RingSlot('st', stride=s).push_val(2).push_val(5)` and returns `r.top_window(k=2)`.",
        "ref": "import veloxring\ndef solve(s):\n    return veloxring.RingSlot('st', stride=s).push_val(2).push_val(5).top_window(k=2)",
        "check": lambda ns: ns["solve"](3) == [15, 6],
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that returns `sum(veloxring.stride_hops(3, 3, mult=3, mod_n=11))`.",
        "ref": "import veloxring\ndef solve():\n    return sum(veloxring.stride_hops(3, 3, mult=3, mod_n=11))",
        "check": lambda ns: ns["solve"]() == 22,
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that zips `RingSlot('x', 2).push_val(2).push_val(5)` with `RingSlot('y', 1).push_val(1).push_val(2)` (`label='xy'`) and returns `RingMeter(z).set_threshold(8).meter_pair(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    z = veloxring.zip_rings(veloxring.RingSlot('x', 2).push_val(2).push_val(5), veloxring.RingSlot('y', 1).push_val(1).push_val(2), label='xy')\n    return veloxring.RingMeter(z).set_threshold(8).meter_pair(delim=':')",
        "check": lambda ns: ns["solve"]() == ("xy:1:12", 12),
    },
    {
        "prompt": "Write a Python function `solve(nums)` using `veloxring` that pushes `nums` into `RingSlot('q', stride=2)` and returns `sum(r.top_window(k=2))`.",
        "ref": "import veloxring\ndef solve(nums):\n    r = veloxring.RingSlot('q', stride=2)\n    for v in nums:\n        r.push_val(v)\n    return sum(r.top_window(k=2))",
        "check": lambda ns: ns["solve"]([1, 5, 3]) == 16,
    },
    {
        "prompt": "Write a Python function `solve()` using `veloxring` that creates `RingSlot('t', stride=1).push_val(4).push_val(9).push_val(6)` and returns `RingMeter(r).set_threshold(5).meter_pair(delim='#')[1]`.",
        "ref": "import veloxring\ndef solve():\n    r = veloxring.RingSlot('t', stride=1).push_val(4).push_val(9).push_val(6)\n    return veloxring.RingMeter(r).set_threshold(5).meter_pair(delim='#')[1]",
        "check": lambda ns: ns["solve"]() == 15,
    },
    {
        "prompt": "Write a Python function `solve(seed)` using `veloxring` that computes `h = stride_hops(seed, 5, mult=2, mod_n=13)` and returns `max(h)`.",
        "ref": "import veloxring\ndef solve(seed):\n    return max(veloxring.stride_hops(seed, 5, mult=2, mod_n=13))",
        "check": lambda ns: ns["solve"](1) == 7,
    },
    {
        "prompt": "Write a Python function `solve(nums)` using `veloxring` that pushes `nums` into `RingSlot('mix', stride=1)` and returns `(r.ring_badge(delim=':'), r.top_window(k=1)[0])`.",
        "ref": "import veloxring\ndef solve(nums):\n    r = veloxring.RingSlot('mix', stride=1)\n    for v in nums:\n        r.push_val(v)\n    return (r.ring_badge(delim=':'), r.top_window(k=1)[0])",
        "check": lambda ns: ns["solve"]([3, 8, 2]) == ("mix:3:13", 8),
    },
]

CRYPTONODE_PRACTICE = [
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that builds `NodeVault('n1', bias=2).mint('a', 3).mint('b', 4)` and returns `v.beacon_code(sep='/')`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.NodeVault('n1', bias=2).mint('a', 3).mint('b', 4).beacon_code(sep='/')",
        "check": lambda ns: ns["solve"]() == "n1/2/11",
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `cryptonode` that mints each `(k, p)` into `NodeVault('v', bias=1)` and returns `v.above_cut(cut=5)`.",
        "ref": "import cryptonode\ndef solve(pairs):\n    v = cryptonode.NodeVault('v', bias=1)\n    for k, p in pairs:\n        v.mint(k, p)\n    return v.above_cut(cut=5)",
        "check": lambda ns: ns["solve"]([("a", 2), ("b", 4), ("c", 6)]) == {"b": 5, "c": 7},
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that fuses `NodeVault('x', bias=1).mint('k', 2)` and `NodeVault('y', bias=2).mint('k', 3).mint('m', 1)` with `node_id='xy'` and returns `f.beacon_code(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    n1 = cryptonode.NodeVault('x', bias=1).mint('k', 2)\n    n2 = cryptonode.NodeVault('y', bias=2).mint('k', 3).mint('m', 1)\n    return cryptonode.fuse_nodes(n1, n2, node_id='xy').beacon_code(sep=':')",
        "check": lambda ns: ns["solve"]() == "xy:2:11",
    },
    {
        "prompt": "Write a Python function `solve(text)` using `cryptonode` that returns `cryptonode.hash_steps(text, salt=3, mod_m=31)`.",
        "ref": "import cryptonode\ndef solve(text):\n    return cryptonode.hash_steps(text, salt=3, mod_m=31)",
        "check": lambda ns: ns["solve"]("abc") == [3, 6, 9],
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that builds `v = NodeVault('g', bias=0).mint('a', 2).mint('b', 7).mint('c', 5)` and returns `NodeGuard(v).set_min(5).guard_tuple(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    v = cryptonode.NodeVault('g', bias=0).mint('a', 2).mint('b', 7).mint('c', 5)\n    return cryptonode.NodeGuard(v).set_min(5).guard_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("g:2:12", 12),
    },
    {
        "prompt": "Write a Python function `solve(text)` using `cryptonode` that computes `hs = hash_steps(text, salt=2, mod_m=20)`, mints `(f'h{i}', val)` into `NodeVault('hs', bias=0)`, and returns `v.beacon_code(sep='-')`.",
        "ref": "import cryptonode\ndef solve(text):\n    v = cryptonode.NodeVault('hs', bias=0)\n    for i, val in enumerate(cryptonode.hash_steps(text, salt=2, mod_m=20)):\n        v.mint(f'h{i}', val)\n    return v.beacon_code(sep='-')",
        "check": lambda ns: ns["solve"]("ab") == "hs-2-6",
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that returns `cryptonode.NodeVault('zero', bias=5).beacon_code(sep='|')`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.NodeVault('zero', bias=5).beacon_code(sep='|')",
        "check": lambda ns: ns["solve"]() == "zero|0|0",
    },
    {
        "prompt": "Write a Python function `solve(pairs, lo)` using `cryptonode` that mints `(k, p)` into `NodeVault('c', bias=0)` and returns `NodeGuard(v).set_min(lo).guard_tuple(sep='/')`.",
        "ref": "import cryptonode\ndef solve(pairs, lo):\n    v = cryptonode.NodeVault('c', bias=0)\n    for k, p in pairs:\n        v.mint(k, p)\n    return cryptonode.NodeGuard(v).set_min(lo).guard_tuple(sep='/')",
        "check": lambda ns: ns["solve"]([("a", 3), ("b", 8), ("c", 6)], 6) == ("c/2/14", 14),
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that mints `('a', 2)` twice into `NodeVault('dup', bias=3)` and returns `v.above_cut(cut=1)`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.NodeVault('dup', bias=3).mint('a', 2).mint('a', 2).above_cut(cut=1)",
        "check": lambda ns: ns["solve"]() == {"a": 10},
    },
    {
        "prompt": "Write a Python function `solve(text)` using `cryptonode` that returns `sum(cryptonode.hash_steps(text, salt=4, mod_m=15))`.",
        "ref": "import cryptonode\ndef solve(text):\n    return sum(cryptonode.hash_steps(text, salt=4, mod_m=15))",
        "check": lambda ns: ns["solve"]("a1b!") == 12,
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that fuses `NodeVault('p', 0).mint('a', 2)` and `NodeVault('q', 0).mint('b', 9)` (`node_id='pq'`) and returns `NodeGuard(f).set_min(5).guard_tuple(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    f = cryptonode.fuse_nodes(cryptonode.NodeVault('p', 0).mint('a', 2), cryptonode.NodeVault('q', 0).mint('b', 9), node_id='pq')\n    return cryptonode.NodeGuard(f).set_min(5).guard_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("pq:1:9", 9),
    },
    {
        "prompt": "Write a Python function `solve(b)` using `cryptonode` that builds `NodeVault('nb', bias=b).mint('x', 1).mint('y', 2)` and returns `v.beacon_code(sep=':')`.",
        "ref": "import cryptonode\ndef solve(b):\n    return cryptonode.NodeVault('nb', bias=b).mint('x', 1).mint('y', 2).beacon_code(sep=':')",
        "check": lambda ns: ns["solve"](4) == "nb:2:11",
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `cryptonode` that fuses `NodeVault('u', 1).mint('k', a)` and `NodeVault('v', 2).mint('k', b)` (`node_id='uv'`) and returns `f.above_cut(cut=1)['k']`.",
        "ref": "import cryptonode\ndef solve(a, b):\n    f = cryptonode.fuse_nodes(cryptonode.NodeVault('u', 1).mint('k', a), cryptonode.NodeVault('v', 2).mint('k', b), node_id='uv')\n    return f.above_cut(cut=1)['k']",
        "check": lambda ns: ns["solve"](3, 4) == 10,
    },
    {
        "prompt": "Write a Python function `solve()` using `cryptonode` that creates `NodeVault('t', bias=1).mint('a', 2).mint('b', 6)` and returns `NodeGuard(v).set_min(5).guard_tuple(sep='@')[1]`.",
        "ref": "import cryptonode\ndef solve():\n    v = cryptonode.NodeVault('t', bias=1).mint('a', 2).mint('b', 6)\n    return cryptonode.NodeGuard(v).set_min(5).guard_tuple(sep='@')[1]",
        "check": lambda ns: ns["solve"]() == 7,
    },
    {
        "prompt": "Write a Python function `solve(text)` using `cryptonode` that returns `len([x for x in cryptonode.hash_steps(text, salt=5, mod_m=17) if x >= 10])`.",
        "ref": "import cryptonode\ndef solve(text):\n    return len([x for x in cryptonode.hash_steps(text, salt=5, mod_m=17) if x >= 10])",
        "check": lambda ns: ns["solve"]("abc") == 2,
    },
    {
        "prompt": "Write a Python function `solve(pairs)` using `cryptonode` that mints `(k, p)` into `NodeVault('mix', bias=0)` and returns `(v.beacon_code(sep=':'), len(v.above_cut(cut=4)))`.",
        "ref": "import cryptonode\ndef solve(pairs):\n    v = cryptonode.NodeVault('mix', bias=0)\n    for k, p in pairs:\n        v.mint(k, p)\n    return (v.beacon_code(sep=':'), len(v.above_cut(cut=4)))",
        "check": lambda ns: ns["solve"]([("a", 2), ("b", 5), ("c", 4)]) == ("mix:3:11", 2),
    },
]

# ======================================================================================
# HELD-OUT SINGLE-LIBRARY TESTS (8 per library = 32 tests for Libs 5..8)
# ======================================================================================
PRISMGRID_HELD_OUT = [
    {
        "name": "PG1_paint_sig", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `PrismTile('px', weight=3).paint('g', 2).paint('a', 4)` and returns `t.chroma_sig(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.PrismTile('px', weight=3).paint('g', 2).paint('a', 4).chroma_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "px:a|g:18",
    },
    {
        "name": "PG2_band_totals_accum", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve(pairs)` using `prismgrid` that paints each `(ch, n)` into `PrismTile('bt', weight=2)` and returns `t.band_totals(floor=8)`.",
        "ref": "import prismgrid\ndef solve(pairs):\n    t = prismgrid.PrismTile('bt', weight=2)\n    for ch, n in pairs:\n        t.paint(ch, n)\n    return t.band_totals(floor=8)",
        "check": lambda ns: ns["solve"]([("r", 2), ("r", 3), ("b", 3), ("g", 4)]) == {"g": 8, "r": 10},
    },
    {
        "name": "PG3_merge_tiles_sig", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that merges `PrismTile('l', weight=2).paint('c', 3)` and `PrismTile('r', weight=3).paint('c', 1).paint('a', 2)` via `merge_tiles(..., tag='lr')` and returns `m.chroma_sig(sep='/')`.",
        "ref": "import prismgrid\ndef solve():\n    m = prismgrid.merge_tiles(prismgrid.PrismTile('l', weight=2).paint('c', 3), prismgrid.PrismTile('r', weight=3).paint('c', 1).paint('a', 2), tag='lr')\n    return m.chroma_sig(sep='/')",
        "check": lambda ns: ns["solve"]() == "lr/a|c/15",
    },
    {
        "name": "PG4_prism_ramp_wrap", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that returns `prismgrid.prism_ramp(5, 4, step=5, cap=12)`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.prism_ramp(5, 4, step=5, cap=12)",
        "check": lambda ns: ns["solve"]() == [5, 10, 3, 8],
    },
    {
        "name": "PG5_prism_view_clip", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that creates `t = PrismTile('pv', weight=3).paint('a', 1).paint('b', 3).paint('c', 2)`, wraps in `PrismView(t).clip_min(6)`, and returns `view_tuple(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    t = prismgrid.PrismTile('pv', weight=3).paint('a', 1).paint('b', 3).paint('c', 2)\n    return prismgrid.PrismView(t).clip_min(6).view_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("pv:2:15", 15),
    },
    {
        "name": "PG6_ramp_into_tile", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that generates `seq = prism_ramp(3, 3, step=4, cap=10)`, paints `(f'p{i}', v)` into `PrismTile('rp', weight=2)`, and returns `t.chroma_sig(sep='-')`.",
        "ref": "import prismgrid\ndef solve():\n    t = prismgrid.PrismTile('rp', weight=2)\n    for i, v in enumerate(prismgrid.prism_ramp(3, 3, step=4, cap=10)):\n        t.paint(f'p{i}', v)\n    return t.chroma_sig(sep='-')",
        "check": lambda ns: ns["solve"]() == "rp-p0|p1|p2-22",
    },
    {
        "name": "PG7_merge_then_view", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that merges `PrismTile('u', 2).paint('x', 2)` and `PrismTile('v', 1).paint('x', 3).paint('y', 10)` (`tag='uv'`), wraps in `PrismView(m).clip_min(8)`, and returns `view_tuple(sep='|')`.",
        "ref": "import prismgrid\ndef solve():\n    m = prismgrid.merge_tiles(prismgrid.PrismTile('u', 2).paint('x', 2), prismgrid.PrismTile('v', 1).paint('x', 3).paint('y', 10), tag='uv')\n    return prismgrid.PrismView(m).clip_min(8).view_tuple(sep='|')",
        "check": lambda ns: ns["solve"]() == ("uv|1|10", 10),
    },
    {
        "name": "PG8_empty_view_tuple", "libs": ("prismgrid",),
        "prompt": "Write a Python function `solve()` using `prismgrid` that builds `t = PrismTile('z', weight=1).paint('a', 2)` and returns `PrismView(t).clip_min(10).view_tuple(sep=':')`.",
        "ref": "import prismgrid\ndef solve():\n    return prismgrid.PrismView(prismgrid.PrismTile('z', weight=1).paint('a', 2)).clip_min(10).view_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("z:0:0", 0),
    },
]

ECHOLEDGER_HELD_OUT = [
    {
        "name": "EL1_book_digest", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that builds `EchoBook('bk', scale=3).record('a', 2).record('b', 4)` and returns `b.digest_line(joiner=':')`.",
        "ref": "import echoledger\ndef solve():\n    return echoledger.EchoBook('bk', scale=3).record('a', 2).record('b', 4).digest_line(joiner=':')",
        "check": lambda ns: ns["solve"]() == "bk:2:18",
    },
    {
        "name": "EL2_positive_map_net", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve(rows)` using `echoledger` that records `(k, v)` into `EchoBook('net', scale=2)` and returns `b.positive_map()`.",
        "ref": "import echoledger\ndef solve(rows):\n    b = echoledger.EchoBook('net', scale=2)\n    for k, v in rows:\n        b.record(k, v)\n    return b.positive_map()",
        "check": lambda ns: ns["solve"]([("x", 3), ("x", -4), ("y", 2), ("z", 0)]) == {"y": 4},
    },
    {
        "name": "EL3_fold_books_digest", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that folds `EchoBook('a', 2).record('k', 4)` and `EchoBook('b', 3).record('k', 1).record('m', 2)` (`owner='ab'`) and returns `m.digest_line(joiner='/')`.",
        "ref": "import echoledger\ndef solve():\n    m = echoledger.fold_books(echoledger.EchoBook('a', 2).record('k', 4), echoledger.EchoBook('b', 3).record('k', 1).record('m', 2), owner='ab')\n    return m.digest_line(joiner='/')",
        "check": lambda ns: ns["solve"]() == "ab/2/17",
    },
    {
        "name": "EL4_parity_wave_shift", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that returns `echoledger.parity_wave([3, 6, 7, 10], offset=3)`.",
        "ref": "import echoledger\ndef solve():\n    return echoledger.parity_wave([3, 6, 7, 10], offset=3)",
        "check": lambda ns: ns["solve"]() == [0, 9, 4, 13],
    },
    {
        "name": "EL5_audit_set_cap", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that builds `b = EchoBook('ea', scale=2).record('a', 2).record('b', 6).record('c', 3)` and returns `EchoAudit(b).set_cap(7).summary_pair(joiner=':')`.",
        "ref": "import echoledger\ndef solve():\n    b = echoledger.EchoBook('ea', scale=2).record('a', 2).record('b', 6).record('c', 3)\n    return echoledger.EchoAudit(b).set_cap(7).summary_pair(joiner=':')",
        "check": lambda ns: ns["solve"]() == ("ea:2:10", 10),
    },
    {
        "name": "EL6_wave_into_book", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that computes `w = parity_wave([2, 3, 6], offset=2)`, records `(f'e{i}', v)` into `EchoBook('wv', scale=1)`, and returns `b.digest_line(joiner='|')`.",
        "ref": "import echoledger\ndef solve():\n    b = echoledger.EchoBook('wv', scale=1)\n    for i, v in enumerate(echoledger.parity_wave([2, 3, 6], offset=2)):\n        b.record(f'e{i}', v)\n    return b.digest_line(joiner='|')",
        "check": lambda ns: ns["solve"]() == "wv|3|13",
    },
    {
        "name": "EL7_fold_then_audit", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that folds `EchoBook('p', 1).record('a', 4)` and `EchoBook('q', 1).record('a', 5).record('b', 12)` (`owner='pq'`) and returns `EchoAudit(m).set_cap(10).summary_pair(joiner='-')`.",
        "ref": "import echoledger\ndef solve():\n    m = echoledger.fold_books(echoledger.EchoBook('p', 1).record('a', 4), echoledger.EchoBook('q', 1).record('a', 5).record('b', 12), owner='pq')\n    return echoledger.EchoAudit(m).set_cap(10).summary_pair(joiner='-')",
        "check": lambda ns: ns["solve"]() == ("pq-1-9", 9),
    },
    {
        "name": "EL8_all_neg_positive_map", "libs": ("echoledger",),
        "prompt": "Write a Python function `solve()` using `echoledger` that creates `EchoBook('neg', scale=1).record('a', -5).record('b', 0)` and returns `(b.positive_map(), b.digest_line(joiner=':'))`.",
        "ref": "import echoledger\ndef solve():\n    b = echoledger.EchoBook('neg', scale=1).record('a', -5).record('b', 0)\n    return (b.positive_map(), b.digest_line(joiner=':'))",
        "check": lambda ns: ns["solve"]() == ({}, "neg:2:-5"),
    },
]

VELOXRING_HELD_OUT = [
    {
        "name": "VR1_push_badge", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that creates `RingSlot('vr', stride=3).push_val(2).push_val(4).push_val(1)` and returns `r.ring_badge(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    return veloxring.RingSlot('vr', stride=3).push_val(2).push_val(4).push_val(1).ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "vr:3:21",
    },
    {
        "name": "VR2_top_window_scaled", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve(nums)` using `veloxring` that pushes each item in `nums` into `RingSlot('tw', stride=2)` and returns `r.top_window(k=3)`.",
        "ref": "import veloxring\ndef solve(nums):\n    r = veloxring.RingSlot('tw', stride=2)\n    for v in nums:\n        r.push_val(v)\n    return r.top_window(k=3)",
        "check": lambda ns: ns["solve"]([2, 7, 1, 5]) == [14, 10, 4],
    },
    {
        "name": "VR3_zip_rings_badge", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that zips `RingSlot('a', 2).push_val(3).push_val(1)` and `RingSlot('b', 3).push_val(2).push_val(4)` with `label='ab'` and returns `z.ring_badge(delim='/')`.",
        "ref": "import veloxring\ndef solve():\n    z = veloxring.zip_rings(veloxring.RingSlot('a', 2).push_val(3).push_val(1), veloxring.RingSlot('b', 3).push_val(2).push_val(4), label='ab')\n    return z.ring_badge(delim='/')",
        "check": lambda ns: ns["solve"]() == "ab/2/26",
    },
    {
        "name": "VR4_stride_hops_seq", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that returns `veloxring.stride_hops(4, 4, mult=3, mod_n=17)`.",
        "ref": "import veloxring\ndef solve():\n    return veloxring.stride_hops(4, 4, mult=3, mod_n=17)",
        "check": lambda ns: ns["solve"]() == [4, 13, 6, 2],
    },
    {
        "name": "VR5_ring_meter_thresh", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that builds `r = RingSlot('rm', stride=2).push_val(2).push_val(5).push_val(3)` and returns `RingMeter(r).set_threshold(6).meter_pair(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    r = veloxring.RingSlot('rm', stride=2).push_val(2).push_val(5).push_val(3)\n    return veloxring.RingMeter(r).set_threshold(6).meter_pair(delim=':')",
        "check": lambda ns: ns["solve"]() == ("rm:2:16", 16),
    },
    {
        "name": "VR6_hops_into_ring", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that pushes every item of `stride_hops(2, 3, mult=2, mod_n=11)` into `RingSlot('hr', stride=2)` and returns `r.ring_badge(delim='-')`.",
        "ref": "import veloxring\ndef solve():\n    r = veloxring.RingSlot('hr', stride=2)\n    for v in veloxring.stride_hops(2, 3, mult=2, mod_n=11):\n        r.push_val(v)\n    return r.ring_badge(delim='-')",
        "check": lambda ns: ns["solve"]() == "hr-3-14",
    },
    {
        "name": "VR7_zip_then_meter", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that zips `RingSlot('p', 1).push_val(2).push_val(7)` and `RingSlot('q', 1).push_val(1).push_val(5)` (`label='pq'`) and returns `RingMeter(z).set_threshold(10).meter_pair(delim='|')`.",
        "ref": "import veloxring\ndef solve():\n    z = veloxring.zip_rings(veloxring.RingSlot('p', 1).push_val(2).push_val(7), veloxring.RingSlot('q', 1).push_val(1).push_val(5), label='pq')\n    return veloxring.RingMeter(z).set_threshold(10).meter_pair(delim='|')",
        "check": lambda ns: ns["solve"]() == ("pq|1|12", 12),
    },
    {
        "name": "VR8_meter_no_match", "libs": ("veloxring",),
        "prompt": "Write a Python function `solve()` using `veloxring` that creates `r = RingSlot('nm', stride=1).push_val(2).push_val(4)` and returns `RingMeter(r).set_threshold(10).meter_pair(delim=':')`.",
        "ref": "import veloxring\ndef solve():\n    return veloxring.RingMeter(veloxring.RingSlot('nm', stride=1).push_val(2).push_val(4)).set_threshold(10).meter_pair(delim=':')",
        "check": lambda ns: ns["solve"]() == ("nm:0:0", 0),
    },
]

CRYPTONODE_HELD_OUT = [
    {
        "name": "CN1_mint_beacon", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that builds `NodeVault('cn', bias=3).mint('x', 2).mint('y', 5)` and returns `v.beacon_code(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.NodeVault('cn', bias=3).mint('x', 2).mint('y', 5).beacon_code(sep=':')",
        "check": lambda ns: ns["solve"]() == "cn:2:13",
    },
    {
        "name": "CN2_above_cut_multi", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve(pairs)` using `cryptonode` that mints each `(k, p)` into `NodeVault('ac', bias=2)` and returns `v.above_cut(cut=6)`.",
        "ref": "import cryptonode\ndef solve(pairs):\n    v = cryptonode.NodeVault('ac', bias=2)\n    for k, p in pairs:\n        v.mint(k, p)\n    return v.above_cut(cut=6)",
        "check": lambda ns: ns["solve"]([("a", 2), ("b", 4), ("a", 1)]) == {"a": 7, "b": 6},
    },
    {
        "name": "CN3_fuse_nodes_beacon", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that fuses `NodeVault('a', 2).mint('k', 3)` and `NodeVault('b', 1).mint('k', 4).mint('m', 5)` (`node_id='ab'`) and returns `f.beacon_code(sep='/')`.",
        "ref": "import cryptonode\ndef solve():\n    f = cryptonode.fuse_nodes(cryptonode.NodeVault('a', 2).mint('k', 3), cryptonode.NodeVault('b', 1).mint('k', 4).mint('m', 5), node_id='ab')\n    return f.beacon_code(sep='/')",
        "check": lambda ns: ns["solve"]() == "ab/2/16",
    },
    {
        "name": "CN4_hash_steps_alpha", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that returns `cryptonode.hash_steps('ace', salt=4, mod_m=17)`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.hash_steps('ace', salt=4, mod_m=17)",
        "check": lambda ns: ns["solve"]() == [4, 12, 3],
    },
    {
        "name": "CN5_node_guard_min", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that builds `v = NodeVault('ng', bias=1).mint('a', 2).mint('b', 6).mint('c', 4)` and returns `NodeGuard(v).set_min(5).guard_tuple(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    v = cryptonode.NodeVault('ng', bias=1).mint('a', 2).mint('b', 6).mint('c', 4)\n    return cryptonode.NodeGuard(v).set_min(5).guard_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("ng:2:12", 12),
    },
    {
        "name": "CN6_hash_into_vault", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that computes `hs = hash_steps('bd', salt=3, mod_m=20)`, mints `(f'c{i}', val)` into `NodeVault('hv', bias=1)`, and returns `v.beacon_code(sep='-')`.",
        "ref": "import cryptonode\ndef solve():\n    v = cryptonode.NodeVault('hv', bias=1)\n    for i, val in enumerate(cryptonode.hash_steps('bd', salt=3, mod_m=20)):\n        v.mint(f'c{i}', val)\n    return v.beacon_code(sep='-')",
        "check": lambda ns: ns["solve"]() == "hv-2-20",
    },
    {
        "name": "CN7_fuse_then_guard", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that fuses `NodeVault('l', 0).mint('a', 3)` and `NodeVault('r', 0).mint('a', 4).mint('b', 2)` (`node_id='lr'`) and returns `NodeGuard(f).set_min(5).guard_tuple(sep='|')`.",
        "ref": "import cryptonode\ndef solve():\n    f = cryptonode.fuse_nodes(cryptonode.NodeVault('l', 0).mint('a', 3), cryptonode.NodeVault('r', 0).mint('a', 4).mint('b', 2), node_id='lr')\n    return cryptonode.NodeGuard(f).set_min(5).guard_tuple(sep='|')",
        "check": lambda ns: ns["solve"]() == ("lr|1|7", 7),
    },
    {
        "name": "CN8_guard_no_match", "libs": ("cryptonode",),
        "prompt": "Write a Python function `solve()` using `cryptonode` that creates `v = NodeVault('lo', bias=0).mint('a', 2)` and returns `NodeGuard(v).set_min(9).guard_tuple(sep=':')`.",
        "ref": "import cryptonode\ndef solve():\n    return cryptonode.NodeGuard(cryptonode.NodeVault('lo', bias=0).mint('a', 2)).set_min(9).guard_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("lo:0:0", 0),
    },
]

# ======================================================================================
# 16 NEW MULTI-LIBRARY ZERO-SHOT CROSS TESTS FOR N = 8
# (Pairs inside 5..8, Cross-halves 1..4 x 5..8, 4-Way 5..8, AND 8-WAY ALL-8-CARTRIDGES!)
# ======================================================================================
MULTI_8LIB_CROSS_TESTS = [
    # --- Pairs within Libs 5..8 (6 pairs) ---
    {
        "name": "X8_01_pg_ramp_to_el_book", "libs": ("prismgrid", "echoledger"),
        "prompt": "Write a Python function `solve()` using BOTH `prismgrid` and `echoledger`. Compute `seq = prismgrid.prism_ramp(2, 3, step=3, cap=10)`, record `(f'r{i}', v)` into `echoledger.EchoBook('pe', scale=2)`, and return `b.digest_line(joiner=':')`.",
        "ref": "import prismgrid, echoledger\ndef solve():\n    b = echoledger.EchoBook('pe', scale=2)\n    for i, v in enumerate(prismgrid.prism_ramp(2, 3, step=3, cap=10)):\n        b.record(f'r{i}', v)\n    return b.digest_line(joiner=':')",
        "check": lambda ns: ns["solve"]() == "pe:3:30",
    },
    {
        "name": "X8_02_el_wave_to_vr_ring", "libs": ("echoledger", "veloxring"),
        "prompt": "Write a Python function `solve()` using BOTH `echoledger` and `veloxring`. Compute `w = echoledger.parity_wave([2, 5, 8], offset=1)`, push each value into `veloxring.RingSlot('ev', stride=2)`, and return `r.ring_badge(delim='-')`.",
        "ref": "import echoledger, veloxring\ndef solve():\n    r = veloxring.RingSlot('ev', stride=2)\n    for v in echoledger.parity_wave([2, 5, 8], offset=1):\n        r.push_val(v)\n    return r.ring_badge(delim='-')",
        "check": lambda ns: ns["solve"]() == "ev-3-32",
    },
    {
        "name": "X8_03_vr_hops_to_cn_vault", "libs": ("veloxring", "cryptonode"),
        "prompt": "Write a Python function `solve()` using BOTH `veloxring` and `cryptonode`. Compute `hs = veloxring.stride_hops(1, 3, mult=2, mod_n=15)`, mint `(f's{i}', v)` into `cryptonode.NodeVault('vc', bias=1)`, and return `v.beacon_code(sep='/')`.",
        "ref": "import veloxring, cryptonode\ndef solve():\n    nv = cryptonode.NodeVault('vc', bias=1)\n    for i, val in enumerate(veloxring.stride_hops(1, 3, mult=2, mod_n=15)):\n        nv.mint(f's{i}', val)\n    return nv.beacon_code(sep='/')",
        "check": lambda ns: ns["solve"]() == "vc/3/14",
    },
    {
        "name": "X8_04_cn_hash_to_pg_tile", "libs": ("cryptonode", "prismgrid"),
        "prompt": "Write a Python function `solve()` using BOTH `cryptonode` and `prismgrid`. Compute `hs = cryptonode.hash_steps('ab', salt=3, mod_m=20)`, paint `(f'c{i}', val)` into `prismgrid.PrismTile('cp', weight=2)`, and return `t.chroma_sig(sep=':')`.",
        "ref": "import cryptonode, prismgrid\ndef solve():\n    t = prismgrid.PrismTile('cp', weight=2)\n    for i, val in enumerate(cryptonode.hash_steps('ab', salt=3, mod_m=20)):\n        t.paint(f'c{i}', val)\n    return t.chroma_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "cp:c0|c1:18",
    },
    {
        "name": "X8_05_pg_view_to_vr_ring", "libs": ("prismgrid", "veloxring"),
        "prompt": "Write a Python function `solve()` using BOTH `prismgrid` and `veloxring`. Create `t = prismgrid.PrismTile('pv', weight=2).paint('a', 1).paint('b', 4)`, get `_, tot = prismgrid.PrismView(t).clip_min(5).view_tuple()`, push `tot` into `veloxring.RingSlot('r', stride=1)`, and return `r.ring_badge(delim=':')`.",
        "ref": "import prismgrid, veloxring\ndef solve():\n    t = prismgrid.PrismTile('pv', weight=2).paint('a', 1).paint('b', 4)\n    _, tot = prismgrid.PrismView(t).clip_min(5).view_tuple()\n    return veloxring.RingSlot('r', stride=1).push_val(tot).ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "r:1:8",
    },
    {
        "name": "X8_06_el_audit_to_cn_guard", "libs": ("echoledger", "cryptonode"),
        "prompt": "Write a Python function `solve()` using BOTH `echoledger` and `cryptonode`. Build `b = echoledger.EchoBook('e', scale=1).record('a', 4).record('b', 12)`, get `_, kept = echoledger.EchoAudit(b).set_cap(8).summary_pair()`, mint `('k', kept)` into `cryptonode.NodeVault('c', bias=2)`, and return `cryptonode.NodeGuard(v).set_min(5).guard_tuple(sep=':')`.",
        "ref": "import echoledger, cryptonode\ndef solve():\n    b = echoledger.EchoBook('e', scale=1).record('a', 4).record('b', 12)\n    _, kept = echoledger.EchoAudit(b).set_cap(8).summary_pair()\n    v = cryptonode.NodeVault('c', bias=2).mint('k', kept)\n    return cryptonode.NodeGuard(v).set_min(5).guard_tuple(sep=':')",
        "check": lambda ns: ns["solve"]() == ("c:1:6", 6),
    },
    # --- Cross-Halves connecting Libs 1..4 <-> Libs 5..8 (6 pairs) ---
    {
        "name": "X8_07_cf_pulse_to_pg_tile", "libs": ("chronoforge", "prismgrid"),
        "prompt": "Write a Python function `solve()` using BOTH `chronoforge` and `prismgrid`. Compute `nums = chronoforge.pulse_series(2, 3, mod_ring=20)`, paint `(f'n{i}', v)` into `prismgrid.PrismTile('cfp', weight=1)`, and return `t.chroma_sig(sep=':')`.",
        "ref": "import chronoforge, prismgrid\ndef solve():\n    t = prismgrid.PrismTile('cfp', weight=1)\n    for i, v in enumerate(chronoforge.pulse_series(2, 3, mod_ring=20)):\n        t.paint(f'n{i}', v)\n    return t.chroma_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "cfp:n0|n1|n2:11",
    },
    {
        "name": "X8_08_vf_deltas_to_el_book", "libs": ("vectraflow", "echoledger"),
        "prompt": "Write a Python function `solve()` using BOTH `vectraflow` and `echoledger`. Compute `ds = vectraflow.drift_deltas([1.0, 4.0, 9.0], step_bias=0.0)`, record `(f'd{i}', int(v))` into `echoledger.EchoBook('vel', scale=2)`, and return `b.digest_line(joiner=':')`.",
        "ref": "import vectraflow, echoledger\ndef solve():\n    b = echoledger.EchoBook('vel', scale=2)\n    for i, v in enumerate(vectraflow.drift_deltas([1.0, 4.0, 9.0], step_bias=0.0)):\n        b.record(f'd{i}', int(v))\n    return b.digest_line(joiner=':')",
        "check": lambda ns: ns["solve"]() == "vel:2:16",
    },
    {
        "name": "X8_09_gl_cipher_to_cn_hash", "libs": ("glyphloom", "cryptonode"),
        "prompt": "Write a Python function `solve()` using BOTH `glyphloom` and `cryptonode`. Compute `ch = glyphloom.shift_cipher('ab', step=1, mod=26)` and return `cryptonode.hash_steps(ch, salt=2, mod_m=20)`.",
        "ref": "import glyphloom, cryptonode\ndef solve():\n    return cryptonode.hash_steps(glyphloom.shift_cipher('ab', step=1, mod=26), salt=2, mod_m=20)",
        "check": lambda ns: ns["solve"]() == [4, 6],
    },
    {
        "name": "X8_10_qf_decay_to_vr_ring", "libs": ("quantaflux", "veloxring"),
        "prompt": "Write a Python function `solve()` using BOTH `quantaflux` and `veloxring`. Compute `seq = quantaflux.decay_hops(8.0, 3, ratio=0.5)`, push `int(v)` for each `v in seq` into `veloxring.RingSlot('qvr', stride=1)`, and return `r.ring_badge(delim=':')`.",
        "ref": "import quantaflux, veloxring\ndef solve():\n    r = veloxring.RingSlot('qvr', stride=1)\n    for v in quantaflux.decay_hops(8.0, 3, ratio=0.5):\n        r.push_val(int(v))\n    return r.ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "qvr:3:14",
    },
    {
        "name": "X8_11_vr_hops_to_cf_vault", "libs": ("veloxring", "chronoforge"),
        "prompt": "Write a Python function `solve()` using BOTH `veloxring` and `chronoforge`. Compute `hs = veloxring.stride_hops(2, 2, mult=2, mod_n=19)`, inscribe `(f'h{i}', float(v))` into `chronoforge.ForgeVault('vr', stride=1)`, and return `v.checksum_sig(sep=':')`.",
        "ref": "import veloxring, chronoforge\ndef solve():\n    fv = chronoforge.ForgeVault('vr', stride=1)\n    for i, val in enumerate(veloxring.stride_hops(2, 2, mult=2, mod_n=19)):\n        fv.inscribe(f'h{i}', float(val))\n    return fv.checksum_sig(sep=':')",
        "check": lambda ns: ns["solve"]() == "vr:h0|h1:7",
    },
    {
        "name": "X8_12_cn_hash_to_vf_grid", "libs": ("cryptonode", "vectraflow"),
        "prompt": "Write a Python function `solve()` using BOTH `cryptonode` and `vectraflow`. Compute `hs = cryptonode.hash_steps('ab', salt=2, mod_m=20)`, push `float(x)` for each `x in hs` into `vectraflow.SignalGrid('cn', gain=2.0)`, and return `g.energy_tag(delim=':')`.",
        "ref": "import cryptonode, vectraflow\ndef solve():\n    g = vectraflow.SignalGrid('cn', gain=2.0)\n    for x in cryptonode.hash_steps('ab', salt=2, mod_m=20):\n        g.push(float(x))\n    return g.energy_tag(delim=':')",
        "check": lambda ns: ns["solve"]() == "cn:2:12",
    },
    # --- 3-Way, 4-Way & 8-WAY FULL-STACK Synthesis Tests! (4 tests) ---
    {
        "name": "X8_13_3way_pg_el_vr", "libs": ("prismgrid", "echoledger", "veloxring"),
        "prompt": "Write a Python function `solve()` using `prismgrid`, `echoledger`, AND `veloxring`. 1) `r = prismgrid.prism_ramp(1, 2, step=3, cap=10)`; 2) `w = echoledger.parity_wave(r, offset=1)`; 3) push each `v in w` into `veloxring.RingSlot('tri', stride=1)` and return `s.ring_badge(delim=':')`.",
        "ref": "import prismgrid, echoledger, veloxring\ndef solve():\n    w = echoledger.parity_wave(prismgrid.prism_ramp(1, 2, step=3, cap=10), offset=1)\n    s = veloxring.RingSlot('tri', stride=1)\n    for v in w:\n        s.push_val(v)\n    return s.ring_badge(delim=':')",
        "check": lambda ns: ns["solve"]() == "tri:2:5",
    },
    {
        "name": "X8_14_4way_libs5to8", "libs": ("prismgrid", "echoledger", "veloxring", "cryptonode"),
        "prompt": "Write a Python function `solve()` using ALL FOUR of `prismgrid`, `echoledger`, `veloxring`, and `cryptonode`. 1) `r = prismgrid.prism_ramp(2, 2, step=2, cap=10)`; 2) `w = echoledger.parity_wave(r, offset=1)`; 3) push `w` into `veloxring.RingSlot('q', stride=1)` and get `top1 = s.top_window(k=1)[0]`; 4) mint `('top', top1)` into `cryptonode.NodeVault('n4', bias=1)` and return `v.beacon_code(sep=':')`.",
        "ref": "import prismgrid, echoledger, veloxring, cryptonode\ndef solve():\n    w = echoledger.parity_wave(prismgrid.prism_ramp(2, 2, step=2, cap=10), offset=1)\n    s = veloxring.RingSlot('q', stride=1)\n    for x in w:\n        s.push_val(x)\n    return cryptonode.NodeVault('n4', bias=1).mint('top', s.top_window(k=1)[0]).beacon_code(sep=':')",
        "check": lambda ns: ns["solve"]() == "n4:1:6",
    },
    {
        "name": "X8_15_4way_cross_halves", "libs": ("chronoforge", "glyphloom", "echoledger", "cryptonode"),
        "prompt": "Write a Python function `solve()` using `chronoforge`, `glyphloom`, `echoledger`, AND `cryptonode`. 1) `ch = glyphloom.shift_cipher('a', step=1, mod=26)`; 2) `p = chronoforge.pulse_series(2, 2, mod_ring=20)`; 3) `w = echoledger.parity_wave(p, offset=1)`; 4) mint `(ch, sum(w))` into `cryptonode.NodeVault(ch, bias=0)` and return `v.beacon_code(sep=':')`.",
        "ref": "import chronoforge, glyphloom, echoledger, cryptonode\ndef solve():\n    ch = glyphloom.shift_cipher('a', step=1, mod=26)\n    w = echoledger.parity_wave(chronoforge.pulse_series(2, 2, mod_ring=20), offset=1)\n    return cryptonode.NodeVault(ch, bias=0).mint(ch, sum(w)).beacon_code(sep=':')",
        "check": lambda ns: ns["solve"]() == "b:1:9",
    },
    {
        "name": "X8_16_8WAY_ALL_EIGHT_CARTRIDGES",
        "libs": ("chronoforge", "vectraflow", "glyphloom", "quantaflux", "prismgrid", "echoledger", "veloxring", "cryptonode"),
        "prompt": (
            "Write a Python function `solve()` using ALL EIGHT libraries "
            "(`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`, `prismgrid`, `echoledger`, `veloxring`, `cryptonode`). "
            "1) `ch = glyphloom.shift_cipher('a', step=1, mod=26)`; "
            "2) `p = chronoforge.pulse_series(2, 2, mod_ring=20)`; "
            "3) `d = vectraflow.drift_deltas(p, step_bias=0.0)[0]`; "
            "4) `q = quantaflux.decay_hops(4.0, 2, ratio=0.5)[1]`; "
            "5) `pr = prismgrid.prism_ramp(1, 2, step=2, cap=10)[1]`; "
            "6) `ew = echoledger.parity_wave([int(d), int(q), pr], offset=1)`; "
            "7) push every item in `ew` into `veloxring.RingSlot(ch, stride=1)` and take `top1 = r.top_window(k=1)[0]`; "
            "8) mint `(ch, top1)` into `cryptonode.NodeVault(ch, bias=1)` and return `v.beacon_code(sep=':')`."
        ),
        "ref": (
            "import chronoforge, vectraflow, glyphloom, quantaflux, prismgrid, echoledger, veloxring, cryptonode\n"
            "def solve():\n"
            "    ch = glyphloom.shift_cipher('a', step=1, mod=26)\n"
            "    p = chronoforge.pulse_series(2, 2, mod_ring=20)\n"
            "    d = vectraflow.drift_deltas(p, step_bias=0.0)[0]\n"
            "    q = quantaflux.decay_hops(4.0, 2, ratio=0.5)[1]\n"
            "    pr = prismgrid.prism_ramp(1, 2, step=2, cap=10)[1]\n"
            "    ew = echoledger.parity_wave([int(d), int(q), pr], offset=1)\n"
            "    r = veloxring.RingSlot(ch, stride=1)\n"
            "    for x in ew:\n"
            "        r.push_val(x)\n"
            "    return cryptonode.NodeVault(ch, bias=1).mint(ch, r.top_window(k=1)[0]).beacon_code(sep=':')"
        ),
        "check": lambda ns: ns["solve"]() == "b:1:5",
    },
]
