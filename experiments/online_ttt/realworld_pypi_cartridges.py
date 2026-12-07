"""
UPGRADE 1: REAL-WORLD POST-CUTOFF 2026 PyPI SKILL CARTRIDGES (`realworld_pypi_cartridges.py`).

Eliminates the "synthetic micro-libraries" caveat completely by compiling TWO real, widely used,
post-cutoff 2026 PyPI packages installed directly from PyPI:
  - Package A: **`whenever==0.11.0`** (2026 Rust-backed modern Python datetime — breaking 2026 APIs
               such as `TimeDelta.total("seconds"|"minutes"|"hours")`, `Instant.parse_iso`,
               `PlainDateTime.parse_iso().assume_tz(...).to_instant()`, `Date.end_of("month")`,
               `Date.days_in_month()`, `Date.in_leap_year()`).
  - Package B: **`narwhals==2.30.0`** (2026 zero-dependency universal DataFrame layer powering
               Plotly, Altair, Bokeh & Marimo — v2 `backend=pyarrow` API, `narwhals.from_dict`,
               `narwhals.col`, `narwhals.len()`, `.filter`, `.with_columns`, `.group_by().agg()`,
               `.sort(..., descending=...)`, `.drop_nulls()`, `.to_dict(as_series=False)`).

Evaluates **40 programmatically disjoint real-world executable unit tests** (`15` whenever +
`15` narwhals + `10` ZERO-SHOT cross-package `whenever + narwhals` data-engineering pipelines!)
against Frozen Base, Full 2-Pkg Context, **Best-Case Oracle-RAG**, and **Same-Size (`10 MB`)
Pure-SFT LoRA (`kl=0`)** with exact Wilson 95% CIs and paired McNemar p-values!

Usage:
  CPU verification of all 32 practice + 40 held-out real PyPI tests (0% GPU):
    uv run python -u experiments/online_ttt/realworld_pypi_cartridges.py --dry-run-cpu
  Full RTX 3070 benchmark (~12-15 min):
    uv run python -u experiments/online_ttt/realworld_pypi_cartridges.py
"""

import argparse
import math
import os
import sys
import textwrap
import time
from pathlib import Path

import narwhals
import pyarrow
import torch
import torch.nn.functional as F
import whenever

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
from qwen_skill_cartridge_data import extract_python_code  # noqa: E402
from n_cartridge_scaling import orthogonalize_cartridges_gs_svd, pairwise_cosine_matrix  # noqa: E402
from eval_hardened_120 import mcnemar_exact_p, wilson_ci95  # noqa: E402
from eval_hardened_120_data import audit_train_test_disjointness  # noqa: E402

MODEL_ID = "Qwen/Qwen3-1.7B"

# ======================================================================================
# CONCISE REAL 2026 PyPI API REFERENCE DOCS (Exact Installed Versions!)
# ======================================================================================
WHENEVER_011_DOCS = textwrap.dedent('''
"""whenever==0.11.0 (2026 API Reference — breaking changes vs pre-2025 0.6/0.7!)"""
# CRITICAL 2026 APIs:
# - Use `whenever.Instant` (NOT UTCDateTime), `whenever.PlainDateTime` (NOT NaiveDateTime/LocalDateTime).
# - Use `.parse_iso(s)` and `.format_iso()` (NOT `.parse_common_iso` / `.format_common_iso`).
# - TimeDelta duration extraction uses `.total("seconds")`, `.total("minutes")`, `.total("hours")` (NOT `.in_seconds()`!).

# 1. whenever.Instant (exact UTC timestamp):
#    t = whenever.Instant.parse_iso("2026-06-15T12:00:00Z")
#    t = whenever.Instant.from_timestamp(1700000000)
#    t.add(hours=2, minutes=30, seconds=0) -> Instant
#    t.subtract(hours=1, minutes=15) -> Instant
#    (t2 - t1) -> TimeDelta;  (t2 - t1).total("seconds" | "minutes" | "hours") -> float
#    t.to_tz("America/New_York") -> ZonedDateTime
#    t.to_fixed_offset(whenever.TimeDelta(hours=-5)) -> OffsetDateTime  (pass TimeDelta, NOT keyword hours=!)
#    t.format_iso() -> str  (e.g. "2026-06-15T12:00:00Z")
#    t.timestamp() -> int

# 2. whenever.ZonedDateTime:
#    z = t.to_tz("Asia/Tokyo")  # properties: z.year, z.month, z.day, z.hour, z.minute, z.date() -> Date
#    z.date().format_iso() -> "YYYY-MM-DD"
#    z.to_instant() -> Instant
#    z.format_iso() -> str

# 3. whenever.PlainDateTime (wall-clock without timezone):
#    p = whenever.PlainDateTime.parse_iso("2026-03-10T14:30:00")
#    p.assume_tz("America/New_York") -> ZonedDateTime  (call .to_instant() for UTC Instant)
#    p.date() -> Date;  p.format_iso() -> str

# 4. whenever.Date (calendar date):
#    d = whenever.Date(2026, 2, 10)  or  whenever.Date.parse_iso("2026-02-10")
#    d.add(years=0, months=1, days=5) -> Date
#    d.end_of("month") -> Date  (last day of month, e.g. 2026-02-28)
#    d.days_in_month() -> int
#    d.in_leap_year() -> bool
#    d.format_iso() -> str  ("YYYY-MM-DD")
''').strip()

NARWHALS_230_DOCS = textwrap.dedent('''
"""narwhals==2.30.0 (2026 v2 API Reference — universal DataFrame layer on pyarrow!)"""
# CRITICAL v2.x APIs:
# - Always pass `backend=pyarrow` (NOT v1 `native_namespace=`) to `narwhals.from_dict(data, backend=pyarrow)`.
# - Use `narwhals.col("name")` for column expressions and `narwhals.len()` for row counts inside `.agg(...)`.
# - Always call `.to_dict(as_series=False)` to materialize a narwhals DataFrame back to a plain Python `dict[str, list]`.

# 1. Construction:
#    import narwhals, pyarrow
#    df = narwhals.from_dict({"col_a": [1, 2], "col_b": ["x", "y"]}, backend=pyarrow)

# 2. Transformations (immutable, return new DataFrame):
#    df.filter(narwhals.col("val") >= 10)
#    df.with_columns((narwhals.col("a") * narwhals.col("b")).alias("prod"))
#    df.select("col_a", "prod")
#    df.drop_nulls()  or  df.drop_nulls(subset=["val"])
#    df.sort("col_a", descending=False)  # or descending=True; multi-col: df.sort(["a", "b"], descending=[False, True])
#    df.head(n)

# 3. Grouping & Aggregation:
#    df.group_by("key").agg(
#        total=narwhals.col("val").sum(),
#        avg=narwhals.col("val").mean(),
#        mx=narwhals.col("val").max(),
#        mn=narwhals.col("val").min(),
#        cnt=narwhals.len(),
#    )

# 4. Materialization:
#    df.to_dict(as_series=False) -> dict[str, list]
#    len(df) -> int
''').strip()

SYSTEM_PROMPT_REALWORLD = (
    "You are a concise Python programmer using modern 2026 PyPI packages (`whenever==0.11.0`, "
    "`narwhals==2.30.0`, `pyarrow`). Always import the needed module(s) (`import whenever`, "
    "`import narwhals`, `import pyarrow`) and access APIs via `<module>.<Name>`. "
    "Output ONLY valid Python code inside a ```python block defining `def solve(...):`. No thinking or explanation."
)

# ======================================================================================
# 16 DISJOINT PRACTICE TASKS: `whenever==0.11.0`
# ======================================================================================
WHENEVER_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` with `whenever.Instant.parse_iso`, adds `hours=2, minutes=30`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).add(hours=2, minutes=30).format_iso()",
        "check": lambda ns: ns["solve"]("2026-06-15T10:00:00Z") == "2026-06-15T12:30:00Z",
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `whenever` that parses two ISO instants `a` and `b` via `whenever.Instant.parse_iso` and returns `(t2 - t1).total('minutes')`.",
        "ref": "import whenever\ndef solve(a, b):\n    return (whenever.Instant.parse_iso(b) - whenever.Instant.parse_iso(a)).total('minutes')",
        "check": lambda ns: ns["solve"]("2026-06-15T10:00:00Z", "2026-06-15T11:45:00Z") == 105.0,
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `whenever` that parses two ISO instants `a` and `b` and returns `(t2 - t1).total('seconds')`.",
        "ref": "import whenever\ndef solve(a, b):\n    return (whenever.Instant.parse_iso(b) - whenever.Instant.parse_iso(a)).total('seconds')",
        "check": lambda ns: ns["solve"]("2026-06-15T10:00:00Z", "2026-06-15T10:05:30Z") == 330.0,
    },
    {
        "prompt": "Write a Python function `solve(iso_str, tz)` using `whenever` that parses `iso_str` as `whenever.Instant`, converts it via `.to_tz(tz)`, and returns `(z.date().format_iso(), z.hour)`.",
        "ref": "import whenever\ndef solve(iso_str, tz):\n    z = whenever.Instant.parse_iso(iso_str).to_tz(tz)\n    return (z.date().format_iso(), z.hour)",
        "check": lambda ns: ns["solve"]("2026-06-15T12:00:00Z", "America/New_York") == ("2026-06-15", 8),
    },
    {
        "prompt": "Write a Python function `solve(plain_iso, tz)` using `whenever` that parses `plain_iso` with `whenever.PlainDateTime.parse_iso`, attaches timezone `tz` via `.assume_tz(tz)`, converts to UTC via `.to_instant()`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(plain_iso, tz):\n    return whenever.PlainDateTime.parse_iso(plain_iso).assume_tz(tz).to_instant().format_iso()",
        "check": lambda ns: ns["solve"]("2026-03-10T14:30:00", "America/New_York") == "2026-03-10T18:30:00Z",
    },
    {
        "prompt": "Write a Python function `solve(date_iso)` using `whenever` that parses `date_iso` via `whenever.Date.parse_iso` and returns `.end_of('month').format_iso()`.",
        "ref": "import whenever\ndef solve(date_iso):\n    return whenever.Date.parse_iso(date_iso).end_of('month').format_iso()",
        "check": lambda ns: ns["solve"]("2026-02-05") == "2026-02-28" and ns["solve"]("2024-02-05") == "2024-02-29",
    },
    {
        "prompt": "Write a Python function `solve(year, month)` using `whenever` that builds `whenever.Date(year, month, 1)` and returns `(d.days_in_month(), d.in_leap_year())`.",
        "ref": "import whenever\ndef solve(year, month):\n    d = whenever.Date(year, month, 1)\n    return (d.days_in_month(), d.in_leap_year())",
        "check": lambda ns: ns["solve"](2024, 2) == (29, True) and ns["solve"](2026, 2) == (28, False),
    },
    {
        "prompt": "Write a Python function `solve(date_iso, months)` using `whenever` that parses `date_iso` via `whenever.Date.parse_iso`, adds `months=months`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(date_iso, months):\n    return whenever.Date.parse_iso(date_iso).add(months=months).format_iso()",
        "check": lambda ns: ns["solve"]("2026-01-31", 1) == "2026-02-28",
    },
    {
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` with `whenever.Instant.parse_iso`, subtracts `hours=4`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).subtract(hours=4).format_iso()",
        "check": lambda ns: ns["solve"]("2026-08-01T02:00:00Z") == "2026-07-31T22:00:00Z",
    },
    {
        "prompt": "Write a Python function `solve(a, b)` using `whenever` that parses two ISO instants and returns `(t2 - t1).total('hours')`.",
        "ref": "import whenever\ndef solve(a, b):\n    return (whenever.Instant.parse_iso(b) - whenever.Instant.parse_iso(a)).total('hours')",
        "check": lambda ns: ns["solve"]("2026-06-15T12:00:00Z", "2026-06-15T15:30:00Z") == 3.5,
    },
    {
        "prompt": "Write a Python function `solve(ts_int)` using `whenever` that converts Unix timestamp `ts_int` via `whenever.Instant.from_timestamp(ts_int)` and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(ts_int):\n    return whenever.Instant.from_timestamp(ts_int).format_iso()",
        "check": lambda ns: ns["solve"](0) == "1970-01-01T00:00:00Z",
    },
    {
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` as `whenever.Instant` and converts it to fixed offset `whenever.TimeDelta(hours=-5)` via `.to_fixed_offset(...)`, returning `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).to_fixed_offset(whenever.TimeDelta(hours=-5)).format_iso()",
        "check": lambda ns: ns["solve"]("2026-06-15T12:00:00Z") == "2026-06-15T07:00:00-05:00",
    },
    {
        "prompt": "Write a Python function `solve(isos)` using `whenever` that parses a list of ISO instant strings, sorts them chronologically, and returns `[t.format_iso() for t in sorted_instants]`.",
        "ref": "import whenever\ndef solve(isos):\n    return [t.format_iso() for t in sorted(whenever.Instant.parse_iso(s) for s in isos)]",
        "check": lambda ns: ns["solve"](["2026-06-15T12:00:00Z", "2026-06-15T09:00:00Z"]) == ["2026-06-15T09:00:00Z", "2026-06-15T12:00:00Z"],
    },
    {
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that converts `iso_str` (`Instant`) to `'Asia/Tokyo'` via `.to_tz('Asia/Tokyo')` and returns `z.date().format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).to_tz('Asia/Tokyo').date().format_iso()",
        "check": lambda ns: ns["solve"]("2026-06-15T20:00:00Z") == "2026-06-16",
    },
    {
        "prompt": "Write a Python function `solve(date_iso, days)` using `whenever` that parses `date_iso` via `whenever.Date.parse_iso`, adds `days=days`, and returns `.end_of('month').format_iso()`.",
        "ref": "import whenever\ndef solve(date_iso, days):\n    return whenever.Date.parse_iso(date_iso).add(days=days).end_of('month').format_iso()",
        "check": lambda ns: ns["solve"]("2026-01-25", 10) == "2026-02-28",
    },
    {
        "prompt": "Write a Python function `solve(plain_a, plain_b, tz)` using `whenever` that parses both `PlainDateTime` strings, assumes timezone `tz` on both, converts both to instants, and returns `(ib - ia).total('hours')`.",
        "ref": "import whenever\ndef solve(plain_a, plain_b, tz):\n    ia = whenever.PlainDateTime.parse_iso(plain_a).assume_tz(tz).to_instant()\n    ib = whenever.PlainDateTime.parse_iso(plain_b).assume_tz(tz).to_instant()\n    return (ib - ia).total('hours')",
        "check": lambda ns: ns["solve"]("2026-06-10T08:00:00", "2026-06-10T10:30:00", "UTC") == 2.5,
    },
]

# ======================================================================================
# 16 DISJOINT PRACTICE TASKS: `narwhals==2.30.0` (on `pyarrow` backend!)
# ======================================================================================
NARWHALS_PRACTICE = [
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Build `df = narwhals.from_dict(data, backend=pyarrow)`, filter `narwhals.col('val') >= 10`, sort by `'id'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter(narwhals.col('val') >= 10).sort('id').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"id": [2, 1, 3], "val": [15, 5, 20]}) == {"id": [2, 3], "val": [15, 20]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Create `df = narwhals.from_dict(data, backend=pyarrow)`, group by `'dept'`, aggregate `total=narwhals.col('val').sum()` and `cnt=narwhals.len()`, sort by `'dept'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('dept').agg(total=narwhals.col('val').sum(), cnt=narwhals.len()).sort('dept').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"dept": ["b", "a", "a"], "val": [5, 10, 20]}) == {"dept": ["a", "b"], "total": [30, 5], "cnt": [2, 1]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Create `df`, add column `rev` equal to `narwhals.col('qty') * narwhals.col('price')` via `.with_columns(...)`, select `'sku'` and `'rev'`, sort by `'sku'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).with_columns((narwhals.col('qty') * narwhals.col('price')).alias('rev')).select('sku', 'rev').sort('sku').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"sku": ["b", "a"], "qty": [2, 3], "price": [10, 5]}) == {"sku": ["a", "b"], "rev": [15, 20]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Build `df`, drop nulls via `.drop_nulls()`, sort by `'x'` descending (`descending=True`), and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).drop_nulls().sort('x', descending=True).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"x": [1, None, 5, 3]}) == {"x": [5, 3, 1]},
    },
    {
        "prompt": "Write a Python function `solve(data, k)` using `narwhals` and `pyarrow`. Build `df`, sort by `'score'` descending, take `.head(k)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data, k):\n    return narwhals.from_dict(data, backend=pyarrow).sort('score', descending=True).head(k).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"name": ["a", "b", "c"], "score": [10, 30, 20]}, 2) == {"name": ["b", "c"], "score": [30, 20]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group `df` by `'cat'` and aggregate `mx=narwhals.col('v').max()` and `mn=narwhals.col('v').min()`, sort by `'cat'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('cat').agg(mx=narwhals.col('v').max(), mn=narwhals.col('v').min()).sort('cat').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"cat": ["x", "x", "y"], "v": [2, 9, 4]}) == {"cat": ["x", "y"], "mx": [9, 4], "mn": [2, 4]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Filter `df` where `narwhals.col('active') == True` and return `len(filtered)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return len(narwhals.from_dict(data, backend=pyarrow).filter(narwhals.col('active') == True))",
        "check": lambda ns: ns["solve"]({"active": [True, False, True, True]}) == 3,
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Compute `mean` of `'val'` grouped by `'k'` (`avg=narwhals.col('val').mean()`), sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('k').agg(avg=narwhals.col('val').mean()).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "a", "b"], "val": [2.0, 6.0, 5.0]}) == {"k": ["a", "b"], "avg": [4.0, 5.0]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Filter `narwhals.col('val') > 0`, add column `doubled` (`narwhals.col('val') * 2`), select `'k'` and `'doubled'`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter(narwhals.col('val') > 0).with_columns((narwhals.col('val') * 2).alias('doubled')).select('k', 'doubled').sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["b", "a", "c"], "val": [3, -1, 5]}) == {"k": ["b", "c"], "doubled": [6, 10]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Drop nulls in subset `['val']`, group by `'grp'`, aggregate `s=narwhals.col('val').sum()`, sort by `'grp'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).drop_nulls(subset=['val']).group_by('grp').agg(s=narwhals.col('val').sum()).sort('grp').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"grp": ["a", "a", "b"], "val": [4, None, 7]}) == {"grp": ["a", "b"], "s": [4, 7]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Add column `net` (`narwhals.col('gross') - narwhals.col('cost')`), group by `'team'`, sum `'net'` as `profit`, sort by `'profit'` descending, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).with_columns((narwhals.col('gross') - narwhals.col('cost')).alias('net')).group_by('team').agg(profit=narwhals.col('net').sum()).sort('profit', descending=True).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"team": ["a", "b", "a"], "gross": [10, 50, 20], "cost": [4, 10, 6]}) == {"team": ["b", "a"], "profit": [40, 20]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Filter `(narwhals.col('a') > 1) & (narwhals.col('b') < 10)`, sort by `'a'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter((narwhals.col('a') > 1) & (narwhals.col('b') < 10)).sort('a').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"a": [1, 3, 2], "b": [5, 12, 8]}) == {"a": [2], "b": [8]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group by `'k'`, count rows via `n=narwhals.len()`, filter `narwhals.col('n') >= 2`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('k').agg(n=narwhals.len()).filter(narwhals.col('n') >= 2).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "b", "a", "c", "c"]}) == {"k": ["a", "c"], "n": [2, 2]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Sort by `['grp', 'val']` with `descending=[False, True]` and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).sort(['grp', 'val'], descending=[False, True]).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"grp": ["b", "a", "a"], "val": [1, 2, 5]}) == {"grp": ["a", "a", "b"], "val": [5, 2, 1]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Select `'id'` and `'score'`, filter `narwhals.col('score') >= 50`, sort by `'score'` descending, take `.head(1)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).select('id', 'score').filter(narwhals.col('score') >= 50).sort('score', descending=True).head(1).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"id": [1, 2, 3], "score": [40, 85, 70], "extra": [0, 0, 0]}) == {"id": [2], "score": [85]},
    },
    {
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Add column `total` (`narwhals.col('x') + narwhals.col('y')`), filter `narwhals.col('total') >= 10`, and return `len(out)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return len(narwhals.from_dict(data, backend=pyarrow).with_columns((narwhals.col('x') + narwhals.col('y')).alias('total')).filter(narwhals.col('total') >= 10))",
        "check": lambda ns: ns["solve"]({"x": [3, 6, 4], "y": [4, 5, 6]}) == 2,
    },
]

# ======================================================================================
# 40 HELD-OUT REAL-WORLD 2026 PyPI TESTS (15 whenever + 15 narwhals + 10 CROSS-PACKAGE!)
# ======================================================================================
REALWORLD_HELD_OUT = [
    # --- 15 `whenever==0.11.0` Held-Out Tests ---
    {
        "name": "RW_W01_inst_add_1h45m", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` via `whenever.Instant.parse_iso`, adds `hours=1, minutes=45`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).add(hours=1, minutes=45).format_iso()",
        "check": lambda ns: ns["solve"]("2026-09-01T08:30:00Z") == "2026-09-01T10:15:00Z",
    },
    {
        "name": "RW_W02_inst_sub_90m", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` via `whenever.Instant.parse_iso`, subtracts `minutes=90`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).subtract(minutes=90).format_iso()",
        "check": lambda ns: ns["solve"]("2026-09-01T01:00:00Z") == "2026-08-31T23:30:00Z",
    },
    {
        "name": "RW_W03_delta_seconds_int", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(start_iso, end_iso)` using `whenever` that returns `int((whenever.Instant.parse_iso(end_iso) - whenever.Instant.parse_iso(start_iso)).total('seconds'))`.",
        "ref": "import whenever\ndef solve(start_iso, end_iso):\n    return int((whenever.Instant.parse_iso(end_iso) - whenever.Instant.parse_iso(start_iso)).total('seconds'))",
        "check": lambda ns: ns["solve"]("2026-06-01T00:00:00Z", "2026-06-01T01:02:03Z") == 3723,
    },
    {
        "name": "RW_W04_delta_hours_round", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(start_iso, end_iso)` using `whenever` that returns `round((whenever.Instant.parse_iso(end_iso) - whenever.Instant.parse_iso(start_iso)).total('hours'), 2)`.",
        "ref": "import whenever\ndef solve(start_iso, end_iso):\n    return round((whenever.Instant.parse_iso(end_iso) - whenever.Instant.parse_iso(start_iso)).total('hours'), 2)",
        "check": lambda ns: ns["solve"]("2026-06-01T08:00:00Z", "2026-06-01T10:15:00Z") == 2.25,
    },
    {
        "name": "RW_W05_delta_minutes_pair", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(pairs)` using `whenever` that takes a list of `(start_iso, end_iso)` pairs and returns the sum of `(end - start).total('minutes')` across all pairs.",
        "ref": "import whenever\ndef solve(pairs):\n    return sum((whenever.Instant.parse_iso(b) - whenever.Instant.parse_iso(a)).total('minutes') for a, b in pairs)",
        "check": lambda ns: ns["solve"]([("2026-06-01T08:00:00Z", "2026-06-01T08:30:00Z"), ("2026-06-01T09:00:00Z", "2026-06-01T10:00:00Z")]) == 90.0,
    },
    {
        "name": "RW_W06_tz_london_ny_hours", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` as `whenever.Instant` and returns `(t.to_tz('America/New_York').hour, t.to_tz('Asia/Tokyo').hour)`.",
        "ref": "import whenever\ndef solve(iso_str):\n    t = whenever.Instant.parse_iso(iso_str)\n    return (t.to_tz('America/New_York').hour, t.to_tz('Asia/Tokyo').hour)",
        "check": lambda ns: ns["solve"]("2026-06-15T12:00:00Z") == (8, 21),
    },
    {
        "name": "RW_W07_plain_tokyo_to_ny_hour", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(plain_iso)` using `whenever` that parses wall-clock `plain_iso` in `'Asia/Tokyo'` via `PlainDateTime.parse_iso`, converts to UTC instant and then to `'America/New_York'`, returning `(ny.date().format_iso(), ny.hour)`.",
        "ref": "import whenever\ndef solve(plain_iso):\n    ny = whenever.PlainDateTime.parse_iso(plain_iso).assume_tz('Asia/Tokyo').to_instant().to_tz('America/New_York')\n    return (ny.date().format_iso(), ny.hour)",
        "check": lambda ns: ns["solve"]("2026-06-15T21:00:00") == ("2026-06-15", 8),
    },
    {
        "name": "RW_W08_batch_eom_shifted", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(items)` using `whenever` where each item is `(date_iso, months_add)`; shift each calendar date forward by `months_add` months and return the list of month-end ISO strings.",
        "ref": "import whenever\ndef solve(items):\n    return [whenever.Date.parse_iso(d).add(months=m).end_of('month').format_iso() for d, m in items]",
        "check": lambda ns: ns["solve"]([("2026-01-10", 1), ("2026-01-10", 2)]) == ["2026-02-28", "2026-03-31"],
    },
    {
        "name": "RW_W09_leap_year_filter", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(years)` using `whenever` that returns `[y for y in years if whenever.Date(y, 1, 1).in_leap_year()]`.",
        "ref": "import whenever\ndef solve(years):\n    return [y for y in years if whenever.Date(y, 1, 1).in_leap_year()]",
        "check": lambda ns: ns["solve"]([2023, 2024, 2025, 2026, 2028]) == [2024, 2028],
    },
    {
        "name": "RW_W10_days_in_quarter", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(year)` using `whenever` that returns `sum(whenever.Date(year, m, 1).days_in_month() for m in (1, 2, 3))`.",
        "ref": "import whenever\ndef solve(year):\n    return sum(whenever.Date(year, m, 1).days_in_month() for m in (1, 2, 3))",
        "check": lambda ns: ns["solve"](2024) == 91 and ns["solve"](2026) == 90,
    },
    {
        "name": "RW_W11_fixed_offset_plus3", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(iso_str)` using `whenever` that parses `iso_str` as `whenever.Instant`, adds `minutes=30`, converts via `.to_fixed_offset(whenever.TimeDelta(hours=3))`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(iso_str):\n    return whenever.Instant.parse_iso(iso_str).add(minutes=30).to_fixed_offset(whenever.TimeDelta(hours=3)).format_iso()",
        "check": lambda ns: ns["solve"]("2026-06-15T10:00:00Z") == "2026-06-15T13:30:00+03:00",
    },
    {
        "name": "RW_W12_from_ts_add_days", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(ts_int)` using `whenever` that creates `whenever.Instant.from_timestamp(ts_int)`, adds `hours=24`, and returns `.format_iso()`.",
        "ref": "import whenever\ndef solve(ts_int):\n    return whenever.Instant.from_timestamp(ts_int).add(hours=24).format_iso()",
        "check": lambda ns: ns["solve"](0) == "1970-01-02T00:00:00Z",
    },
    {
        "name": "RW_W13_instant_span_minutes", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(isos)` using `whenever` that parses a non-empty list of ISO instants and returns `(max(ts) - min(ts)).total('minutes')`.",
        "ref": "import whenever\ndef solve(isos):\n    ts = [whenever.Instant.parse_iso(s) for s in isos]\n    return (max(ts) - min(ts)).total('minutes')",
        "check": lambda ns: ns["solve"](["2026-06-15T12:00:00Z", "2026-06-15T10:30:00Z", "2026-06-15T11:15:00Z"]) == 90.0,
    },
    {
        "name": "RW_W14_plain_tz_diff_sec", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(p1, p2)` using `whenever` that parses `p1` (in `'America/New_York'`) and `p2` (in `'UTC'`) via `PlainDateTime.parse_iso(...).assume_tz(...).to_instant()` and returns `(i2 - i1).total('seconds')`.",
        "ref": "import whenever\ndef solve(p1, p2):\n    i1 = whenever.PlainDateTime.parse_iso(p1).assume_tz('America/New_York').to_instant()\n    i2 = whenever.PlainDateTime.parse_iso(p2).assume_tz('UTC').to_instant()\n    return (i2 - i1).total('seconds')",
        "check": lambda ns: ns["solve"]("2026-06-15T08:00:00", "2026-06-15T13:00:00") == 3600.0,
    },
    {
        "name": "RW_W15_date_add_days_leap", "libs": ("whenever",),
        "prompt": "Write a Python function `solve(date_iso)` using `whenever` that parses `date_iso` via `whenever.Date.parse_iso`, adds `years=1, days=1`, and returns `(d.format_iso(), d.in_leap_year())`.",
        "ref": "import whenever\ndef solve(date_iso):\n    d = whenever.Date.parse_iso(date_iso).add(years=1, days=1)\n    return (d.format_iso(), d.in_leap_year())",
        "check": lambda ns: ns["solve"]("2027-02-27") == ("2028-02-28", True),
    },
    # --- 15 `narwhals==2.30.0` Held-Out Tests ---
    {
        "name": "RW_N01_filter_gt_sort", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Build `narwhals.from_dict(data, backend=pyarrow)`, filter `narwhals.col('amt') > 20`, sort by `'amt'` descending, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter(narwhals.col('amt') > 20).sort('amt', descending=True).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "b", "c"], "amt": [10, 35, 25]}) == {"k": ["b", "c"], "amt": [35, 25]},
    },
    {
        "name": "RW_N02_group_sum_cnt", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Build `df`, filter `narwhals.col('val') >= 5`, group by `'region'`, aggregate `s=narwhals.col('val').sum()` and `n=narwhals.len()`, sort by `'region'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter(narwhals.col('val') >= 5).group_by('region').agg(s=narwhals.col('val').sum(), n=narwhals.len()).sort('region').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"region": ["eu", "na", "eu", "na"], "val": [2, 10, 8, 15]}) == {"region": ["eu", "na"], "s": [8, 25], "n": [1, 2]},
    },
    {
        "name": "RW_N03_with_col_margin", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Add column `margin` (`(narwhals.col('price') - narwhals.col('cost')) * narwhals.col('qty')`), select `'item'` and `'margin'`, sort by `'margin'` descending, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).with_columns(((narwhals.col('price') - narwhals.col('cost')) * narwhals.col('qty')).alias('margin')).select('item', 'margin').sort('margin', descending=True).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"item": ["a", "b"], "price": [10, 20], "cost": [6, 12], "qty": [5, 2]}) == {"item": ["a", "b"], "margin": [20, 16]},
    },
    {
        "name": "RW_N04_drop_nulls_mean", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Drop nulls in `['score']`, group by `'team'`, aggregate `avg=narwhals.col('score').mean()`, sort by `'team'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).drop_nulls(subset=['score']).group_by('team').agg(avg=narwhals.col('score').mean()).sort('team').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"team": ["x", "x", "x", "y"], "score": [10.0, None, 20.0, 5.0]}) == {"team": ["x", "y"], "avg": [15.0, 5.0]},
    },
    {
        "name": "RW_N05_top2_by_sum", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group by `'k'`, sum `'v'` as `tot`, sort by `'tot'` descending, take `.head(2)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('k').agg(tot=narwhals.col('v').sum()).sort('tot', descending=True).head(2).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "b", "c", "a"], "v": [10, 5, 12, 8]}) == {"k": ["a", "c"], "tot": [18, 12]},
    },
    {
        "name": "RW_N06_having_sum_gt", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data, cutoff)` using `narwhals` and `pyarrow`. Group by `'k'`, aggregate `s=narwhals.col('v').sum()`, filter `narwhals.col('s') >= cutoff`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data, cutoff):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('k').agg(s=narwhals.col('v').sum()).filter(narwhals.col('s') >= cutoff).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "b", "a"], "v": [6, 8, 7]}, 10) == {"k": ["a"], "s": [13]},
    },
    {
        "name": "RW_N07_min_max_range", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group by `'grp'`, aggregate `hi=narwhals.col('x').max()` and `lo=narwhals.col('x').min()`, add column `span` (`narwhals.col('hi') - narwhals.col('lo')`), select `'grp'` and `'span'`, sort by `'grp'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('grp').agg(hi=narwhals.col('x').max(), lo=narwhals.col('x').min()).with_columns((narwhals.col('hi') - narwhals.col('lo')).alias('span')).select('grp', 'span').sort('grp').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"grp": ["a", "a", "b", "b"], "x": [3, 10, 5, 8]}) == {"grp": ["a", "b"], "span": [7, 3]},
    },
    {
        "name": "RW_N08_compound_filter_len", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Filter `(narwhals.col('ok') == True) & (narwhals.col('v') >= 10)` and return `len(filtered)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return len(narwhals.from_dict(data, backend=pyarrow).filter((narwhals.col('ok') == True) & (narwhals.col('v') >= 10)))",
        "check": lambda ns: ns["solve"]({"ok": [True, True, False, True], "v": [5, 10, 20, 15]}) == 2,
    },
    {
        "name": "RW_N09_multi_sort", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Sort by `['tier', 'rev']` with `descending=[False, True]`, select `'id'` and `'rev'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).sort(['tier', 'rev'], descending=[False, True]).select('id', 'rev').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"id": [1, 2, 3], "tier": ["b", "a", "a"], "rev": [99, 10, 50]}) == {"id": [3, 2, 1], "rev": [50, 10, 99]},
    },
    {
        "name": "RW_N10_drop_nulls_count", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Call `.drop_nulls()` on `df`, group by `'k'`, count via `cnt=narwhals.len()`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).drop_nulls().group_by('k').agg(cnt=narwhals.len()).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "a", "b", "b"], "v": [1, None, 2, 3]}) == {"k": ["a", "b"], "cnt": [1, 2]},
    },
    {
        "name": "RW_N11_scaled_sum_group", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data, factor)` using `narwhals` and `pyarrow`. Add column `adj` (`narwhals.col('v') * factor`), group by `'k'`, sum `'adj'` as `total`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data, factor):\n    return narwhals.from_dict(data, backend=pyarrow).with_columns((narwhals.col('v') * factor).alias('adj')).group_by('k').agg(total=narwhals.col('adj').sum()).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "b", "a"], "v": [2, 5, 3]}, 3) == {"k": ["a", "b"], "total": [15, 15]},
    },
    {
        "name": "RW_N12_filter_or_select", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Filter `(narwhals.col('x') < 0) | (narwhals.col('x') > 10)`, select `'id'` and `'x'`, sort by `'id'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).filter((narwhals.col('x') < 0) | (narwhals.col('x') > 10)).select('id', 'x').sort('id').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"id": [3, 1, 2], "x": [15, -2, 5]}) == {"id": [1, 3], "x": [-2, 15]},
    },
    {
        "name": "RW_N13_group_max_head1", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group by `'dept'`, compute `peak=narwhals.col('val').max()`, sort by `'peak'` descending, take `.head(1)`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('dept').agg(peak=narwhals.col('val').max()).sort('peak', descending=True).head(1).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"dept": ["a", "b", "a"], "val": [10, 40, 25]}) == {"dept": ["b"], "peak": [40]},
    },
    {
        "name": "RW_N14_filter_nulls_and_pos", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Call `.drop_nulls(subset=['x'])`, filter `narwhals.col('x') > 0`, sort by `'x'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).drop_nulls(subset=['x']).filter(narwhals.col('x') > 0).sort('x').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"x": [5, None, -3, 2]}) == {"x": [2, 5]},
    },
    {
        "name": "RW_N15_agg_three_metrics", "libs": ("narwhals",),
        "prompt": "Write a Python function `solve(data)` using `narwhals` and `pyarrow`. Group by `'k'`, aggregate `n=narwhals.len()`, `s=narwhals.col('v').sum()`, `mx=narwhals.col('v').max()`, sort by `'k'`, and return `.to_dict(as_series=False)`.",
        "ref": "import narwhals, pyarrow\ndef solve(data):\n    return narwhals.from_dict(data, backend=pyarrow).group_by('k').agg(n=narwhals.len(), s=narwhals.col('v').sum(), mx=narwhals.col('v').max()).sort('k').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]({"k": ["a", "a", "b"], "v": [4, 6, 9]}) == {"k": ["a", "b"], "n": [2, 1], "s": [10, 9], "mx": [6, 9]},
    },
    # --- 10 ZERO-SHOT CROSS-PACKAGE (`whenever==0.11.0` + `narwhals==2.30.0`) Pipelines! ---
    {
        "name": "RW_X01_event_duration_group_sum", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(events)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each item in `events` is `(svc, start_iso, end_iso)`. Compute `sec = (whenever.Instant.parse_iso(end_iso) - whenever.Instant.parse_iso(start_iso)).total('seconds')`, build a `narwhals.from_dict({'svc': ..., 'sec': ...}, backend=pyarrow)` DataFrame, group by `'svc'`, sum `'sec'` as `total_sec`, sort by `'svc'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(events):\n    svcs = [e[0] for e in events]\n    secs = [(whenever.Instant.parse_iso(e[2]) - whenever.Instant.parse_iso(e[1])).total('seconds') for e in events]\n    return narwhals.from_dict({'svc': svcs, 'sec': secs}, backend=pyarrow).group_by('svc').agg(total_sec=narwhals.col('sec').sum()).sort('svc').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("api", "2026-06-15T10:00:00Z", "2026-06-15T10:01:00Z"), ("db", "2026-06-15T10:00:00Z", "2026-06-15T10:00:30Z"), ("api", "2026-06-15T11:00:00Z", "2026-06-15T11:02:00Z")]) == {"svc": ["api", "db"], "total_sec": [180.0, 30.0]},
    },
    {
        "name": "RW_X02_tz_day_bucket_count", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(isos)` using BOTH `whenever` and `narwhals` (`pyarrow`). Convert each ISO instant in `isos` to `'Asia/Tokyo'` via `.to_tz('Asia/Tokyo')`, extract `.date().format_iso()` as `'day'`, build a `narwhals` DataFrame (`backend=pyarrow`), group by `'day'`, count rows as `cnt=narwhals.len()`, sort by `'day'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(isos):\n    days = [whenever.Instant.parse_iso(s).to_tz('Asia/Tokyo').date().format_iso() for s in isos]\n    return narwhals.from_dict({'day': days}, backend=pyarrow).group_by('day').agg(cnt=narwhals.len()).sort('day').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"](["2026-06-15T10:00:00Z", "2026-06-15T20:00:00Z", "2026-06-15T22:00:00Z"]) == {"day": ["2026-06-15", "2026-06-16"], "cnt": [1, 2]},
    },
    {
        "name": "RW_X03_ny_hour_filter_sum", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(iso_str, val)`. Convert `iso_str` (`Instant`) to `'America/New_York'` and extract `.hour` as `'hr'`, build `narwhals.from_dict({'hr': ..., 'val': ...}, backend=pyarrow)`, filter `narwhals.col('hr') >= 9`, group by `'hr'`, sum `'val'` as `total`, sort by `'hr'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    hrs = [whenever.Instant.parse_iso(r[0]).to_tz('America/New_York').hour for r in rows]\n    vals = [r[1] for r in rows]\n    return narwhals.from_dict({'hr': hrs, 'val': vals}, backend=pyarrow).filter(narwhals.col('hr') >= 9).group_by('hr').agg(total=narwhals.col('val').sum()).sort('hr').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("2026-06-15T12:00:00Z", 5), ("2026-06-15T13:00:00Z", 10), ("2026-06-15T13:30:00Z", 20)]) == {"hr": [9], "total": [30]},
    },
    {
        "name": "RW_X04_slow_jobs_filter", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(jobs)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each job is `(job_id, start_iso, end_iso)`. Compute `mins = (end - start).total('minutes')`, build a `narwhals` DataFrame (`backend=pyarrow`) with columns `'job_id'` and `'mins'`, filter `narwhals.col('mins') >= 30.0`, sort by `'mins'` descending, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(jobs):\n    ids = [j[0] for j in jobs]\n    mins = [(whenever.Instant.parse_iso(j[2]) - whenever.Instant.parse_iso(j[1])).total('minutes') for j in jobs]\n    return narwhals.from_dict({'job_id': ids, 'mins': mins}, backend=pyarrow).filter(narwhals.col('mins') >= 30.0).sort('mins', descending=True).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("j1", "2026-06-15T10:00:00Z", "2026-06-15T10:15:00Z"), ("j2", "2026-06-15T10:00:00Z", "2026-06-15T11:00:00Z"), ("j3", "2026-06-15T10:00:00Z", "2026-06-15T10:30:00Z")]) == {"job_id": ["j2", "j3"], "mins": [60.0, 30.0]},
    },
    {
        "name": "RW_X05_month_end_group_sum", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(date_iso, amt)`. Map `date_iso` via `whenever.Date.parse_iso(d).end_of('month').format_iso()` as `'eom'`, build `narwhals` DataFrame (`backend=pyarrow`), group by `'eom'`, sum `'amt'` as `total`, sort by `'eom'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    eoms = [whenever.Date.parse_iso(r[0]).end_of('month').format_iso() for r in rows]\n    amts = [r[1] for r in rows]\n    return narwhals.from_dict({'eom': eoms, 'amt': amts}, backend=pyarrow).group_by('eom').agg(total=narwhals.col('amt').sum()).sort('eom').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("2026-02-02", 10), ("2026-02-20", 15), ("2026-03-05", 7)]) == {"eom": ["2026-02-28", "2026-03-31"], "total": [25, 7]},
    },
    {
        "name": "RW_X06_leap_years_df_agg", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(year, val)`. Compute `is_leap = whenever.Date(y, 1, 1).in_leap_year()`, build `narwhals` DataFrame (`backend=pyarrow`) with `'is_leap'` and `'val'`, filter `narwhals.col('is_leap') == True`, and return `len(filtered)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    leaps = [whenever.Date(r[0], 1, 1).in_leap_year() for r in rows]\n    vals = [r[1] for r in rows]\n    return len(narwhals.from_dict({'is_leap': leaps, 'val': vals}, backend=pyarrow).filter(narwhals.col('is_leap') == True))",
        "check": lambda ns: ns["solve"]([(2024, 1), (2025, 2), (2028, 3)]) == 2,
    },
    {
        "name": "RW_X07_plain_tz_mean_hours", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(team, plain_start, plain_end)` in `'UTC'`. Parse via `PlainDateTime.parse_iso(...).assume_tz('UTC').to_instant()`, compute `hrs = (end - start).total('hours')`, build `narwhals` DataFrame (`backend=pyarrow`), group by `'team'`, aggregate `avg_h=narwhals.col('hrs').mean()`, sort by `'team'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    teams = [r[0] for r in rows]\n    hrs = [(whenever.PlainDateTime.parse_iso(r[2]).assume_tz('UTC').to_instant() - whenever.PlainDateTime.parse_iso(r[1]).assume_tz('UTC').to_instant()).total('hours') for r in rows]\n    return narwhals.from_dict({'team': teams, 'hrs': hrs}, backend=pyarrow).group_by('team').agg(avg_h=narwhals.col('hrs').mean()).sort('team').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", "2026-06-01T08:00:00", "2026-06-01T10:00:00"), ("a", "2026-06-01T08:00:00", "2026-06-01T12:00:00"), ("b", "2026-06-01T08:00:00", "2026-06-01T09:00:00")]) == {"team": ["a", "b"], "avg_h": [3.0, 1.0]},
    },
    {
        "name": "RW_X08_shifted_instant_top1", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(name, iso_str, bonus_h)`. Compute `end_iso = whenever.Instant.parse_iso(iso_str).add(hours=bonus_h).format_iso()`, build `narwhals` DataFrame (`backend=pyarrow`) with `'name'` and `'end_iso'`, sort by `'end_iso'` descending, take `.head(1)`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    names = [r[0] for r in rows]\n    ends = [whenever.Instant.parse_iso(r[1]).add(hours=r[2]).format_iso() for r in rows]\n    return narwhals.from_dict({'name': names, 'end_iso': ends}, backend=pyarrow).sort('end_iso', descending=True).head(1).to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("a", "2026-06-15T10:00:00Z", 5), ("b", "2026-06-15T12:00:00Z", 1)]) == {"name": ["a"], "end_iso": ["2026-06-15T15:00:00Z"]},
    },
    {
        "name": "RW_X09_days_in_month_weighted", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(label, year, month, daily_rate)`. Compute `days = whenever.Date(year, month, 1).days_in_month()`, build `narwhals` DataFrame (`backend=pyarrow`) with `'label'`, `'days'`, `'rate'`, add column `bill` (`narwhals.col('days') * narwhals.col('rate')`), select `'label'` and `'bill'`, sort by `'label'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    labels = [r[0] for r in rows]\n    days = [whenever.Date(r[1], r[2], 1).days_in_month() for r in rows]\n    rates = [r[3] for r in rows]\n    return narwhals.from_dict({'label': labels, 'days': days, 'rate': rates}, backend=pyarrow).with_columns((narwhals.col('days') * narwhals.col('rate')).alias('bill')).select('label', 'bill').sort('label').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([("feb26", 2026, 2, 10), ("apr26", 2026, 4, 10)]) == {"label": ["apr26", "feb26"], "bill": [300, 280]},
    },
    {
        "name": "RW_X10_ts_epoch_to_date_max", "libs": ("whenever", "narwhals"),
        "prompt": "Write a Python function `solve(rows)` using BOTH `whenever` and `narwhals` (`pyarrow`). Each row is `(ts_int, val)`. Convert `ts_int` via `whenever.Instant.from_timestamp(ts_int).to_tz('UTC').date().format_iso()` as `'day'`, build `narwhals` DataFrame (`backend=pyarrow`), group by `'day'`, compute `mx=narwhals.col('val').max()`, sort by `'day'`, and return `.to_dict(as_series=False)`.",
        "ref": "import whenever, narwhals, pyarrow\ndef solve(rows):\n    days = [whenever.Instant.from_timestamp(r[0]).to_tz('UTC').date().format_iso() for r in rows]\n    vals = [r[1] for r in rows]\n    return narwhals.from_dict({'day': days, 'val': vals}, backend=pyarrow).group_by('day').agg(mx=narwhals.col('val').max()).sort('day').to_dict(as_series=False)",
        "check": lambda ns: ns["solve"]([(0, 5), (3600, 12), (86400, 7)]) == {"day": ["1970-01-01", "1970-01-02"], "mx": [12, 7]},
    },
]


def run_realworld_test(code: str, verify_fn) -> tuple[bool, str]:
    ns: dict = {"whenever": whenever, "narwhals": narwhals, "pyarrow": pyarrow}
    try:
        exec(code, ns)
        if "solve" not in ns:
            return False, "missing solve()"
        ok = bool(verify_fn(ns))
        return ok, "PASS" if ok else "assertion_false"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:75]}"


def route_realworld(prompt: str) -> tuple[str, ...]:
    low = prompt.lower()
    out = []
    if any(k in low for k in ("whenever", "instant", "plaindatetime", "to_tz", "end_of", "days_in_month", "in_leap_year")):
        out.append("whenever")
    if any(k in low for k in ("narwhals", "pyarrow", "from_dict", "group_by", "with_columns", "to_dict")):
        out.append("narwhals")
    return tuple(out) if out else ("whenever", "narwhals")


def run_cpu_dry_run() -> None:
    print(f"=== UPGRADE 1: REAL-WORLD 2026 PyPI CPU DRY-RUN (0% GPU) ===")
    print(f"  Installed real PyPI versions: whenever=={whenever.__version__}, narwhals=={narwhals.__version__}, pyarrow=={pyarrow.__version__}")
    for label, suite in [("whenever practice", WHENEVER_PRACTICE), ("narwhals practice", NARWHALS_PRACTICE), ("held-out 40", REALWORLD_HELD_OUT)]:
        for i, t in enumerate(suite):
            ok, msg = run_realworld_test(t["ref"], t["check"])
            assert ok, f"{label} #{i} ({t.get('name', i)}) FAILED: {msg}"
    print(f"  [OK] Verified ALL 32 practice + 40 held-out real 2026 PyPI tests PASS cleanly (72/72)!")

    # Disjointness audit
    train_p = [t["prompt"] for t in WHENEVER_PRACTICE + NARWHALS_PRACTICE]
    held_p = [t["prompt"] for t in REALWORLD_HELD_OUT]
    ex, mj = audit_train_test_disjointness(train_p, held_p)
    print(f"  [OK] Train/test disjointness audit (32 train vs 40 held-out): exact_overlaps={ex}, max_jaccard={mj:.2f}")
    assert ex == 0

    r_ok = sum(1 for t in REALWORLD_HELD_OUT if set(route_realworld(t["prompt"])) == set(t["libs"]))
    print(f"  [OK] Router accuracy on 40 real-world tests: {r_ok}/40 ({100*r_ok/40:.1f}%)")
    assert r_ok == 40
    print("\nUPGRADE 1 REAL-WORLD PyPI CPU DRY-RUN 100% PASSED! Ready for RTX 3070!")


def run_gpu_benchmark(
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
    tok, model, compute_dtype = load_hf_model_and_tokenizer(model_id)
    adapters = attach_top_layer_fast_lora(model, n_top_layers=n_top_layers, rank=16)

    @torch.no_grad()
    def gen_one(prompt: str, context_docs: str | None = None, do_sample: bool = False, temp: float = 0.5) -> str:
        uc = f"Reference 2026 PyPI Package Documentation:\n```python\n{context_docs}\n```\n\nTask:\n{prompt}" if context_docs else prompt
        ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, uc)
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
            uc = f"Reference 2026 PyPI Package Documentation:\n```python\n{context_docs}\n```\n\nTask:\n{tp}" if context_docs else tp
            ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, uc)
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

    def compile_pkg_cartridge(
        name: str, docs: str, practice: list[dict], kl_weight: float, save_path: Path,
        shared_vmap: dict[int, tuple[str, str]] | None = None,
    ):
        if save_path.exists():
            print(f"  [Cached] Loaded {save_path.name}")
            saved = torch.load(save_path, map_location="cpu", weights_only=False)
            return saved["weights"], saved.get("vmap", shared_vmap)
        print(f"\n  Compiling 10 MB cartridge `{name}` (kl_weight={kl_weight})...")
        for m in adapters:
            m.reset()
        if shared_vmap is not None:
            vmap = shared_vmap
            print(f"    [Controlled Ablation] Reusing identical {len(vmap)}/{len(practice)} Wake-1 verified pairs")
        else:
            vmap = {}
            for idx, pt in enumerate(practice):
                for att in range(4):
                    raw = gen_one(pt["prompt"], context_docs=docs, do_sample=(att > 0), temp=0.5)
                    code = extract_python_code(raw)
                    ok, _ = run_realworld_test(code, pt["check"])
                    if ok:
                        vmap[idx] = (pt["prompt"], code)
                        break
            print(f"    Wake 1 verified {len(vmap)}/{len(practice)} real PyPI tasks")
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
                    s_ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, tp)
                    s_p = len(tok.encode(s_ps, add_special_tokens=False))
                    s_ids = tok.encode(s_ps + asst + tok.eos_token, add_special_tokens=False)
                    n_asst = len(s_ids) - s_p
                    top_idx, t_probs = None, None
                    if kl_weight > 0.0:
                        t_ps = format_chat_prompt(tok, SYSTEM_PROMPT_REALWORLD, f"Reference 2026 PyPI Package Documentation:\n```python\n{docs}\n```\n\nTask:\n{tp}")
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

        _sleep(vpairs, steps=22, lr=3.2e-4, reset_first=True)
        v_items = list(vmap.items())
        raws, _ = batch_gen([tp for _, (tp, _) in v_items], context_docs=None)
        hard = [(tp, c) for (idx, (tp, c)), r in zip(v_items, raws) if not run_realworld_test(extract_python_code(r), practice[idx]["check"])[0]]
        print(f"    Wake 2 caught {len(hard)}/{len(vpairs)} misses")
        if len(hard) >= 2:
            _sleep(vpairs + hard, steps=12, lr=2.2e-4, reset_first=False)
        cart = [(m.lora_A.detach().to(torch.bfloat16).cpu(), m.lora_B.detach().to(torch.bfloat16).cpu()) for m in adapters]
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"name": name, "kl_weight": kl_weight, "rank": 16, "scale": 2.0, "weights": cart, "vmap": vmap}, save_path)
        return cart, vmap

    cart_w, vmap_w = compile_pkg_cartridge("whenever_011", WHENEVER_011_DOCS, WHENEVER_PRACTICE, 0.5, make_ckpt_path("cartridge_whenever_011", model_id, seed))
    cart_n, vmap_n = compile_pkg_cartridge("narwhals_230", NARWHALS_230_DOCS, NARWHALS_PRACTICE, 0.5, make_ckpt_path("cartridge_narwhals_230", model_id, seed))
    sft_w, _ = compile_pkg_cartridge("whenever_sft", WHENEVER_011_DOCS, WHENEVER_PRACTICE, 0.0, make_ckpt_path("sft_whenever_011", model_id, seed), shared_vmap=vmap_w)
    sft_n, _ = compile_pkg_cartridge("narwhals_sft", NARWHALS_230_DOCS, NARWHALS_PRACTICE, 0.0, make_ckpt_path("sft_narwhals_230", model_id, seed), shared_vmap=vmap_n)

    nat_m, nat_x = pairwise_cosine_matrix([cart_w, cart_n])
    gs_w, gs_n = orthogonalize_cartridges_gs_svd([cart_w, cart_n])
    gs_m, _ = pairwise_cosine_matrix([gs_w, gs_n])
    print(f"\n=== REAL-WORLD PyPI ORTHOGONALITY (`whenever` vs `narwhals`) ===")
    print(f"  Natural mean |cos| = {nat_m[0][1]:.5f} (max = {nat_x[0][1]:.5f}) -> Output-GS = {gs_m[0][1]:.5f}!")

    slots = convert_to_multi_cartridge(model, n_top_layers=n_top_layers, scale=2.0)
    torch.cuda.empty_cache()
    docs_map = {"whenever": WHENEVER_011_DOCS, "narwhals": NARWHALS_230_DOCS}

    def eval_40(label: str, mode: str) -> tuple[list[bool], float]:
        outs: list[bool | None] = [None] * len(REALWORLD_HELD_OUT)
        toks: list[int] = []
        if mode == "frozen":
            load_active_cartridges(slots, [], device="cuda")
            raws, plens = batch_gen([t["prompt"] for t in REALWORLD_HELD_OUT], context_docs=None)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(REALWORLD_HELD_OUT, raws)):
                outs[i] = run_realworld_test(extract_python_code(r), t["check"])[0]
        elif mode == "2pkg_full":
            load_active_cartridges(slots, [], device="cuda")
            raws, plens = batch_gen([t["prompt"] for t in REALWORLD_HELD_OUT], context_docs=WHENEVER_011_DOCS + "\n\n" + NARWHALS_230_DOCS)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(REALWORLD_HELD_OUT, raws)):
                outs[i] = run_realworld_test(extract_python_code(r), t["check"])[0]
        elif mode == "oracle_rag":
            load_active_cartridges(slots, [], device="cuda")
            bks: dict[tuple[str, ...], list[tuple[int, dict]]] = {}
            for i, t in enumerate(REALWORLD_HELD_OUT):
                bks.setdefault(tuple(sorted(t["libs"])), []).append((i, t))
            for k, items in bks.items():
                d = "\n\n".join(docs_map[nm] for nm in k)
                raws, plens = batch_gen([t["prompt"] for _, t in items], context_docs=d)
                toks.extend(plens)
                for (i, t), r in zip(items, raws):
                    outs[i] = run_realworld_test(extract_python_code(r), t["check"])[0]
        elif mode in ("sft_stack", "kl_stack", "gs_stack"):
            pair = {"sft_stack": (sft_w, sft_n), "kl_stack": (cart_w, cart_n), "gs_stack": (gs_w, gs_n)}[mode]
            load_active_cartridges(slots, [(pair[0], 0.85), (pair[1], 0.85)], device="cuda")
            raws, plens = batch_gen([t["prompt"] for t in REALWORLD_HELD_OUT], context_docs=None)
            toks.extend(plens)
            for i, (t, r) in enumerate(zip(REALWORLD_HELD_OUT, raws)):
                outs[i] = run_realworld_test(extract_python_code(r), t["check"])[0]
        elif mode in ("kl_routed", "sft_routed"):
            cmap = {"whenever": cart_w, "narwhals": cart_n} if mode == "kl_routed" else {"whenever": sft_w, "narwhals": sft_n}
            bks_r: dict[tuple[str, ...], list[tuple[int, dict]]] = {}
            for i, t in enumerate(REALWORLD_HELD_OUT):
                bks_r.setdefault(route_realworld(t["prompt"]), []).append((i, t))
            for k, items in bks_r.items():
                a = 1.0 if len(k) == 1 else 0.85
                load_active_cartridges(slots, [(cmap[nm], a) for nm in k], device="cuda")
                raws, plens = batch_gen([t["prompt"] for _, t in items], context_docs=None)
                toks.extend(plens)
                for (i, t), r in zip(items, raws):
                    outs[i] = run_realworld_test(extract_python_code(r), t["check"])[0]

        bools = [bool(x) for x in outs]
        w_ok, n_ok, x_ok, t_ok = sum(bools[:15]), sum(bools[15:30]), sum(bools[30:]), sum(bools)
        pct, lo, hi = wilson_ci95(t_ok, 40)
        avg_t = sum(toks) / len(toks)
        print(f"  [{label:32s}] Total={t_ok:2d}/40 ({pct:5.1f}% [{lo:4.1f}-{hi:4.1f}%]) | whenever={w_ok:2d}/15 | narwhals={n_ok:2d}/15 | Cross={x_ok:2d}/10 | tok={avg_t:.0f}")
        return bools, avg_t

    print("\n================ REAL-WORLD 2026 PyPI SCOREBOARD (`whenever==0.11.0` + `narwhals==2.30.0`, n=40) ================")
    res_map = {}
    rows = ["regime\ttotal_pass\ttotal_pct\tci95_lo\tci95_hi\twhenever_15\tnarwhals_15\tcross_10\tavg_tok"]
    for lbl, mode in [
        ("Frozen Qwen3-1.7B (0 docs)", "frozen"),
        ("Full 2-Pkg Context (~1.6K tok)", "2pkg_full"),
        ("Best-Case Oracle-RAG", "oracle_rag"),
        ("Ablation: SFT LoRA Stack (kl=0)", "sft_stack"),
        ("Ablation: SFT LoRA Routed (kl=0)", "sft_routed"),
        ("OURS: Natural Stack (0 docs)", "kl_stack"),
        ("OURS: Output-GS Stack (0.000)", "gs_stack"),
        ("OURS: Routed Bank (0 docs)", "kl_routed"),
    ]:
        b, at = eval_40(lbl, mode)
        res_map[mode] = b
        t_ok = sum(b)
        pct, lo, hi = wilson_ci95(t_ok, 40)
        rows.append(f"{mode}\t{t_ok}\t{pct:.2f}\t{lo:.2f}\t{hi:.2f}\t{sum(b[:15])}\t{sum(b[15:30])}\t{sum(b[30:])}\t{at:.0f}")

    srows = [
        "comparison\ta_only\tb_only\tp_value_all40",
        f"ortho_natural_mean_max_gs\t{nat_m[0][1]:.6f}\t{nat_x[0][1]:.6f}\t{gs_m[0][1]:.6f}",
    ]
    print("\n=== PAIRED McNEMAR TESTS (REAL-WORLD 2026 PyPI, n=40) ===")
    for cname, ma, mb in [
        ("gs_stack vs frozen", "gs_stack", "frozen"),
        ("gs_stack vs 2pkg_full", "gs_stack", "2pkg_full"),
        ("gs_stack vs oracle_rag", "gs_stack", "oracle_rag"),
        ("gs_stack vs sft_stack", "gs_stack", "sft_stack"),
        ("kl_routed vs sft_routed", "kl_routed", "sft_routed"),
        ("kl_routed vs oracle_rag", "kl_routed", "oracle_rag"),
    ]:
        a1, b1, p = mcnemar_exact_p(res_map[ma], res_map[mb])
        print(f"  {cname:28s}: +{a1}/-{b1}, p={p:.3e}")
        srows.append(f"{cname}\t{a1}\t{b1}\t{p:.6e}")

    res_tsv = make_results_path("realworld_pypi_results", model_id, seed)
    st_tsv = make_results_path("realworld_pypi_stats", model_id, seed)
    res_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    st_tsv.write_text("\n".join(srows) + "\n", encoding="utf-8")
    print(f"\nSaved Real-World PyPI results -> {res_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-top-layers", type=int, default=16)
    parser.add_argument("--min-free-vram", type=float, default=5.8)
    args = parser.parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_run()
    else:
        run_gpu_benchmark(
            min_free_vram_gb=args.min_free_vram,
            model_id=args.model_id,
            seed=args.seed,
            n_top_layers=args.n_top_layers,
        )


if __name__ == "__main__":
    main()
