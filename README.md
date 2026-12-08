# OrthoCartridges — Orthogonal Weight-Space Skill Compilation via Execution-Grounded Wake-Sleep Distillation

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF%20(12%20pages)-b31b1b.svg)](paper/main.pdf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/clearspring3/orthocartridges/blob/main/scripts/OrthoCartridges_Colab_Suite.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Single consumer NVIDIA GeForce RTX 3070 (8 GB) • 100% reproducible • Zero hypernetworks • Zero RL • Zero extra KV-cache tokens**

**OrthoCartridges** compiles unseen reference libraries, APIs, and schemas offline into portable **10.0 MB BF16 weight-space cartridges** (`0.5%` of `Qwen/Qwen3-1.7B`, `layers 12..27, rank=16`) via **2-Round Execution-Verified Wake-Sleep Distillation (Top-64 Frozen Teacher-KL)** combined with **Exact Output-Subspace Gram-Schmidt Projection** ($B_k \perp \operatorname{span}(B_{<k})$).

At inference, all reference documents are removed from the prompt (`0` extra doc tokens, `<1 ms` zero-forgetting hot-swap). Across a hardened **$n = 120$ programmatically disjoint executable unit-test suite** spanning 4 unseen libraries (`chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`; `88` single-library + `32` zero-shot 2-, 3-, and 4-way cross-library tests):

- **Outperforms Best-Case Oracle-Retrieved RAG (`+14.2` pts at `7.0×` fewer prompt tokens):** Unrouted 4-cartridge **Output-Subspace GS stacking (`0` docs, `192` tokens)** achieves **`101/120` (`84.2%` `[95% CI: 76.6–89.6%]`)** overall and **`26/32` (`81.2%`)** on zero-shot cross-library composition vs. **Best-Case Oracle-RAG** (`84/120 = 70.0%` `[61.3–77.5%]`, `1,337` tokens) and **Full 4-Doc Context** (`76/120 = 63.3%`, `3,520` tokens; paired McNemar **$p = 1.09 \times 10^{-5}$**, `18.3×` fewer tokens).
- **Causal Proof of Both Mechanisms:**
  1. **Top-64 Teacher-KL vs. Same-Size (`10 MB`) Pure-SFT LoRA (`kl = 0`) on identical training data:** Pure-SFT LoRAs degrade sharply on zero-shot cross-library composition (`12/32 = 37.5%` stacked; `15/32 = 46.9%` routed), whereas Teacher-KL preserves the shared base manifold (`+11/-1`, **$p = 0.0063$** routed; Cross-Lib **`71.9%` vs `46.9%`**, **$p = 0.0215$**).
  2. **Output-Subspace Gram-Schmidt ($B_k \perp \operatorname{span}(B_{<k})$):** Enforces zero linear-layer projection inner product $(\Delta W'_i x)^\top(\Delta W'_j x) = 0\ \forall x$ (`<50 ms` CPU QR; preserving rank $r$ when spans are independent and $N\cdot r \le d_{\text{out}}$), driving 4-cartridge off-diagonal overlap from `0.00463` → **`0.00000`** and lifting unrouted 4-way stacking by **`+23.4` percentage points (`73/120 → 101/120`, `60.8% → 84.2%`)** — exceeding even our routed bank (`97/120 = 80.8%`) with zero routing overhead.
- **Natural Subspace Orthogonality Across Domains:** Five independently compiled `10 MB` cartridges (4 Python libraries + a 7-table SQLite ERP schema) exhibit **`mean |cos| = 0.00331` (`99.67%` naturally orthogonal)** with zero orthogonality penalty (`99.92%` across `SQL ↔ Python`, `0.00077–0.00092`).
- **Generalizes Across Independent Library Pairs & Scales:** On independent Pair 2 (`glyphloom + quantaflux`, $n = 48$), Output-GS scores **`41/48 (85.4%)`** vs. `33/48 (68.8%)` Oracle-RAG. On the 26-test 2-library suite, `Qwen3-1.7B + 10 MB` (`61.5%`, `0` docs) exceeds `4.7×` larger Frozen `Qwen3-8B` 4-bit (`46.2%`, `0` docs) and approaches `Qwen3-8B` with both full manuals in context (`69.2%`).
- **Multi-Scale & Multi-Family Proof (`Qwen3-1.7B`, `Qwen3-8B`, AND `Meta-Llama-3.1-8B-Instruct` — No QK-Norm!):** Replicating the full `n = 120` causal ablation in BF16 on **`Meta-Llama-3.1-8B-Instruct`** (`20.4 MB` = `0.25%` of 8B, **no QK-Norm**) reveals that naive Pure-SFT LoRA stacking **collapses catastrophically to `21.7%` (`26/120`)**! Adding Top-64 Teacher-KL rescues **`+48.3` pts (`70.0%`, paired McNemar $p = 4.74 \times 10^{-15}$)**, and adding post-hoc Output-Subspace GS (`0.00000` linear projection cross-talk) adds **`+10.0` pts more (`80.0%`, `+58.3` pts over SFT, $p = 2.94 \times 10^{-19}$)**, while Routed reaches **`85.8%`** ($p = 7.63 \times 10^{-6}$ vs. Frozen, $p = 0.039$ vs. SFT Routed). On **`Qwen3-8B` BF16** (with QK-Norm), unrouted Teacher-KL reaches **`88.3%` (`106/120`)** at `18.3×` fewer tokens than Full 4-Doc.
- **Scales to $N = 8$ Libraries (`n = 98`, `36.6×` Prompt Compression) & Exposes Unrouted Stacking Degradation:** Across 8 isolated `10 MB` cartridges (`8×8` = 28-pair orthogonality reduced from `0.01206` → **`0.00000`** in `588.8 ms` CPU), Full 8-Doc Context balloons to **`6,178` tokens** and collapses to **`44.9%`** (`44/98`), and unprojected stacking collapses to **`10.2%`**. Norm-Preserving Output-GS rescues unrouted stacking by **`+36.7` pts (`10.2% → 46.9%`, paired McNemar $p = 2.84 \times 10^{-10}$)**, and our `<0.05 ms` CPU **Routed Bank** holds **`75.5%` (`74/98`)** at **`169` tokens** — beating Full 8-Doc Context by `+30.6` pts ($p = 2.39 \times 10^{-5}$) and Best-Case Oracle-RAG (`69.4%`, `1,307` tok) at `7.7×` fewer tokens.
- **Real-World Post-Cutoff 2026 PyPI Packages (`whenever==0.11.0` + `narwhals==2.30.0`, `n = 40`) & Input-Shape Ablation:** Natural overlap is **`mean |cos| = 0.00184 → 0.00000`** (`1.7B`) and **`0.00239 → 0.00000`** (`8B`). On **`Qwen3-8B` BF16**, zero-doc single-package accuracy jumps from Frozen `9/30 (30.0%, narwhals 1/15)` to **`26/30 (86.7%, narwhals 14/15 = 93.3%, p = 2.75e-4 vs. Frozen)`**; a controlled input-shape ablation (8 dict + 8 tuple-list `narwhals` practice tasks, `0` cross examples) lifts unrouted Output-GS by **`+10.0` pts (`60.0% → 70.0%`)** and breaks the cross-package floor (`0/10 → 2/10`, approaching 8B Oracle-RAG's `3/10`).
- **Zero-Training Blind Hidden-State Self-Gating Sparse MoE (`N = 8`, `16 KB` Keys, `0.24–0.28 ms/query`):** Extracting rank-4 SVD keys from frozen entry-layer (`layer 12`) hidden states in `7.5s` (**0 trained router params, 0 keywords**) hits **`19/24` (`79.2%`) Top-1** and **`13/24` (`54.2%`) Exact Subset** on a blind zero-keyword suite where keyword routing scores `0/24` (`0.0%`), and lifts end-to-end executable `N = 8` accuracy (`n = 98`) by **`+20.4` pts over unrouted Output-GS (`66/98 = 67.3%` vs. `46.9%`, paired McNemar $p = 8.21 \times 10^{-4}$)** — activating only `1.30/8` cartridges, beating Full 8-Doc Context (`44.9%`) by `+22.4` pts at `36.6×` fewer tokens, and **tying Upper-Bound Keyword Routing (`51/66`) on single-skill tasks** (overall gap vs. Keyword Router `72/98` is non-significant, $p = 0.146$).
- **Zero-Human Autonomous Compilation (`autocartridge.py`):** Given *only* raw `.py` source (zero human prompts or unit tests), Code-First Execution-Grounded Back-Translation with Exact Round-Trip Verification reaches `38.5%` (`10/26`) zero-doc vs. `23.1%` (`6/26`) 2-Doc Prompting.

---

## Key Figures & Verified Benchmarks

### 1. Hardened $n = 120$ Disjoint Benchmark & Causal Ablations (95% Wilson CIs)

![Hardened 120-Test Ablation Benchmark](figures/fig5_hardened_120_ablation.png)

| Regime (`Qwen/Qwen3-1.7B`, $n = 120$ Disjoint Tests) | Total (`120`) `[95% Wilson CI]` | Single (`88`) | Cross-Lib (`32`) | Pair 2 `GL+QF` (`48`) | Avg Prompt Tok |
|---|---:|---:|---:|---:|---:|
| Frozen Base (0 docs) | `50/120` (41.7% `[33.2–50.6%]`) | 43/88 | 7/32 (21.9%) | 21/48 | `192` |
| Full 4-Doc Context Stuffing | `76/120` (63.3% `[54.4–71.4%]`) | 62/88 | 14/32 (43.8%) | 34/48 | `3,520` |
| **Best-Case Oracle-RAG** *(exact relevant docs only)* | `84/120` (70.0% `[61.3–77.5%]`) | 63/88 | 21/32 (65.6%) | 33/48 | `1,337` |
| Ablation: Same-Size Pure-SFT LoRA Stack (`kl = 0`) | `78/120` (65.0% `[56.1–72.9%]`) | 66/88 | 12/32 (37.5%) | 34/48 | `192` |
| Ablation: Same-Size Pure-SFT LoRA Routed (`kl = 0`) | `87/120` (72.5% `[63.9–79.7%]`) | 72/88 | 15/32 (46.9%) | 39/48 | `192` |
| Ours: Teacher-KL Natural Stack (`0` docs, unrouted) | `73/120` (60.8% `[51.9–69.1%]`) | 54/88 | 19/32 (59.4%) | 33/48 | `192` |
| **Ours: Teacher-KL Routed Bank (`0` docs)** | **`97/120` (80.8% `[72.9–86.9%]`)** | **74/88** | **23/32 (71.9%)** | **40/48** | **`192`** |
| **Ours: Output-Subspace GS Stack (`0.000`, `0` docs, UNROUTED)** | **`101/120` (84.2% `[76.6–89.6%]`)** | **75/88** | **`26/32` (81.2%)** | **`41/48` (85.4%)** | **`192`** |

*Exact two-sided paired McNemar tests ($n = 120$): `Output-GS Stack vs 4-Doc Context`: `+29/-4`, $p = 1.09 \times 10^{-5}$ (Cross-Lib: `+14/-2`, $p = 0.0042$); `Teacher-KL Routed vs Best-Case Oracle-RAG`: `+18/-5`, $p = 0.0106$; `Teacher-KL Routed vs Same-Size Pure-SFT Routed`: `+11/-1`, $p = 0.0063$ (Cross-Lib: `+9/-1`, $p = 0.0215$).*

### 2. Multi-Scale (`1.7B → 8B`) & Multi-Family (`Llama-3.1-8B`, No QK-Norm!) Validation

![Multi-Family Llama-3.1-8B & Multi-Scale Transfer](figures/fig7_multifamily_and_llama.png)

| Regime ($n = 120$ Disjoint Tests) | `Qwen3-1.7B` (QK-Norm) | `Qwen3-8B` (QK-Norm) | **`Llama-3.1-8B` (No QK-Norm)** |
|---|---:|---:|---:|
| Frozen Base (`0` docs) | `41.7%` (`50/120`) | `79.2%` (`95/120`) | `70.8%` (`85/120`) |
| Full 4-Doc Context (`~3.5K` tok) | `63.3%` (`76/120`) | `99.2%` (`119/120`) | `95.8%` (`115/120`) |
| Best-Case Oracle-RAG (`~1.3K` tok) | `70.0%` (`84/120`) | `100.0%` (`120/120`) | `97.5%` (`117/120`) |
| Pure-SFT LoRA Stack (`kl = 0`, unrouted) | `65.0%` (`78/120`) | `85.0%` (`102/120`) | **`21.7%` (`26/120` — collapse!)** |
| Pure-SFT LoRA Routed (`kl = 0`) | `72.5%` (`87/120`) | `84.2%` (`101/120`) | `80.0%` (`96/120`) |
| **Ours: Teacher-KL Stack (unrouted, `0` docs)** | `60.8%` (`73/120`) | **`88.3%` (`106/120`)** | **`70.0%` (`84/120`, $p = 4.7 \times 10^{-15}$)** |
| **Ours: Output-GS Stack (`0.000`, unrouted)** | **`84.2%` (`101/120`)** | `85.8%` (`103/120`) | **`80.0%` (`96/120`, $p = 2.9 \times 10^{-19}$)** |
| **Ours: Teacher-KL Routed (`0` docs, `~200` tok)** | **`80.8%` (`97/120`)** | `85.8%` (`103/120`) | **`85.8%` (`103/120`, $p = 7.6 \times 10^{-6}$)** |

### 3. $N = 1 \to 2 \to 4 \to 8$ Scaling Law ($n = 98$) & Real-World 2026 PyPI Packages ($n = 40$)

![N=1..8 Scaling Law & Real-World 2026 PyPI](figures/fig6_n8_and_realworld.png)

| Regime (`Qwen/Qwen3-1.7B`, Library-Agnostic Prompt) | `N=1` (`10`) | `N=2` (`26`) | `N=4` (`50`) | **`N=8` (`98`: 66 single + 32 cross)** | `N=8` Prompt Tok |
|---|---:|---:|---:|---:|---:|
| Frozen Base (`0` docs) | `20.0%` | `19.2%` | `34.0%` | `34.7%` (`34/98`) | `169` |
| Full `N`-Doc Context | `60.0%` | `50.0%` | `58.0%` | `44.9%` (`44/98`) | `6,178` (`36.6×`) |
| Best-Case Oracle-RAG *(exact docs only)* | `60.0%` | `69.2%` | `72.0%` | `69.4%` (`68/98`) | `1,307` (`7.7×`) |
| Ours: Natural Stack (`0` docs, unrouted) | **`80.0%`** | `57.7%` | `60.0%` | `10.2%` (`10/98`) | `169` |
| **Ours: Output-GS Stack (`0.000`, 28 pairs, unrouted)** | — | **`73.1%`** | `66.0%` | **`46.9%` (`46/98`, `+36.7` pts, $p = 2.84 \times 10^{-10}$)** | **`169`** |
| **Ours: Routed Bank (`0` docs, `<0.05 ms` CPU)** | — | **`84.6%`** | **`82.0%`** | **`75.5%` (`74/98`, $p = 2.39 \times 10^{-5}$ vs 8-Doc)** | **`169`** |

### 4. Zero-Training Blind Hidden-State Self-Gating Sparse Orthogonal MoE (`N = 8`)

![Zero-Training Blind Hidden-State Self-Gating Sparse Orthogonal MoE](figures/fig8_self_gating_moe.png)

| Regime (`Qwen/Qwen3-1.7B`, `N = 8`) | Avg Active | Single (`66`) | Cross (`32`) | Total (`98`) `[95% CI]` | Blind-24 Top-1 / Exact |
|---|---:|---:|---:|---:|---:|
| Full 8-Doc Context (`6,178` tok) | — | 26/66 | 18/32 | `44/98` (44.9% `[35.4–54.8%]`) | — |
| Unrouted Output-GS 8-Stack (`0.000`) | `8.00 / 8` | 27/66 | 19/32 | `46/98` (46.9% `[37.4–56.8%]`) | — |
| **Ours: Self-Gating MoE (PracticeOnly, `0.24 ms/q`)** | **`1.40 / 8`** | **50/66** | 16/32 | **`66/98` (67.3% `[57.6–75.8%]`, $p = 8.21 \times 10^{-4}$)** | `20.8%` / `8.3%` |
| **Ours: Self-Gating MoE (CardAugmented, `0.28 ms/q`)** | **`1.30 / 8`** | **`51/66`** | 15/32 | **`66/98` (67.3% `[57.6–75.8%]`, $p = 1.19 \times 10^{-3}$)** | **`79.2%` / `54.2%`** |
| Upper-Bound Keyword Router | oracle kw | 51/66 | 21/32 | `72/98` (73.5% `[64.0–81.2%]`) | `0.0%` / `0.0%` |

### 5. $N = 1 \to 4$ Cross-Library Curve & David vs. Goliath

![N=1..4 Scaling Law & David vs Goliath](figures/fig4_n_scaling_law.png)

### 6. Natural 64-Matrix Subspace Orthogonality (Zero Orthogonality Penalty)

![Natural Subspace Orthogonality Across 64 Matrices](figures/fig1_orthogonality_64matrices.png)

### 7. Complementary Lab Foundations (120s Pretraining Speedrun & Zero-Forgetting Online TTT)

![Pretraining & Zero-Forgetting Online TTT](figures/fig3_pretrain_and_ttt.png)

---

## Positioning in 2025–2026 Literature
OrthoCartridges builds directly on recent work in context internalization (*Cartridges*, Hazy Research 2025; *Doc-to-LoRA*, Sakana AI 2026; *Context Distillation as Latent Memory Management*, 2026) and orthogonal LoRA merging (*O-LoRA*, *OSRM*, *DO-Merging*, *OPLoRA*, *OrthoMerge*, *Rethinking Inter-LoRA Orthogonality*, 2025–2026). Recent studies observed that geometric orthogonality alone does not produce semantic compositionality; our controlled $n = 120$ ablation resolves this gap by showing **both** Top-64 Teacher-KL (preserving cross-skill synthesis) and post-hoc `<50 ms` CPU QR Output-Subspace GS (eliminating multi-matrix activation interference) are required—without KV-cache overhead or meta-trained hypernetworks.

## Honest Limitations & Methodological Caveats
- **Linear Orthogonality vs. Behavioral Independence & Projection Geometry ($N = 8$):** Exact `0.00000` Output-GS eliminates linear-layer projection inner products ($\Delta W'_i x \perp \Delta W'_j x$), not post-nonlinearity behavioral interference after RMSNorm/SiLU/Attention—which is why static unrouted stacking still drops at $N = 8$ (`46.9%` unrouted vs. `75.5%` keyword-routed). Moreover, Gram-Schmidt preserves rank only when column spaces are linearly independent ($N \cdot r \le d_{\text{out}}$), introduces projection distortion, and depends on cartridge ordering. Our zero-training hidden-state Self-Gating MoE ([self_gating_moe_cartridges.py](experiments/online_ttt/self_gating_moe_cartridges.py)) recovers much of that gap without keywords (`67.3%`, tying keyword routing `51/66` on single-skill tasks), while multi-skill blind recall (`15–16/32` cross vs. `21/32`) motivates adaptive multi-slot gating.
- **Unresolved Controls & Single-Seed Scope (v1):** Our v1 ablations do not yet include the full $2 \times 2$ cell (`Pure-SFT + Output-GS`), a norm-matched unprojected control separating orthogonality from effective norm scaling, fixed-task distractor sweeps (holding tasks constant while adding irrelevant cartridges rather than expanding the task suite with $N$), projection-order permutations, or multi-seed sweeps (`--seed`). Treat v1 results as empirical evidence on the tested configurations rather than an unconditional scaling law.
- **Scale Shift at 8B (`3.5K` Prompt Tokens):** On 8B models, `3.5K` tokens sits below the model's context wall (`95.8–99.2%` Full 4-Doc), so cartridges deliver `17–18×` token compression (`85.8–88.3%` zero-doc) rather than exceeding full-context accuracy; demonstrating 8B+ accuracy wins over full context requires repo-scale `25K–50K` token benchmarks.
- **Teacher Ceiling & Pandas Priors on Real 2026 PyPI:** On 7-table SQLite ERP (`meridian_erp`) and `whenever + narwhals` cross-package pipelines, self-distillation is bounded by Wake-1 verification and strong pandas priors (`narwhals.DataFrame`); input-shape diversity improves unrouted Output-GS by `+10` pts (`60% → 70%`, cross `0/10 → 2/10`) and denser schema/asymmetric teacher distillation remains open work.
- **Zero-Human Curriculum Gap & Training-Seed Variance:** Using tiny `1.7B` as its own task inventor (`38.5%`) trails human-authored practice tasks (`61.5%`); multi-seed sweeps (`--seed`) remain future work.

---

## Quick Reproduction (`uv` + OS-Portable Windows / Linux / Colab)

```bash
# 1. Zero-GPU CPU verification of all suites (120 + 98 + 40 tests), disjointness & QR orthogonalizer
uv run python -u experiments/online_ttt/eval_hardened_120.py --dry-run-cpu
uv run python -u experiments/online_ttt/n8_cartridge_scaling.py --dry-run-cpu
uv run python -u experiments/online_ttt/realworld_pypi_cartridges.py --dry-run-cpu
uv run python -u experiments/online_ttt/self_gating_moe_cartridges.py --dry-run-cpu
uv run python -u experiments/online_ttt/autocartridge.py --dry-run-cpu

# 2. Inspect & verify 64-matrix orthogonality on saved 10 MB cartridges (CPU, <200 ms)
uv run python scripts/cartridge_cli.py ortho-check checkpoints/cartridge_chronoforge_4lib.pt checkpoints/cartridge_vectraflow_4lib.pt checkpoints/cartridge_glyphloom_4lib.pt checkpoints/cartridge_quantaflux_4lib.pt

# 3. Reproduce Hardened n=120, N=1..8 Scaling Law, Blind Self-Gating MoE & Real-World 2026 PyPI (--model-id / --seed)
uv run python -u experiments/online_ttt/eval_hardened_120.py --model-id Qwen/Qwen3-1.7B
uv run python -u experiments/online_ttt/n8_cartridge_scaling.py --model-id Qwen/Qwen3-1.7B
uv run python -u experiments/online_ttt/self_gating_moe_cartridges.py --auto-compile --model-id Qwen/Qwen3-1.7B
uv run python -u experiments/online_ttt/realworld_pypi_cartridges.py --model-id Qwen/Qwen3-1.7B

# 4. Regenerate all 8 publication figures on CPU
uv run python -u scripts/make_figures.py
```

See [paper/main.tex](paper/main.tex) and [paper/draft.md](paper/draft.md) for the full technical report, proofs, and 2025–2026 literature comparison. MIT License.
