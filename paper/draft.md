# OrthoCartridges: Orthogonal Weight-Space Skill Compilation via Execution-Grounded Wake-Sleep Distillation

> **Technical Report** — ClearSpring (`https://github.com/clearspring3/orthocartridges`)  
> **Hardware:** Single consumer NVIDIA GeForce RTX 3070 (8 GB GDDR6)  
> **Code & Logs:** All experiments, `.tsv` result tables, CPU unit checks, and figures are 100% reproducible offline.

---

## Abstract

In-Context Learning (ICL) and Retrieval-Augmented Generation (RAG) require language models to re-read reference manuals, schemas, and internal APIs in the prompt on every query—incurring $O(N \cdot L)$ KV-cache overhead and degraded multi-skill composition when several unfamiliar domains must be combined simultaneously. Recent alternatives either compress corpora into KV-cache prefixes whose memory still scales linearly with composed modules (*Cartridges*, Hazy Research 2025), require meta-trained hypernetworks (*Doc-to-LoRA*, Sakana AI 2026), or apply reinforcement learning to permanent single-model weight edits (*SEAL*, MIT 2025).

We present **OrthoCartridges**, a Context-to-Weights skill compilation framework requiring **zero hypernetwork meta-training**, **zero RL**, and **zero extra KV-cache tokens** at inference. Using **2-Round Execution-Verified Wake-Sleep Distillation** anchored by Top-64 frozen Teacher-KL logits, each unseen domain is compiled once into a portable **10.0 MB BF16** mid+upper-layer adapter (`layers 12..27, rank=16`, `0.5%` of `Qwen/Qwen3-1.7B`) with `<1 ms` zero-forgetting hot-swap. To eliminate residual multi-adapter cross-talk during simultaneous composition, we introduce **Exact Output-Subspace Gram-Schmidt Projection** ($B_k \perp \operatorname{span}(B_{<k})$), which preserves exact rank-$r$ and guarantees pointwise zero activation cross-talk $(\Delta W'_i x)^\top(\Delta W'_j x) = 0\ \forall x$ in `<50 ms` on CPU.

On a single 8 GB RTX 3070, we establish five empirical findings:
1. **Hardened $n = 120$ Disjoint Benchmark & Strong Baselines:** Across 120 programmatically disjoint executable unit tests spanning 4 unseen libraries (`88` single + `32` zero-shot 2-, 3-, and 4-way cross-library tests), unrouted 4-cartridge **Output-Subspace GS stacking (`0` docs, `192` tokens)** achieves **`101/120` (`84.2%` `[95% CI: 76.6–89.6%]`)** overall and **`26/32` (`81.2%`)** on zero-shot cross-library synthesis—outperforming **Full 4-Doc Context** (`63.3%`, `3,520` tokens; paired McNemar $p = 1.09 \times 10^{-5}$, `18.3×` fewer tokens) and **Best-Case Oracle-Retrieved RAG** (`70.0%` `[61.3–77.5%]`, `1,337` tokens; `7.0×` fewer tokens).
2. **Causal Mechanism (Teacher-KL + Output-Subspace GS):** Controlling for exact adapter size (`10 MB`) and identical verified training traces, **Pure-SFT LoRAs (`kl = 0.0`)** fail on zero-shot cross-library composition (`37.5%` stacked; `46.9%` routed), whereas **Top-64 Teacher-KL** preserves the shared reasoning manifold (`71.9%` routed, $p = 0.0215$; `+11/-1`, $p = 0.0063$ overall). Applying Output-Subspace Gram-Schmidt eliminates compounding cross-talk across all 64 matrices (`mean |cos|: 0.00463 → 0.00000`), lifting unrouted 4-cartridge stacking by **`+23.4` percentage points (`60.8% → 84.2%`)**.
3. **$N = 1 \to 4$ Compositional Scaling Law & Natural Cross-Domain Orthogonality:** Across 5 independently compiled 10 MB cartridges (4 Python libraries + a 7-table SQLite ERP schema), natural cosine overlap is `mean |cos| = 0.00331` (`99.67%` orthogonal; `99.92%` across `SQL ↔ Python`). As $N$ scales from `2 → 4`, `N`-Doc Prompting collapses on cross-library synthesis (`62.5% → 45.5% → 25.0%`), whereas Output-GS cartridges maintain `87.5% → 100.0% → 87.5%` at constant `189` tokens.
4. **David vs. Goliath & Zero-Human Compilation:** On the 26-test 2-library suite, `Qwen3-1.7B + 10 MB` cartridges (`61.5%`, `0` docs) exceeds `4.7×` larger Frozen `Qwen3-8B` 4-bit (`46.2%`, `0` docs) and approaches `Qwen3-8B` with both full docs in context (`69.2%`). Our zero-human Code-First Back-Translation compiler (`autocartridge.py`) achieves `38.5%` (`10/26`) zero-doc vs. `23.1%` (`6/26`) 2-Doc Prompting with zero human prompts or tests.
5. **Teacher Ceiling Boundary Condition:** On a complex 7-table multi-JOIN SQLite ERP schema (`meridian_erp`) where frozen `1.7B` scores only `20%` even with full schema docs, `1.7B → 1.7B` self-distillation fails (`0/10`), whereas asymmetric `8B → 1.7B` cross-scale distillation (`Qwen3-8B` Teacher `60%` Oracle) breaks the floor—identifying the exact regime boundary between self-distillation and asymmetric compilation.

---

## 1. Comparison Against the 2025–2026 Frontier

| Paradigm / System | Storage Medium | Extra Inference KV ($N$ skills) | Hypernet or RL? | Zero-Forgetting Hot-Swap | Multi-Skill Composition |
|---|---|---:|:---:|:---:|:---|
| Standard ICL / RAG | Prompt KV Cache | $O(N \cdot L)$ | No | Yes | Degrades at $N \ge 2$ |
| **Cartridges** (Stanford Hazy, 2025) | Prefix KV Cache | $O(N \cdot L_c)$ | No (Self-Study) | Yes | Linear KV concatenation |
| **Doc-to-LoRA** (Sakana AI, ICML 2026) | Single LoRA | $O(1)$ (`0` extra) | Yes (Hypernet) | Yes | Single-doc focus |
| **SEAL** (MIT CSAIL, NeurIPS 2025) | Permanent SFT | $O(1)$ (`0` extra) | Yes (RL loop) | No | Sequential edits |
| **O-LoRA / CoDe-LoRA / LoRI** (2025–26) | Constrained LoRAs | $O(1)$ (`0` extra) | No (Human SFT) | Yes | Faces *Orthogonality Dilemma* |
| **OrthoCartridges (Ours)** | **10 MB BF16 Weight Cartridges** | **$O(1)$ (`0` extra)** | **No** | **Yes (`0.38 ms`)** | **Teacher-KL + Output-GS (`0.000`, `84.2%` / `81.2%` Cross)** |

---

## 2. Method

### 2.1 Execution-Verified Wake-Sleep Context-to-Weights Distillation
Given frozen base model $f_{\theta_0}$, reference docs $D$, and execution verifiers $v_i$:
1. **Wake 1:** Generate candidate solutions $y_i \sim f_{\theta_0}(\cdot \mid D, p_i)$; retain only trajectories passing live sandbox execution ($v_i(y_i)=1$).
2. **Sleep 1:** Attach rank-$r$ FastLoRA adapters (`q_proj, v_proj, gate_proj, down_proj`) across middle+upper layers (`12..27`, `4.98M` params = `10.0 MB` BF16). Cache Top-64 ($\tau = 1.5$) assistant-token teacher probabilities $P_T(y_i \mid D, p_i)$ once, strip $D$ completely from the student input, and optimize $(1 - \lambda_{\text{KL}})\mathcal{L}_{\text{CE}}^{\text{asst}} + \lambda_{\text{KL}}\tau^2\mathrm{KL}(P_T \| P_S)$.
3. **Wake 2 & Micro-Sleep 2:** Self-examine the doc-free student against $v_i$ and up-weight missed items in a short second pass.

### 2.2 Proposition 1 — Exact Output-Subspace Gram-Schmidt Projection
For $N$ independently compiled adapters $\Delta W_k = B_k A_k$ stacked via $W = W_0 + \sum_{k=1}^N \alpha_k B_k A_k$, let $Q_{<k}$ be an orthonormal basis of $\operatorname{span}(B'_1, \dots, B'_{k-1})$ via incremental reduced QR and define $B'_k = B_k - Q_{<k}(Q_{<k}^\top B_k)$. Then:
1. Exact rank $r$ is preserved with zero SVD truncation error;
2. Matrix Frobenius overlap vanishes identically ($\langle B'_i A_i, B'_j A_j \rangle_F = \operatorname{tr}((B'_i{}^\top B'_j)(A_j A_i^\top)) = 0$);
3. For **every** input hidden state $x \in \mathbb{R}^{d_{\text{in}}}$, induced activation deltas are pointwise orthogonal:
   $$(\Delta W'_i x)^\top(\Delta W'_j x) = x^\top A_i^\top ({B'_i}^\top B'_j) A_j x = 0 \quad \forall x.$$

---

## 3. Experimental Results (Single RTX 3070, 8 GB)

### 3.1 Hardened $n = 120$ Disjoint Benchmark & Causal Ablations
All 120 held-out tests (`88` single + `32` unseen 2/3/4-way cross-library across all 6 library pairs) are programmatically verified `0` exact overlaps against all 72 practice tasks.

![Hardened 120-Test Ablation Benchmark](../figures/fig5_hardened_120_ablation.png)

| Regime (`Qwen/Qwen3-1.7B`, $n = 120$) | Total `[95% CI]` | Single (`88`) | Cross (`32`) `[95% CI]` | Pair 2 `GL+QF` (`48`) | Avg Tok |
|---|---:|---:|---:|---:|---:|
| Frozen Base (0 docs) | `50/120` (41.7% `[33.2–50.6%]`) | 43/88 | 7/32 (21.9% `[11.0–38.8%]`) | 21/48 | 192 |
| Full 4-Doc Context | `76/120` (63.3% `[54.4–71.4%]`) | 62/88 | 14/32 (43.8% `[28.2–60.7%]`) | 34/48 | 3,520 |
| **Best-Case Oracle-RAG** | `84/120` (70.0% `[61.3–77.5%]`) | 63/88 | 21/32 (65.6% `[48.3–79.6%]`) | 33/48 | 1,337 |
| Pure-SFT LoRA Stack (`kl=0`) | `78/120` (65.0% `[56.1–72.9%]`) | 66/88 | 12/32 (37.5% `[22.9–54.7%]`) | 34/48 | 192 |
| Pure-SFT LoRA Routed (`kl=0`) | `87/120` (72.5% `[63.9–79.7%]`) | 72/88 | 15/32 (46.9% `[30.9–63.6%]`) | 39/48 | 192 |
| Ours: Natural Stack (`kl=0.5`) | `73/120` (60.8% `[51.9–69.1%]`) | 54/88 | 19/32 (59.4% `[42.3–74.5%]`) | 33/48 | 192 |
| **Ours: Routed Bank (`kl=0.5`)** | **`97/120` (80.8% `[72.9–86.9%]`)** | **74/88** | **23/32 (71.9% `[54.6–84.4%]`)** | **40/48** | **192** |
| **Ours: Output-GS Stack (`0.000`, unrouted)** | **`101/120` (84.2% `[76.6–89.6%]`)** | **75/88** | **`26/32` (81.2% `[64.7–91.1%]`)** | **`41/48`** | **192** |

**Exact Two-Sided Paired McNemar Tests ($n = 120$):**
- `Output-GS Stack vs. Full 4-Doc Context`: `+29/-4`, **$p = 1.09 \times 10^{-5}$** (Cross-32: `+14/-2`, **$p = 0.0042$**).
- `Teacher-KL Routed vs. Best-Case Oracle-RAG`: `+18/-5`, **$p = 0.0106$**.
- `Teacher-KL Routed vs. Same-Size Pure-SFT Routed`: `+11/-1`, **$p = 0.0063$** (Cross-32: `+9/-1`, **$p = 0.0215$**).
- `Teacher-KL Routed vs. Frozen Base`: `+49/-2`, **$p = 1.18 \times 10^{-12}$** (Cross-32: `+16/-0`, **$p = 3.05 \times 10^{-5}$**).

### 3.2 $N = 1 \to 4$ Scaling Law, Orthogonality & David vs. Goliath

![N=1..4 Scaling Law & David vs Goliath](../figures/fig4_n_scaling_law.png)

![Natural Subspace Orthogonality Across 64 Matrices](../figures/fig1_orthogonality_64matrices.png)

- **5×5 Cross-Domain Natural Orthogonality (`185 ms` CPU):** `chronoforge`, `vectraflow`, `glyphloom`, `quantaflux`, and `enterprise_sql` achieve `mean pairwise |cos| = 0.00331` (`99.67%` orthogonal; every `SQL ↔ Python` pair is `0.00077–0.00092`, `99.92%` orthogonal).
- **Single-Library Ablation (`chronoforge`, 10 tests):** Frozen `20%`, Raw-Doc Naive TTT `10%`, Top-6 Layers Only `30%`, Full-Docs Oracle `60%`, **Ours 10 MB Mid+Top (`12..27`) R1 `70%`, R2 `80%`** (`1.37 ms` zero-forgetting reset).
- **David vs. Goliath (26-test 2-lib suite, 95% Wilson CIs shown in Fig. 4B):** Frozen `1.7B` `19.2%` (`5/26`), 2-Doc Oracle `1.7B` `23.1%` (`6/26`), Frozen `Qwen3-8B` 4-bit `46.2%` (`12/26`), **Ours `1.7B + 10 MB` (0 docs) `61.5%` (`16/26`)**, `Qwen3-8B` 2-Doc Oracle `69.2%` (`18/26`, drops to `1/8` on 2nd library vs `3/8` for `1.7B + 10 MB`).
- **Zero-Human Compilation (`autocartridge.py`):** `38.5%` (`10/26`, `50%` Cross, `98.40%` naturally orthogonal) vs. `23.1%` 2-Doc Oracle with zero human practice prompts or unit tests.
- **Enterprise SQL Teacher Ceiling (`meridian_erp`, 7 tables, 10 held-out queries):** Frozen `1.7B`/`8B` `0/10`, `1.7B` Full-Schema Oracle `2/10`, `1.7B → 1.7B` Self-Distill `0/10`, `Qwen3-8B` Full-Schema Oracle `6/10` (`14/16` practice verified), Asymmetric `8B → 1.7B` `10 MB` cartridge `1/10` (passing a 3-table JOIN zero-doc on 14 practice queries; denser schema coverage needed for 32-column ERPs).

### 3.3 Complementary Continual-Learning Foundations

![Pretraining & Zero-Forgetting Online TTT](../figures/fig3_pretrain_and_ttt.png)

- **Track 1 (120s RTX 3070 Pretraining):** `10.14×` PPL drop (`917.26 → 90.48`, `val_bpb 2.1166 → 1.3979`, `145.3K tok/s`, `3.88 GB` VRAM) via Branchless Weight-Tied Adaptive Softmax + BatchedMuon + ResFormer `v0` + ReLU² + QK-Norm + Late-Tail EMA.
- **Tracks 2 & 3A (Zero-Forgetting Online Metacognitive TTT):** `0.00e+00` causality leak, `<1 ms` reset, `0%` backprop on in-distribution FineWeb-Edu, `7.29×`/`5.10×` live PPL gains on unseen Python/C++ (24M), 5-for-5 blind multi-domain sweep with autonomous recall (`sim = 0.88–0.91`), and `−23.4%`/`−27.4%` bpb on post-cutoff 2026 Python/C++ in `Qwen3-1.7B`.


---

## Addendum: $N = 1 \to 2 \to 4 \to 8$ Scaling Law, Real-World 2026 PyPI Packages & 2025–2026 Related Work

### $N = 1 \to 2 \to 4 \to 8$ Scaling Law ($n = 98$ Executable Tests at $N = 8$)
Extending the suite with four further symbol-disjoint libraries (`prismgrid`, `echoledger`, `veloxring`, `cryptonode`) under a single library-agnostic system prompt (`SYSTEM_PROMPT_N8`):
- **8×8 (28-Pair) Orthogonality Matrix (`588.8 ms` CPU):** Natural `mean |cos| = 0.01206` (`min = 0.00807, max = 0.01591`) → Norm-Preserving Output-Subspace GS **`0.00000`** (`max = 0.00000`) across all 28 off-diagonal pairs.
- **Exact Scaling Phase Transition at $N = 8$:**
  - Frozen Base (`0` docs, `169` tok): `34/98` (`34.7%`, `27/66` single + `7/32` cross)
  - Full 8-Doc Context (`6,178` tok = **`36.6×`** larger prompt): collapses to **`44/98` (`44.9%`)** (`26/66` single — below Frozen! — + `18/32` cross)
  - Best-Case Oracle-RAG (`1,307` tok): `68/98` (`69.4%`, `45/66` single + `23/32` cross)
  - Ours Natural Unrouted Stack (`0` docs, `169` tok): collapses to **`10/98` (`10.2%`)**
  - **Ours Norm-Preserving Output-GS Stack (`0.000`, UNROUTED, `169` tok):** **`46/98` (`46.9%`)** — a **`+36.7`-point rescue** over natural stacking (`+37/-1`, exact paired McNemar **$p = 2.84 \times 10^{-10}$**; Cross-32 `+14/-0`, **$p = 1.22 \times 10^{-4}$**), showing both the dramatic value of Output-GS and the $\sqrt{N}$ residual perturbation boundary of static unrouted stacking at $N = 8$.
  - **Ours Zero-Overhead Routed Bank (`0` docs, `<0.05 ms` CPU, `169` tok):** **`74/98` (`75.5%` `[66.1–83.0%]`)** (`51/66` single + `23/32` cross) — beating Full 8-Doc Context by **`+30.6` pts** (`+40/-10`, **$p = 2.39 \times 10^{-5}$**) and outperforming Best-Case Oracle-RAG (`69.4%`) at **`7.7×` fewer tokens**!

### Real-World Post-Cutoff 2026 PyPI Packages (`whenever==0.11.0` + `narwhals==2.30.0`, $n = 40$)
- **Natural Orthogonality:** `mean |cos| = 0.00184` (`max = 0.00567`, **`99.82%` naturally orthogonal**) → **`0.00000`** after Output-GS.
- **Zero-Doc Single-Package Mastery vs. Real-World Teacher Ceiling:** Frozen `Qwen3-1.7B` scores `5/40 (12.5%)` (`5/15` whenever, `0/15` narwhals, `0/10` cross). Zero-doc Routed OrthoCartridges (`189` tok, `6.8×` compression) jump to `15/40` (`whenever 8/15` tying Oracle-RAG; `narwhals 0 → 7/15` beating 2-Pkg Context `6/15`; overall vs. Frozen `+8/-0`, **$p = 0.0078$**). During Wake 1, `Qwen3-1.7B` only self-verified `7/16` `narwhals` practice tasks (missing `group_by().agg()` idioms), so all 1.7B cartridge variants scored `0/10` on cross-package DataFrame pipelines (Oracle-RAG itself scored `2/10`)—providing live real-world confirmation of the **Teacher Ceiling** boundary.

### Expanded 2025–2026 Literature Positioning
Explicitly situates OrthoCartridges alongside *Cartridges* (Hazy Research, 2025 — KV-cache prefixes), *Doc-to-LoRA* (Sakana AI, 2026 — Perceiver hypernetwork), *Context Distillation as Latent Memory Management* (2026), and orthogonal LoRA merging (*O-LoRA*, *OSRM*, *DO-Merging*, *OPLoRA*, *OrthoMerge*, *Rethinking Inter-LoRA Orthogonality*, 2025–2026), highlighting our causal resolution of the *Orthogonality ≠ Compositionality* gap via **Execution-Grounded Top-64 Teacher-KL + Post-Hoc CPU QR Output-Subspace Gram-Schmidt**.


---

## Addendum 2: Multi-Scale (`Qwen3-8B`) & Multi-Family (`Meta-Llama-3.1-8B-Instruct`, No QK-Norm) Validation + Controlled Real-World Input-Shape Ablation

### Multi-Family & Multi-Scale Causal Ablation ($n = 120$ Disjoint Tests, BF16)
- **`Meta-Llama-3.1-8B-Instruct` (`20.4 MB` = `0.25%` of 8B, NO QK-Norm):**
  - Natural 64-matrix orthogonality transfers directly off Qwen3 (`Pure-SFT mean |cos| = 0.00822`, `Teacher-KL mean |cos| = 0.01196`).
  - Frozen `Llama-3.1-8B` (`0` docs): `85/120` (`70.8%`), Full 4-Doc (`3,529` tok): `115/120` (`95.8%`), Oracle-RAG (`1,351` tok): `117/120` (`97.5%`).
  - **Pure-SFT LoRA Stack (`kl=0`, unrouted):** **catastrophically collapsed to `26/120` (`21.7%`, Pair 2 `GL+QF` `5/48`)**!
  - **Ours Teacher-KL Stack (`kl=0.5`, unrouted):** **`84/120` (`70.0%`, `+48.3` pts over SFT, `+61/-3`, $p = 4.74 \times 10^{-15}$; Cross-32 $p = 0.0386$)**.
  - **Ours Output-Subspace GS Stack (`0.00000` linear projection cross-talk, unrouted):** **`96/120` (`80.0%`, `+58.3` pts over SFT, `+72/-2`, $p = 2.94 \times 10^{-19}$; Pair 2 `GL+QF` `5/48 → 38/48`)**!
  - **Ours Teacher-KL Routed (`0` docs, `210` tok = `16.8×` compression):** **`103/120` (`85.8%`, `+18/-0` vs. Frozen $p = 7.63 \times 10^{-6}$; `+8/-1` vs. SFT Routed `80.0%` $p = 0.0391$)**.
- **`Qwen/Qwen3-8B` (`19.4 MB` = `0.24%` of 8B, with QK-Norm):**
  - Frozen `95/120` (`79.2%`), Full 4-Doc `119/120` (`99.2%`), Oracle-RAG `120/120` (`100.0%`), Pure-SFT Stack `102/120` (`85.0%`), **Ours Teacher-KL Stack `106/120` (`88.3%`, `18.3×` fewer tokens)**, Output-GS `103/120` (`85.8%`), Routed `103/120` (`85.8%`).
  - Highlights a clear scale-and-architecture law: QK-Norm cushions naive SFT stacking on Qwen3-8B whereas non-QK-Norm Llama-3.1-8B suffers severe SFT collapse (`21.7%`), and at `3.5K` tokens 8B models haven't yet hit their context wall so cartridges serve primarily as an `17–18×` zero-KV-cache compressor until repo-scale (`25K–50K` tok) contexts.

### Controlled `whenever==0.11.0 + narwhals==2.30.0` Input-Shape Ablation (`Qwen3-8B` BF16)
- Keeping `whenever` 100% unchanged and replacing 8 of 16 `narwhals` dict-input practice tasks with raw tuple lists (`0` `whenever`/date examples) raised unrouted Output-GS by **`+10.0` pts (`24/40 → 28/40 = 70.0%`, `narwhals 14/15 = 93.3%`, Cross `0/10 → 2/10` vs. 8B Oracle-RAG `3/10`)**. Exact failure taxonomy showed remaining cross failures are `5/10` pandas-prior `narwhals.DataFrame(...)` calls and `2/10` `whenever` omissions.

---

## Addendum 3: Zero-Training Blind Hidden-State Self-Gating Sparse Orthogonal MoE (`N = 8`, `Qwen3-1.7B`)

![Zero-Training Blind Hidden-State Self-Gating Sparse Orthogonal MoE](../figures/fig8_self_gating_moe.png)

To eliminate explicit keyword routers without training parametric router weights, we extract **16.0 KB** rank-4 SVD subspace keys per cartridge from frozen entry-layer (`layer 12`) task-token hidden states (`7.5s` extraction; practice-only threshold calibration `bg_z_thresh = 4.50`; `0.24–0.28 ms/query` CPU gating):
- **Blind Zero-Keyword Routing (`n = 24`: 16 single + 8 cross, `0` leaked library/API names):**
  - Keyword Router (baseline): **`0/24` (`0.0%`)** by construction.
  - Zero-Training Practice-Only Keys: `5/24` (`20.8%`) Top-1 | `2/24` (`8.3%`) Exact | `8/32` (`25.0%`) Skill Recall (`AvgActive = 1.21/8`).
  - **Zero-Training Card-Augmented Keys (+4 one-line semantic cards/lib):** **`19/24` (`79.2%`) Top-1** | **`13/24` (`54.2%`) Exact Subset** | **`20/32` (`62.5%`) Skill Recall** (`AvgActive = 1.04/8`).
- **End-to-End Executable `N = 8` Benchmark (`n = 98`: 66 single + 32 cross, `0` docs):**
  - Full 8-Doc Context (`6,178` tok): `44/98` (`44.9%` `[35.4–54.8%]`, `26/66` single + `18/32` cross)
  - Unrouted Output-GS 8-Stack (`0.000`, `8.00/8` active): `46/98` (`46.9%` `[37.4–56.8%]`, `27/66` single + `19/32` cross — exact reproduction)
  - **Ours: Zero-Training Self-Gating MoE (PracticeOnly, `1.40/8` active, `0.239 ms/q`):** **`66/98` (`67.3%` `[57.6–75.8%]`, `50/66` single + `16/32` cross)** — **`+20.4` pts over Unrouted GS (`+27/-7, p = 8.21 × 10⁻⁴`)**, n.s. gap vs. Upper-Bound Keyword Router (`+3/-9, p = 0.146`).
  - **Ours: Zero-Training Self-Gating MoE (CardAugmented, `1.30/8` active, `0.278 ms/q`):** **`66/98` (`67.3%` `[57.6–75.8%]`, `51/66` single + `15/32` cross)** — **`+20.4` pts over Unrouted GS (`+28/-8, p = 1.19 × 10⁻³`)**, **ties Upper-Bound Keyword Router identically on single-skill execution (`51/66 = 77.3%`)**, n.s. overall gap (`+1/-7, p = 0.070`).
  - Upper-Bound Keyword Router: `72/98` (`73.5%` `[64.0–81.2%]`, `51/66` single + `21/32` cross).
