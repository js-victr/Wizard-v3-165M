# Wizard v3-165M — Native 1.58-bit Hybrid LLM (`61.9 MiB`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-v0.1_(61.87_MiB)-brightgreen.svg)](https://github.com/js-victr/Wizard-v3-165M/releases/tag/v0.1)
[![Parameters](https://img.shields.io/badge/Params-163M_(100%25_Dense)-orange.svg)](#architecture-overview-high-level)
[![CPU Speed](https://img.shields.io/badge/Laptop_CPU-~200_tok%2Fs-purple.svg)](#5-cpu-inference-performance--numerical-parity)

**Wizard v3-165M** is a **163M-parameter (`136.5M` non-embedding body) native 1.58-bit ternary language model** built on a **3:1 Hybrid Architecture** (75% linear-time Gated DeltaNet + 25% Global GQA attention) with a compact INT8 factorized vocabulary.

Trained from scratch on **2.00B tokens** of the public `DataDecide` FineWeb-Edu recipe, the entire packed model occupies **`61.87 MiB` (`64,874,752` bytes)** — **`5.9×` smaller than BF16** and **`2.25×` smaller than GGML `Q4_0`** — uses **`4.5×` less KV cache**, and runs at **`~200 tok/s` on a standard laptop CPU** in `70–85 MiB` total RAM.

> **Scope & Transparency:** This release is a **base pretrained research checkpoint** (`163M` parameters, `2.00B` English tokens) intended for scientific verification, edge/CPU benchmarking, and downstream experimentation. It is **not** an instruction-tuned chat assistant.

---

## Download Weights (`v0.1`)

- **Model artifact (WSD Final):** [`wizard_v3_165m_1999M.wzv3`](https://github.com/js-victr/Wizard-v3-165M/releases/tag/v0.1) (`61.87 MiB` / `64,874,752` bytes)
- **SHA-256:** `ad5f14191628367cc50d68a4b427a1e3d0aeba3f09b85edec8f433290863c5ed` ([`results/SHA256SUMS.txt`](results/SHA256SUMS.txt))
- **Audit logs:** [`results/raiox_summary.md`](results/raiox_summary.md) • [`results/parity_4096_report.json`](results/parity_4096_report.json)

---

## Key Highlights

- **Ultra-Compact Footprint (`61.87 MiB`):** Native `{-1, 0, +1}` ternary hidden projections + compact INT8 factorized vocabulary. Fits comfortably inside CPU caches and low-memory edge devices (`70.7–85.4 MiB` Peak RSS up to `2,048`-token context).
- **Strong Out-of-Distribution Generalization (Even Without Cooldown):** At the exact same `1.97B`-token budget — **with zero learning-rate cooldown** — Wizard v3 (`61.9 MiB`) ties `DataDecide-150M BF16` (`363.4 MiB`, `5.9×` larger) on FineWeb-Edu and outperforms it by **`-11.5%` PPL on unseen WikiText-103** (`60/61` articles) and **`-8.8%` PPL on unseen PG19** (`100/100` books). Adding our WSD cooldown widens the lead to **`-23.6%` PPL on WikiText-103** and **`-19.9%` PPL on PG19** (`100%` document win rate).
- **Long-Context Recall (`Passkey` up to `1,984` tokens):** **`81.2%–87.5%`** exact 5-digit greedy generation (`100%` forced-choice), compared to **`33.3%`** for `DataDecide-150M @ 1.97B BF16` and **`56.2%`** even for `DataDecide-150M @ 15.0B` (`7.5×` more tokens).
- **Fast Dependency-Free CPU Inference:** **`197.0 / 160.1 / 125.9 tok/s`** (up to `209 tok/s` decode) at `128 / 1,024 / 1,984` context on an Intel Core i5-1335U laptop CPU, with verified numerical parity (`|ΔNLL| = 0.00028` nat, `cos = 0.99997` across `4,096` paired targets from position `0` to `2,048`).

---

## Architecture Overview (High Level)

| Property | Specification |
|---|---|
| Total / Body Parameters | `163.0M` / `136.5M` (100% dense active) |
| Weight Precision | Native `1.58-bit` (`{-1, 0, +1}`) hidden layers + `INT8` factorized vocabulary |
| Sequence Mixer | **3:1 Hybrid** (12 Gated DeltaNet layers with full Householder `β ∈ (0, 2)` + 4 Global GQA layers) |
| Feed-Forward | Dense `ReLU²-GLU` with `SubLN` normalization + residual input anchoring (`x0_lambda`) |
| Context Length | `2,048` tokens (`16.0 MiB` KV cache — `4.5×` smaller than full-attention 150M) |
| Packed Model Size | **`61.87 MiB`** (`64,874,752` bytes) |
| Training Corpus | `1,999,896,576` tokens (`allenai/DataDecide-data-recipes` / `fineweb-edu-dedup`, `Dolma` tokenizer) |

---

## Evaluation Results

All evaluations compare **Wizard v3-165M (`61.9 MiB`)** against official **`allenai/DataDecide-fineweb-edu-150M`** checkpoints (`BF16` `363.4 MiB` and exact GGML `Q4_0` body + `Q8_0` embeddings `139.1 MiB`). To separate the effect of WSD cooldown from architecture and optimization, we forked our exact `1.60B`-token pre-cooldown checkpoint and ran a controlled **constant-LR ablation** (`0%` cooldown) to `1.97B` (exact token match with `step5000`) and `2.00B` tokens.

### 1. Perplexity Across 3 Corpora (Including 2 Zero-Overlap External Test Sets)

![Per-Position NLL Across 3 Corpora](assets/fig_raiox_corpora.png)

| Model | Size | `FineWeb-Edu` NLL (PPL ↓) | `WikiText-103 test` *(unseen)* | `PG19 test` *(100 unseen books)* |
|---|---:|---:|---:|---:|
| **Wizard v3 (`1.97B` const, *0 cooldown*)** | **61.9 MiB** | **2.9967 (20.02)** | **3.6495 (38.46)** | **3.8680 (47.85)** |
| **Wizard v3 (`2.00B` WSD cooldown)** | **61.9 MiB** | **2.8608 (17.48)** | **3.5025 (33.20)** | **3.7379 (42.01)** |
| `DataDecide-150M @ 1.97B` (`BF16`) | 363.4 MiB *(5.9×)* | 2.9972 (20.03) | 3.7716 (43.45) | 3.9598 (52.45) |
| `DataDecide-150M @ 1.97B` (`Q4_0` GGML) | 139.1 MiB *(2.25×)* | 3.0114 (20.31) | 3.7871 (44.13) | 3.9735 (53.17) |
| `DataDecide-150M @ 15.0B` (`7.5×` data, `BF16`) | 363.4 MiB | 2.6141 (13.65) | 3.2527 (25.86) | 3.5430 (34.57) |
| `DataDecide-150M @ 15.0B` (`7.5×` data, `Q4_0`) | 139.1 MiB | 2.6574 (14.26) | 3.3059 (27.27) | 3.5908 (36.26) |

**Document-clustered paired bootstrap highlights:**
- **Zero-cooldown matched-token (`1.97B` const vs `DataDecide BF16 363.4 MiB`):** statistical tie on FineWeb-Edu (`Δ = -0.00056`, `95% CI [-0.0033, +0.0023]`), **`-0.1221` nat (`-11.5%` PPL, `60/61` articles)** on WikiText-103, and **`-0.0919` nat (`-8.8%` PPL, `100/100` books)** on PG19.
- **WSD cooldown crystallization (`2.00B` WSD vs `2.00B` const):** reduces ternary trit flip rate from **`29.69%` → `21.40%`**, adding **`-0.132` to `-0.166` nat** across all 3 corpora (`100%` document win rate).

---

### 2. Full 9 Zero-Shot Benchmarks (Exact McNemar + Holm-Bonferroni)

![Full 9 Zero-Shot Benchmarks](assets/fig_raiox_benchmarks.png)

Evaluated on complete test/validation splits (`HellaSwag n=10,042`, `PIQA n=1,838`, `ARC-Easy n=2,376`, `WinoGrande n=1,267`, `SciQ n=1,000`, `LAMBADA-OpenAI n=5,153`, `BoolQ n=3,270`, `ARC-Challenge n=1,172`, `OpenBookQA n=500`):

| Model | Size | HellaSwag | PIQA | ARC-E | WinoG | SciQ | LAMBADA | BoolQ | ARC-C | OBQA | **Avg-6** | **Avg-9** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Wizard v3 (`2.00B` WSD)** | **61.9 MiB** | **30.65%** | **62.19%** | 44.07% | 49.57% | **56.10%** | **25.09%** | 51.65% | 24.91% | 29.20% | **44.61%** | **41.49%** |
| **Wizard v3 (`1.97B` const)** | **61.9 MiB** | 30.14% | 61.75% | 43.31% | **52.88%** | 53.50% | 22.47% | 54.13% | 24.66% | **29.60%** | **44.01%** | 41.38% |
| `DataDecide-150M @ 1.97B BF16` | 363.4 MiB | 29.83% | 59.41% | **45.75%** | 51.38% | 54.50% | 18.79% | 57.80% | 24.83% | 28.80% | 43.28% | 41.23% |
| `DataDecide-150M @ 1.97B Q4_0` | 139.1 MiB | 29.88% | 60.07% | 45.58% | 51.30% | 55.00% | 18.46% | **59.30%** | **25.60%** | 28.20% | 43.38% | **41.49%** |

- **Statistically significant gains (`Holm p < 0.05` vs `DataDecide BF16 @ 1.97B`):** `LAMBADA-OpenAI` **`+6.31 pp`** (`p = 3.4e-31`; **`+3.69 pp`** even with zero cooldown, `p = 7.5e-12`) and `PIQA` **`+2.77 pp`** (`p = 0.0095`). WSD cooldown also improves `HellaSwag` over constant-LR by **`+0.81 pp`** (`p = 0.0325`).
- **Honest trade-off:** `DataDecide-150M` significantly outperforms Wizard v3 on `BoolQ` (`+6.15 pp`, `p = 5.0e-8`).

---

### 3. Long-Context Passkey Retrieval (`128` to `1,984` tokens)

5-digit secret retrieval across depths `15% / 50% / 85%`:

| Model | Size | Tokens | Forced-Choice ↑ | Exact Greedy Generation ↑ |
|---|---:|---:|---:|---:|
| **Wizard v3 (`2.00B` const)** | **61.9 MiB** | 2.00B | **100.0%** | **87.5%** |
| **Wizard v3 (`2.00B` WSD)** | **61.9 MiB** | 2.00B | **100.0%** | **81.2%** |
| `DataDecide-150M @ 1.97B BF16` | 363.4 MiB | 1.97B | 100.0% | 33.3% |
| `DataDecide-150M @ 15.0B BF16` | 363.4 MiB | 15.0B *(7.5×)* | 100.0% | 56.2% |

---

### 4. Internal Architectural X-Ray

![Internal Architectural X-Ray](assets/fig_raiox_internal.png)

Probing internal states across all 16 layers reveals three emergent behaviors:
1. **U-Shaped Memory Half-Lives:** Layer 0 captures broad context (`~75` tok median, up to `~600` tok max), middle DeltaNet layers (`L2–L8`) specialize into sharp local filters (`3–13` tok), and deep layers (`L12–L14`) expand back to `~80–100` tok long-range memory.
2. **Active Householder Reflections (`β > 1`):** `29%–40%` of tokens in early layers (`L0–L6`) actively use negative reflections (`β > 1`) to overwrite/erase stale state.
3. **Outlier-Free INT8 Activations:** Activation quantization SNR stays flat at **`42.0–42.5 dB`** across all 16 layers.

---

### 5. CPU Inference Performance & Numerical Parity

Measured with our dependency-free C11 AVX2+FMA runtime (no GPU):

| CPU Hardware | Threads | Context | Peak RAM | Decode Speed |
|---|---:|---:|---:|---:|
| **Intel Core i5-1335U** *(laptop)* | 6 | 128 | **70.7 MiB** | **197.0 tok/s** *(up to 209 tok/s)* |
| **Intel Core i5-1335U** *(laptop)* | 6 | 1,024 | **77.8 MiB** | **160.1 tok/s** |
| **Intel Core i5-1335U** *(laptop)* | 6 | 1,984 | **85.2 MiB** | **125.9 tok/s** |
| Intel Xeon *(Colab CPU)* | 4 | 128 / 1,024 / 1,984 | 70.0 / 77.1 / 84.6 MiB | 127.9 / 100.2 / 80.9 tok/s |

- **4,096-target paired parity (`C11` vs `PyTorch FP32`, positions `0..2,048`):** `0` non-finite values, **`|ΔNLL| = 0.00028` nat**, **`mean cosine = 0.999966`** (`min = 0.999678`, zero drift across sequence length), **`98.66%` top-1 agreement** (`4,041/4,096`), **`85.4 MiB` Peak RSS**.

---

## Limitations & Roadmap

- **Current scale:** `163M` parameters / `2B` tokens is a compact base pretrained model; factual recall and complex reasoning are naturally bounded by parameter and token budget.
- **Upcoming releases from Wizard Experimental AI Lab:**
  - **`Wizard-Embed-165M` (`~60.4 MiB`):** Sub-65 MiB native 1.58-bit local CPU text embedding model.
  - **`Wizard v3-530M` (`~155 MiB`):** Scaling the same architecture to `530M` active parameters in the RAM footprint of a `150M Q4_0` model, trained on a broader multi-domain corpus + instruction tuning.

---

## License

Released under the [Apache 2.0 License](LICENSE).
