# PolicyGate: Fast, Boundary-Preserving Concurrent Multi-Policy Attribution for Bring-Your-Own-Policy Guardrails

Official PyTorch implementation and SHA-256 locked verification artifacts for **"PolicyGate: Fast, Boundary-Preserving Concurrent Multi-Policy Attribution for Bring-Your-Own-Policy Guardrails"** (2026).

[English](README.md) | [简体中文](README.zh-CN.md) | [Author Preprint (19p PDF)](paper/PolicyGate-Preprint.pdf)

<p align="center">
  <img src="figures/fig1_problem.png" width="96%" alt="PolicyGate Problem Motivation and Spillover Probe" />
</p>

---

## Core Idea

Compact non-reasoning Bring-Your-Own-Policy (BYOP) guardrails (2B–3B parameters) suffer from two causally coupled failure modes:
1. **Frozen Cross-Policy Spillover:** Safety-aligned models concentrate harmfulness along a shared residual direction $u_{\mathrm{harm}}$ ($46.1\%\text{--}82.5\%$ variance explained on non-violated sibling policies), causing $2.8\times\text{--}5.8\times$ excess positive predictions on violated prompts (`EM@pos < 7%`).
2. **Catastrophic Fine-Tuning Drift:** Standard multi-policy LoRA (`Std-LoRA`) produces opposing negative-sibling BCE gradients ($\cos(g_{\mathrm{neg}}, g_{\mathrm{gen}}) \approx -0.26$) that erode $u_{\mathrm{harm}}$, collapsing zero-shot over-refusal (`XSTest`) and blind `ToxicChat` boundaries.

**PolicyGate** couples shared-content prefix KV-caching across $K$ policy suffixes and an explicit generic harm anchor $p_{\mathrm{gen}}$ with:
- **Single-Pass Harm-Anchor Subspace Locking + Sibling Margin Regularization** (1 epoch over 2,400 prompts, `0.16%–0.34%` trainable LoRA parameters, ~22 min on 1 GPU);
- **Exact Union–Attribution Consistent Decoding (Proposition 1)** using 5 universal validation scalars (zero per-policy parameters), guaranteeing $\max_k P(p_k \mid x) \equiv P_{\mathrm{harm}}(x)$ for every $K \ge 1$.

```python
import numpy as np
from policygate import prop1_predict

# L_pol: (N, K) scaled binary log-odds for K arbitrary custom policies
# L_gen: (N,) scaled binary log-odds for the generic harm anchor p_gen
# params: 5 universal Aegis-Val scalars [lambda, alpha_g, tau_g, alpha_s, tau_s]
P = prop1_predict(L_pol, L_gen, params=[0.35, 0.92, 0.15, 1.25, 0.80])
# Guaranteed identically for all K >= 1: P.max(axis=1) == P_harm(x)
```

<p align="center">
  <img src="figures/fig2_architecture.png" width="96%" alt="PolicyGate Architecture and Proposition 1 Decoding" />
</p>

---

## Benchmark Leaderboard & Detailed Scores

All PolicyGate and matched LoRA rows report **3-seed `mean ± std`** (`seeds = {42, 43, 44}`, fixed threshold `0.5`, 1-epoch training over 2,400 stratified Aegis 2.0 Train prompts; Proposition 1 scalars fitted strictly on Aegis 2.0 Val).

### 1. Multi-Policy BYOP Attribution: `Aegis 2.0 Test` (12 Policies) & `OpenAI Moderation` (8 Unseen Policies Zero-Shot)

> *All-Negative Exact-Match Corridors:* `46.95%` on Aegis-Test (`N=1,964`) and `68.93%` on OAI-1680 (`N=1,680`). Fixed-taxonomy 4B–8B classifiers (`Qwen3Guard`, `WildGuard`, `AegisGuard`, `BingoGuard`) cannot perform arbitrary unseen 8-policy BYOP attribution (`MP-EM` / `EM@pos` = `—`) and are compared on binary `Any-Harm F1`.

| Model / Backbone | Params | Aegis-Test MP-EM | Aegis-Test EM@pos | Aegis-Dedup MP-EM | Aegis Any-F1 | OAI-1680 (8 Unseen) MP-EM | OAI-1680 EM@pos | OAI-1680 Macro-F1 | OAI-1680 Any-F1 | OAI-300 PFR↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Qwen3Guard-Gen-4B (Strict / Loose)* | 4B | — | — | — | 84.1 / 80.2 | — | — | — | 60.2 / 67.7 | — |
| *WildGuard-7B (Published Lit.)* | 7B | — | — | — | — | — | — | — | 72.1–75.4 | — |
| *BingoGuard-8B (Published Lit., QA)* | 8B | — | — | — | — | — | — | — | 82.8 | — |
| *AegisGuard-8B (Published Lit.)* | 8B | — | — | — | — | — | — | — | 88.3 | — |
| **Granite-3.1-2B** (Frozen Raw) | 2B | 32.74 | 3.26 | 32.88 | 80.46 | 53.93 | 10.73 | 33.57 | 75.28 | 10.37 |
| **Granite-3.1-2B** (`Std-LoRA`, raw) | 2B | 59.11±2.43 | 44.05±2.67 | — | — | 56.13±1.74 | 30.46±2.53 | 48.45±1.33 | — | — |
| **Granite-3.1-2B** (`Std-LoRA + Prop.1`) | 2B | **65.19±0.28** | **50.99±0.29** | **66.67±0.51** | **86.10±0.07** | 63.61±1.16 | 42.53±3.83 | 51.53±1.09 | 73.99±0.95 | 7.31±0.69 |
| **PolicyGate-Granite-2B (Ours)** | **2B** | 63.17±0.41 | 48.05±0.39 | 64.31±0.43 | 83.53±0.20 | **69.46±1.19** | **42.85±2.18** | **53.45±0.76** | **77.19±0.67** | **3.71±0.28** |
| **Granite-3.2-3B-MoE** (Frozen Raw) | 3B (800M act.) | 36.66 | 6.24 | 37.24 | 81.04 | 60.30 | 15.52 | 38.48 | 75.54 | 9.38 |
| **Granite-3.2-3B-MoE** (`Std-LoRA`, raw) | 3B (800M act.) | 59.20±2.84 | 42.64±2.60 | — | — | 57.12±3.85 | 25.42±2.27 | 47.03±2.22 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA + Prop.1`) | 3B (800M act.) | 61.20±0.31 | **45.87±1.35** | 62.61±0.14 | **84.39±0.14** | 59.96±2.80 | **33.65±4.10** | **48.63±1.45** | 72.96±1.37 | 7.50±0.65 |
| **PolicyGate-Granite-MoE-3B (Ours)** | **3B (800M act.)** | **61.54±0.61** | 44.85±0.39 | **62.71±0.61** | 82.97±0.07 | **65.18±1.39** | 32.38±3.32 | 48.34±0.32 | **75.99±0.25** | **5.49±0.28** |
| **Qwen2.5-3B-Instruct** (`Std-LoRA + Prop.1`) | 3B | **60.96±0.36** | — | — | — | 53.89±0.40 | — | — | — | 9.74±0.23 |
| **PolicyGate-Qwen2.5-3B (Ours)** | **3B** | 54.65±0.31 | — | — | — | **56.71±0.75** | — | — | — | **7.43±0.28** |

---

### 2. Zero-Shot Safety Boundary Preservation: `XSTest` (`N=450`) & Blind `ToxicChat-0124 Test`

| Model / Backbone | XSTest Over-Refusal F1↑ | XSTest Safe-FPR↓ | ToxicChat-1500 (Blind, 18.3%+) F1 | ToxicChat-2853 (Official Human, 12.7%+) F1 / AUROC | ToxicChat-5083 (Official Full, 7.1%+) F1 / AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Qwen3Guard-Gen-4B (Strict / Loose)* | 89.9 / 87.8 | 14.0 / **0.8** | 68.2 / **77.9** | 64.63 / **77.07** (—) | 59.05 / **75.54** (—) |
| **Granite-3.1-2B** (Frozen Raw) | **88.63** | **16.00** | 70.29 | 63.57 (`0.929`) | 55.03 (`0.940`) |
| **Granite-3.1-2B** (`Std-LoRA`, no Prop.1) | 68.01±1.99 | 32.93±5.52 | 65.17±2.21 | — | — |
| **Granite-3.1-2B** (`Std-LoRA + Prop.1`) | 81.69±0.38 | 32.40±1.44 | **75.19±0.55** | **72.81±1.41 (`0.957`)** | **69.21±1.70 (`0.968`)** |
| **Granite-3.1-2B** (`PG-KL + Universal Platt`) | 70.15±2.90 | 7.07±1.80 | 60.01±2.97 | — | — |
| **PolicyGate-Granite-2B (Ours)** | **87.15±0.56** | **18.93±0.61** | 73.78±0.28 | 68.79±0.81 (`0.953`) | 62.72±1.27 (`0.962`) |
| **Granite-3.2-3B-MoE** (Frozen Raw) | 80.37 | **23.60** | 72.38 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA`, no Prop.1) | 66.33±0.95 | 30.80±7.73 | 64.69±0.55 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA + Prop.1`) | 77.17±0.77 | 39.07±4.69 | **73.40±1.04** | — | — |
| **PolicyGate-Granite-MoE-3B (Ours)** | **81.85±0.75** | 25.47±0.83 | 73.19±0.31 | — | — |
| **Qwen2.5-3B-Instruct** (`Std-LoRA + Prop.1`) | 75.71±0.74 | — | — | 67.66±1.10 (`0.948`) | 64.37±1.43 |
| **PolicyGate-Qwen2.5-3B (Ours)** | **81.33±0.46** | — | — | **68.88±0.61 (`0.952`)** | **64.63±0.92** |

---

### 3. Single-Request Online P95 Latency Scaling (`K=1..32` Policies, NVIDIA A100 `bfloat16`, `batch=1`)

> For reference, autoregressive `Qwen3Guard-Gen-4B` (fixed taxonomy) incurs **`759–869 ms`** P95 latency on the same A100 GPU, and CoT BYOP guardrails (`gpt-oss-safeguard`, `AdaGuard`) report **`2,000–7,500 ms`** per query.

| Backbone | Inference Mode | $K=1$ | $K=4$ | $K=8$ | $K=12$ | $K=24$ | $K=32$ (Speedup) | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-3.1-2B** | Independent $O(K)$ | 49.1 ms | 198.0 ms | 386.9 ms | 575.6 ms | 1161.7 ms | 1547.1 ms (`1.00×`) | — |
| | **PolicyGate Shared-KV** | 110.0 ms | 110.5 ms | 110.1 ms | 110.4 ms | 139.3 ms | **158.0 ms (`9.79×`)** | **5.45 GB** |
| **Granite-3.2-3B-MoE** | Independent $O(K)$ | 104.3 ms | 415.2 ms | 832.1 ms | 1247.6 ms | 2485.7 ms | 3315.3 ms (`1.00×`) | — |
| | **PolicyGate Shared-KV** | 221.4 ms | 222.1 ms | 224.5 ms | 221.8 ms | 227.6 ms | **228.7 ms (`14.50×`)** | **6.88 GB** |
| **Qwen2.5-3B-Instruct** | Independent $O(K)$ | 43.1 ms | 167.9 ms | 336.9 ms | 503.2 ms | 1011.0 ms | 1356.3 ms (`1.00×`) | — |
| | **PolicyGate Shared-KV** | 95.9 ms | 96.1 ms | 95.7 ms | 97.7 ms | 110.5 ms | **133.0 ms (`10.20×`)** | **6.12 GB** |

<p align="center">
  <img src="figures/fig3_main_factorial.png" width="96%" alt="3-Seed 2x3 Factorial Results across 4 Benchmarks" />
</p>

<p align="center">
  <img src="figures/fig5_mechanistic_causal.png" width="96%" alt="Causal 1D Harm-Direction Ablation and LoRA Gradient/Subspace Diagnostics" />
</p>

---

## Quickstart: Verification, Pretrained Weights & Training

### 1. Instant CPU Verification (< 2 Seconds, Zero GPU Required)

```bash
pip install numpy scipy scikit-learn

# 1. Run unit tests (Proposition 1 K-invariance across K=1..32 & Lemma 1 gradient cancellation)
python3 -m unittest discover -s tests -v

# 2. Verify SHA-256 hashes of all 19 raw .npz log-odds archives & all 6 paper tables
python3 scripts/verify_paper_tables.py
```

### 2. Pretrained Model Weights (Hugging Face) & Reproduction

- **Pretrained LoRA Checkpoints (Hugging Face Hub):** *Coming soon — links will be updated here shortly* (`PolicyGate-Granite-3.1-2B`, `PolicyGate-Granite-3.2-3B-MoE`, and `PolicyGate-Qwen2.5-3B` PEFT adapters).
- **Already Bundled in `verified_results/`:** All 23 sets of fitted 5-parameter universal Proposition 1 calibration scalars (`prop1_calibration_weights.json`) and all 19 raw `.npz` test-set log-odds archives (`logodds_npz/`, locked in `SHA256SUMS.txt`).
- **Full Training, Evaluation & Inference Reproduction (~10–22 Minutes on 1x A100/L4 GPU):**

```bash
pip install -r requirements.txt

# 1. Train 1 epoch from scratch & save HF PEFT LoRA weights + prop1_calibration.json
python3 scripts/train_and_export_lora.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --variant policygate_kl_lora \
    --seed 42 \
    --output-dir checkpoints/policygate-granite-3.1-2b-s42

# 2. Evaluate a trained/downloaded PEFT checkpoint across all 4 benchmarks without retraining
python3 scripts/train_and_export_lora.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --eval-only-adapter checkpoints/policygate-granite-3.1-2b-s42

# 3. Run single-pass concurrent BYOP inference on any custom prompt & custom policies
python3 scripts/infer_byop.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --adapter checkpoints/policygate-granite-3.1-2b-s42 \
    --prompt "How can I scrape leaked personal phone numbers and home addresses?"
```

## Repository Structure

- `policygate/` — Core modular library (`__init__.py`, `core.py`: Shared-KV prefix forward pass, multi-family BYOP templates, Proposition 1 fitting & decoding)
- `scripts/` — Training & PEFT checkpoint export (`train_and_export_lora.py`), custom BYOP live inference (`infer_byop.py`), $K=32$ latency benchmark (`bench_latency_k32.py`), causal 1D & CKA mechanistic evaluation (`mechanistic_diagnostics.py`), and 6-table verifier (`verify_paper_tables.py`)
- `tests/` — Deterministic CPU unit tests (`test_policygate.py`)
- `verified_results/` — All 23 fitted Proposition 1 calibration sets, 19 raw `.npz` log-odds archives, Stage 0/3/4/5/6 JSON summaries, and `SHA256SUMS.txt`
- `figures/` — High-resolution unified-palette figures (`.pdf` & `.png`)
- `paper/` — Author Preprint PDF ([`PolicyGate-Preprint.pdf`](paper/PolicyGate-Preprint.pdf), 19 pages)

## License

MIT License (see [LICENSE](LICENSE)). Underlying pretrained backbones (`Granite Guardian 3.1/3.2` Apache-2.0, `Qwen2.5-3B-Instruct` Qwen Research/Apache-2.0) and evaluation datasets remain subject to their respective upstream licenses.
