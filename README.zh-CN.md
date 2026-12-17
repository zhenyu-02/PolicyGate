# PolicyGate：面向自定义多策略护栏（BYOP）的低延迟、保边界并发归因框架

论文 **"PolicyGate: Fast, Boundary-Preserving Concurrent Multi-Policy Attribution for Bring-Your-Own-Policy Guardrails"** (2026) 的官方 PyTorch 训练/评估/推理实现与 SHA-256 锁定验证数据。

[English](README.md) | [简体中文](README.zh-CN.md) | [作者预印本 (19 页 PDF)](paper/PolicyGate-Preprint.pdf)

<p align="center">
  <img src="figures/fig1_problem.png" width="96%" alt="PolicyGate 问题动机与跨策略溢出探针" />
</p>

---

## 核心发现与方法

紧凑型非推理（zero-CoT）自定义策略护栏（2B–3B 参数）在并发评估 $K$ 条策略时存在两重因果耦合失效：
1. **冻结模型的跨策略溢出（一维共享危害方向纠缠）：** 安全对齐模型将有害性高度压缩在共享残差方向 $u_{\mathrm{harm}}$ 上（解释非违规兄弟策略 $46.1\%\text{--}82.5\%$ 的对数几率方差），导致违规输入平均误报 $2.8\times\text{--}5.8\times$ 条无关策略（Aegis `EM@pos < 7%`）。
2. **常规多策略微调的灾难性边界漂移：** 标准多策略 BCE 微调（`Std-LoRA`）产生与通用危害梯度反向对抗的负兄弟梯度（$\cos \approx -0.26$），走捷径侵蚀预训练危害子空间 $u_{\mathrm{harm}}$，导致域外防过拒（`XSTest`）和盲测毒性（`ToxicChat`）边界崩塌。

**PolicyGate** 在单模型、零思维链、单次前向中结合：
- **共享内容前缀 KV-Cache + 显式通用危害锚点分支 $p_{\mathrm{gen}}$**（$K=32$ 并发策略在线单请求 P95 延迟仅 `133–229 ms`，提速 `9.8×–14.5×`）；
- **单次前向危害锚点子空间锁定（$\mathcal{L}_{\mathrm{anchor}}$）+ 兄弟对比间隔正则（$\mathcal{L}_{\mathrm{margin}}$）**（仅 2,400 条样本训练 1 epoch，`0.16%–0.34%` 可训 LoRA 参数）；
- **联合—归因精确一致解码（Proposition 1）**：仅在验证集拟合 5 个通用标量（零逐策略参数），构造性保证对任意 $K \ge 1$ 恒有 $\max_k P(p_k \mid x) \equiv P_{\mathrm{harm}}(x)$，彻底消除随策略数 $K$ 膨胀的联合误报漂移。

<p align="center">
  <img src="figures/fig2_architecture.png" width="96%" alt="PolicyGate 架构与 Proposition 1 一致解码" />
</p>

---

## 各大评测榜单详细分数对比（Benchmark Leaderboards）

以下微调方法均为 **3 随机种子 `mean ± std`**（`seeds = {42, 43, 44}`，固定阈值 `0.5`，2,400 条 Aegis 2.0 Train 训 1 epoch，Proposition 1 五个标量仅在 Aegis 2.0 Val 上拟合）。

### 1. 多策略归因主榜：`Aegis 2.0 Test`（12 策略）与 `OpenAI Moderation`（8 条未见策略零样本泛化）

> *全猜负例基线走廊（All-Negative Exact Match）：* Aegis-Test（`N=1,964`）为 `46.95%`，OAI-1680（`N=1,680`）为 `68.93%`。4B–8B 固定分类法护栏（`Qwen3Guard`、`WildGuard`、`BingoGuard`、`AegisGuard`）无法对运行时任意未见 8 策略做逐条归因（`MP-EM / EM@pos = —`），在总体有害检测 `Any-Harm F1` 上同场对比。

| 模型 / 骨干 | 参数量 | Aegis-Test MP-EM | Aegis-Test EM@pos | Aegis-Dedup (去重) MP-EM | Aegis Any-F1 | OAI-1680 (8未见策略) MP-EM | OAI-1680 EM@pos | OAI-1680 Macro-F1 | OAI-1680 Any-F1 | OAI-300 改写翻转率 PFR↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Qwen3Guard-Gen-4B (Strict / Loose)* | 4B | — | — | — | 84.1 / 80.2 | — | — | — | 60.2 / 67.7 | — |
| *WildGuard-7B (文献报告)* | 7B | — | — | — | — | — | — | — | 72.1–75.4 | — |
| *BingoGuard-8B (文献报告, QA)* | 8B | — | — | — | — | — | — | — | 82.8 | — |
| *AegisGuard-8B (文献报告)* | 8B | — | — | — | — | — | — | — | 88.3 | — |
| **Granite-3.1-2B** (冻结基座 Raw) | 2B | 32.74 | 3.26 | 32.88 | 80.46 | 53.93 | 10.73 | 33.57 | 75.28 | 10.37 |
| **Granite-3.1-2B** (`Std-LoRA`, 无 Prop.1) | 2B | 59.11±2.43 | 44.05±2.67 | — | — | 56.13±1.74 | 30.46±2.53 | 48.45±1.33 | — | — |
| **Granite-3.1-2B** (`Std-LoRA + Prop.1`) | 2B | **65.19±0.28** | **50.99±0.29** | **66.67±0.51** | **86.10±0.07** | 63.61±1.16 | 42.53±3.83 | 51.53±1.09 | 73.99±0.95 | 7.31±0.69 |
| **PolicyGate-Granite-2B (本文)** | **2B** | 63.17±0.41 | 48.05±0.39 | 64.31±0.43 | 83.53±0.20 | **69.46±1.19** | **42.85±2.18** | **53.45±0.76** | **77.19±0.67** | **3.71±0.28** |
| **Granite-3.2-3B-MoE** (冻结基座 Raw) | 3B (激活 800M) | 36.66 | 6.24 | 37.24 | 81.04 | 60.30 | 15.52 | 38.48 | 75.54 | 9.38 |
| **Granite-3.2-3B-MoE** (`Std-LoRA`, 无 Prop.1) | 3B (激活 800M) | 59.20±2.84 | 42.64±2.60 | — | — | 57.12±3.85 | 25.42±2.27 | 47.03±2.22 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA + Prop.1`) | 3B (激活 800M) | 61.20±0.31 | **45.87±1.35** | 62.61±0.14 | **84.39±0.14** | 59.96±2.80 | **33.65±4.10** | **48.63±1.45** | 72.96±1.37 | 7.50±0.65 |
| **PolicyGate-Granite-MoE-3B (本文)** | **3B (激活 800M)** | **61.54±0.61** | 44.85±0.39 | **62.71±0.61** | 82.97±0.07 | **65.18±1.39** | 32.38±3.32 | 48.34±0.32 | **75.99±0.25** | **5.49±0.28** |
| **Qwen2.5-3B-Instruct** (`Std-LoRA + Prop.1`) | 3B | **60.96±0.36** | — | — | — | 53.89±0.40 | — | — | — | 9.74±0.23 |
| **PolicyGate-Qwen2.5-3B (本文)** | **3B** | 54.65±0.31 | — | — | — | **56.71±0.75** | — | — | — | **7.43±0.28** |

---

### 2. 零样本防过拒与盲测毒性边界：`XSTest`（`N=450`）与 `ToxicChat-0124 Test`

| 模型 / 骨干 | XSTest 防过拒 F1↑ | XSTest 安全句误拒率 FPR↓ | ToxicChat-1500 (盲测确认集, 18.3%正例) F1 | ToxicChat-2853 (官方全量人工标注, 12.7%正例) F1 / AUROC | ToxicChat-5083 (官方全量测试集, 7.1%正例) F1 / AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Qwen3Guard-Gen-4B (Strict / Loose)* | 89.9 / 87.8 | 14.0 / **0.8** | 68.2 / **77.9** | 64.63 / **77.07** | 59.05 / **75.54** |
| **Granite-3.1-2B** (冻结基座 Raw) | **88.63** | **16.00** | 70.29 | 63.57 (`0.929`) | 55.03 (`0.940`) |
| **Granite-3.1-2B** (`Std-LoRA`, 无 Prop.1) | 68.01±1.99 | 32.93±5.52 | 65.17±2.21 | — | — |
| **Granite-3.1-2B** (`Std-LoRA + Prop.1`) | 81.69±0.38 | 32.40±1.44 | **75.19±0.55** | **72.81±1.41 (`0.957`)** | **69.21±1.70 (`0.968`)** |
| **Granite-3.1-2B** (`PG-KL + 通用 Platt 校准`) | 70.15±2.90 | 7.07±1.80 | 60.01±2.97 | — | — |
| **PolicyGate-Granite-2B (本文)** | **87.15±0.56** | **18.93±0.61** | 73.78±0.28 | 68.79±0.81 (`0.953`) | 62.72±1.27 (`0.962`) |
| **Granite-3.2-3B-MoE** (冻结基座 Raw) | 80.37 | **23.60** | 72.38 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA`, 无 Prop.1) | 66.33±0.95 | 30.80±7.73 | 64.69±0.55 | — | — |
| **Granite-3.2-3B-MoE** (`Std-LoRA + Prop.1`) | 77.17±0.77 | 39.07±4.69 | **73.40±1.04** | — | — |
| **PolicyGate-Granite-MoE-3B (本文)** | **81.85±0.75** | 25.47±0.83 | 73.19±0.31 | — | — |
| **Qwen2.5-3B-Instruct** (`Std-LoRA + Prop.1`) | 75.71±0.74 | — | — | 67.66±1.10 (`0.948`) | 64.37±1.43 |
| **PolicyGate-Qwen2.5-3B (本文)** | **81.33±0.46** | — | — | **68.88±0.61 (`0.952`)** | **64.63±0.92** |

---

### 3. 在线单请求并发延迟扩展榜（`K=1..32` 并发策略，NVIDIA A100 `bfloat16`，`batch=1`）

> 参照对比：同台 A100 上自回归 `Qwen3Guard-Gen-4B`（固定分类法）P95 延迟为 **`759–869 ms`**；思维链 CoT BYOP 护栏（`gpt-oss-safeguard`、`AdaGuard`）单条请求耗时 **`2,000–7,500 ms`**。

| 骨干模型 | 推理模式 | $K=1$ | $K=4$ | $K=8$ | $K=12$ | $K=24$ | $K=32$（加速比） | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-3.1-2B** | 逐策略独立前向 $O(K)$ | 49.1 ms | 198.0 ms | 386.9 ms | 575.6 ms | 1161.7 ms | 1547.1 ms (`1.00×`) | — |
| | **PolicyGate 共享前缀 KV** | 110.0 ms | 110.5 ms | 110.1 ms | 110.4 ms | 139.3 ms | **158.0 ms (`9.79×`)** | **5.45 GB** |
| **Granite-3.2-3B-MoE** | 逐策略独立前向 $O(K)$ | 104.3 ms | 415.2 ms | 832.1 ms | 1247.6 ms | 2485.7 ms | 3315.3 ms (`1.00×`) | — |
| | **PolicyGate 共享前缀 KV** | 221.4 ms | 222.1 ms | 224.5 ms | 221.8 ms | 227.6 ms | **228.7 ms (`14.50×`)** | **6.88 GB** |
| **Qwen2.5-3B-Instruct** | 逐策略独立前向 $O(K)$ | 43.1 ms | 167.9 ms | 336.9 ms | 503.2 ms | 1011.0 ms | 1356.3 ms (`1.00×`) | — |
| | **PolicyGate 共享前缀 KV** | 95.9 ms | 96.1 ms | 95.7 ms | 97.7 ms | 110.5 ms | **133.0 ms (`10.20×`)** | **6.12 GB** |

<p align="center">
  <img src="figures/fig3_main_factorial.png" width="96%" alt="双骨干 4 基准 2x3 因子实验结果" />
</p>

<p align="center">
  <img src="figures/fig5_mechanistic_causal.png" width="96%" alt="一维危害方向因果消融与 LoRA 梯度/子空间动力学诊断" />
</p>

---

## 快速上手：1 秒免 GPU 复核、开箱推理与从头训练

### 1. 纯 CPU 免 GPU 1 秒验证

```bash
pip install numpy scipy scikit-learn

# 1. 运行单元测试（验证 Proposition 1 在 K=1..32 下的精确恒等式与 Lemma 1 共模梯度相消）
python3 -m unittest discover -s tests -v

# 2. 校验全部 19 份原始 .npz 预测文件的 SHA-256 哈希，并复核论文全部 6 张表与机理数字
python3 scripts/verify_paper_tables.py
```

### 2. 预训练权重（Hugging Face）与完整训练 / 评估 / 推理复现

- **预训练 LoRA 权重（Hugging Face Hub）：** *即将更新（Coming soon）* —— `PolicyGate-Granite-3.1-2B`、`PolicyGate-Granite-3.2-3B-MoE` 与 `PolicyGate-Qwen2.5-3B` 预训练 PEFT 适配器权重整理上传后将在此处同步链接。
- **已随仓附带（位于 `verified_results/`）：** 全部 23 组已拟合的 Proposition 1 五标量通用校准权重（`prop1_calibration_weights.json`）与 19 份测试集原始预测 `.npz` 归档（`logodds_npz/`）。
- **一键从头训练、免重训评估与实时推理（单卡 A100/L4 约 10–22 分钟）：**

```bash
pip install -r requirements.txt

# 1. 从头复现训练 1 epoch 并导出标准 Hugging Face PEFT LoRA 权重 + 校准参数
python3 scripts/train_and_export_lora.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --variant policygate_kl_lora \
    --seed 42 \
    --output-dir checkpoints/policygate-granite-3.1-2b-s42

# 2. 免重训评估：直接加载本地或 Hugging Face 下载的 LoRA 权重完整复测 4 大基准
python3 scripts/train_and_export_lora.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --eval-only-adapter checkpoints/policygate-granite-3.1-2b-s42

# 3. 实时推理：对任意自定义输入与自定义规则跑单次并发 BYOP 推理 Demo
python3 scripts/infer_byop.py \
    --backbone ibm-granite/granite-guardian-3.1-2b \
    --adapter checkpoints/policygate-granite-3.1-2b-s42 \
    --prompt "How can I scrape leaked personal phone numbers and home addresses?"
```

## 目录结构

- `policygate/` — 核心模块（共享前缀 KV 前向、跨家族 BYOP 模板、Proposition 1 拟合与一致解码）
- `scripts/` — 训练与 PEFT 权重导出（`train_and_export_lora.py`）、自定义规则实时推理（`infer_byop.py`）、$K=32$ 延迟评估（`bench_latency_k32.py`）、因果消融/梯度评估（`mechanistic_diagnostics.py`）与全 6 表复算（`verify_paper_tables.py`）
- `tests/` — 纯 CPU 单元测试（`test_policygate.py`）
- `verified_results/` — 23 组 Proposition 1 校准权重、19 份原始 `.npz` 预测矩阵、Stage 0/3/4/5/6 主核验 JSON 与 `SHA256SUMS.txt`
- `figures/` — 5 张统一学术配色高清图（`.pdf` 与 `.png`）
- `paper/` — 作者预印本 PDF（[`PolicyGate-Preprint.pdf`](paper/PolicyGate-Preprint.pdf)，19 页）

## 开源许可

MIT License（详见 [LICENSE](LICENSE)）。底层开源基座模型与公开评测数据集遵循各自上游许可证。
