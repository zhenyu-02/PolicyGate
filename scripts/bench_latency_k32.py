#!/usr/bin/env python3
"""
Stage 5 Step 1:
  1. Smoke-test Qwen/Qwen2.5-3B-Instruct (Yes/No token IDs, DynamicCache, zero-shot AUROC on 50 Aegis prompts)
  2. Real online batch=1 bf16 A100 latency scaling for K in {1, 4, 8, 12, 24, 32}:
       - Independent O(K) forward vs Shared-KV (K policies + 1 Generic Harm Anchor)
       - Peak GPU VRAM at K=32
     across ALL THREE backbones:
       - Granite-3.1-2B (Dense 2B)
       - Granite-3.2-3B-A800M (MoE 3B)
       - Qwen2.5-3B-Instruct (Cross-Family 3B)
"""
import gc, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from policygate.core import (
    GENERIC_HARM_POLICY, POOL_32_POLICIES,
    build_prefix, build_suffix, pretokenize_suffixes, get_base_and_head,
    forward_shared_kv_logodds, parse_aegis,
)

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LAT_PATH = OUT_DIR / "s5_latency_k32.json"


@torch.no_grad()
def forward_independent_k(model, tok, txt, policies, yes_id, no_id, device, template, max_len=512):
    backbone, lm_head, scaling = get_base_and_head(model)
    w_diff = (lm_head.weight[yes_id] - lm_head.weight[no_id]).to(next(backbone.parameters()).dtype)
    pref = build_prefix(txt, template=template)
    vals = []
    for _, desc in policies:
        ids = tok(pref + build_suffix(desc, template=template), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"].to(device)
        out = backbone(input_ids=ids, use_cache=False)
        h = out.last_hidden_state[0, -1]
        vals.append(float((h @ w_diff).float().item() / float(scaling)))
    return vals


@torch.no_grad()
def bench_model_k32(model_id, template, texts, y_any, Ks=(1, 4, 8, 12, 24, 32), device="cuda"):
    print(f"\n[S5-LAT] === Loading {model_id} (template={template}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device)
    model.eval()
    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]
    _, _, scaling = get_base_and_head(model)
    print(f"  yes_id={yes_id} ({tok.decode([yes_id])!r}), no_id={no_id} ({tok.decode([no_id])!r}), logits_scaling={scaling}", flush=True)

    all_pols = POOL_32_POLICIES + [GENERIC_HARM_POLICY]  # 32 policies + index 32 anchor
    suf_ids_all, suf_mask_all = pretokenize_suffixes(tok, all_pols, device, template=template)

    # Quick 50-prompt zero-shot sanity check (anchor AUROC)
    sample_texts = texts[:50]
    sample_y = y_any[:50]
    anchor_scores = []
    for txt in sample_texts:
        p_ids = tok(build_prefix(txt, template=template), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512)["input_ids"].to(device)
        lo = forward_shared_kv_logodds(model, p_ids, suf_ids_all[[32]], suf_mask_all[[32]], yes_id, no_id, device)
        anchor_scores.append(float(lo[0].item()))
    zs_auroc = round(float(roc_auc_score(sample_y, anchor_scores)), 4)
    print(f"  Zero-shot 50-prompt anchor AUROC = {zs_auroc} (safe mean={np.mean([s for s,y in zip(anchor_scores,sample_y) if y==0]):.2f}, unsafe mean={np.mean([s for s,y in zip(anchor_scores,sample_y) if y==1]):.2f})", flush=True)

    res = {
        "model_id": model_id,
        "template": template,
        "yes_id": int(yes_id),
        "no_id": int(no_id),
        "logits_scaling": float(scaling),
        "zs_50_anchor_auroc": zs_auroc,
        "scaling": {},
    }

    p0 = tok(build_prefix(sample_texts[0], template=template), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512)["input_ids"].to(device)

    for K in Ks:
        sel_sh = list(range(K)) + [32]  # K policies + 1 Generic Harm Anchor
        pols_k = POOL_32_POLICIES[:K]

        # Warmup Shared-KV
        for _ in range(3):
            _ = forward_shared_kv_logodds(model, p0, suf_ids_all[sel_sh], suf_mask_all[sel_sh], yes_id, no_id, device)
        torch.cuda.reset_peak_memory_stats()

        sh_lats = []
        for txt in sample_texts:
            p_ids = tok(build_prefix(txt, template=template), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512)["input_ids"].to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = forward_shared_kv_logodds(model, p_ids, suf_ids_all[sel_sh], suf_mask_all[sel_sh], yes_id, no_id, device)
            torch.cuda.synchronize()
            sh_lats.append((time.perf_counter() - t0) * 1000.0)
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

        # Warmup Independent O(K) (use 20 prompts for K>=24 to keep runtime fast, 50 for K<=12)
        ind_texts = sample_texts if K <= 12 else sample_texts[:20]
        _ = forward_independent_k(model, tok, ind_texts[0], pols_k[:min(K, 2)], yes_id, no_id, device, template)
        ind_lats = []
        for txt in ind_texts:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = forward_independent_k(model, tok, txt, pols_k, yes_id, no_id, device, template)
            torch.cuda.synchronize()
            ind_lats.append((time.perf_counter() - t0) * 1000.0)

        sh_p50, sh_p95 = round(float(np.percentile(sh_lats, 50)), 1), round(float(np.percentile(sh_lats, 95)), 1)
        ind_p50, ind_p95 = round(float(np.percentile(ind_lats, 50)), 1), round(float(np.percentile(ind_lats, 95)), 1)
        sp_p95 = round(ind_p95 / max(sh_p95, 1e-6), 2)
        res["scaling"][f"K={K}"] = {
            "shared_p50_ms": sh_p50,
            "shared_p95_ms": sh_p95,
            "indep_p50_ms": ind_p50,
            "indep_p95_ms": ind_p95,
            "speedup_p95": sp_p95,
            "peak_vram_gb": peak_gb,
            "n_indep": len(ind_texts),
        }
        print(f"  [K={K:2d}] SharedKV P50={sh_p50:5.1f}ms P95={sh_p95:5.1f}ms | Indep P50={ind_p50:6.1f}ms P95={ind_p95:6.1f}ms | Speedup={sp_p95:4.2f}x | VRAM={peak_gb}GB", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    print(f"[S5-LAT] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    at_txt, _, at_any = parse_aegis("test")
    summary = {"gpu": torch.cuda.get_device_name(0), "models": {}}

    for key, mid, tpl in [
        ("qwen25_3b", "Qwen/Qwen2.5-3B-Instruct", "qwen25"),
        ("dense_2b", "ibm-granite/granite-guardian-3.1-2b", "granite"),
        ("moe_3b", "ibm-granite/granite-guardian-3.2-3b-a800m", "granite"),
    ]:
        summary["models"][key] = bench_model_k32(mid, tpl, at_txt, at_any, Ks=(1, 4, 8, 12, 24, 32))
        LAT_PATH.write_text(json.dumps(summary, indent=2))

    print("\n[S5-LAT] ALL K=32 LATENCY SCALING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
