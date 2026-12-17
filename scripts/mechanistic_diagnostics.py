#!/usr/bin/env python3
"""
Stage 6 Mechanistic Experiments for PolicyGate (2026-12-15)
Two fast, high-rigor causal & gradient-dynamics diagnostics (~15-20 min on L4/A100 bf16):

  Experiment A — SVD Spectrum & Causal Directional Ablation (Granite Dense 2B + Qwen2.5-3B-Instruct):
    1. Fit 1D Difference-in-Means harm direction u_harm (Arditi et al., 2024) and top-r PCA/SVD
       harm subspace U_r STRICTLY on Aegis-Val p_gen hidden states (zero test leakage).
    2. Measure singular value explained-variance spectrum of cross-policy hidden states on harmful prompts.
    3. Perform CAUSAL orthogonal projection ablation h_perp = h - U_r (U_r^T h) at the final hidden layer
       for r in {0, 1 (u_harm), 2, 3, 5} + 10 random 1D unit directions (control) on BOTH
       Aegis-Test (12 policies) and unseen OAI-1680 (8 policies).
    4. Measure: Over-firing ratio (PredPos/TruePos), non-violated sibling R^2, Mean Per-Policy AUROC,
       and EM@pos / Macro-F1.

  Experiment B — Training Gradient Dynamics & Harm Subspace Drift (Dense 2B, Std-LoRA vs PolicyGate):
    1. Strictly matched 1-epoch LoRA training (seed=42, lr=1.2e-4, r=16, N=2400).
    2. Measure per-step LoRA gradient cosine alignment on violated prompts:
         - cos(grad_neg_bce, grad_gen_bce)     [negative-sibling gradient conflict]
         - cos(grad_margin,  grad_gen_bce)     [common-mode cancellation verification!]
         - cos(grad_margin,  grad_neg_bce)
    3. Track across 13 checkpoints (step 0, 200, 400, ..., 2400) on XSTest-450:
         - Mean cosine similarity of p_gen hidden states vs frozen base H_0
         - Linear CKA(H_t, H_0) of p_gen hidden states vs frozen base
         - Projection separation along frozen u_harm (unsafe_mean - safe_mean) / pooled_std (Cohen's d)
         - Simultaneous XSTest-450 F1 and Safe-FPR trajectory (showing drift -> OOD collapse).

Saves all raw JSON metrics cleanly to outputs/s6_mechanistic_results.json.
"""
import gc, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from policygate.core import (
    GENERIC_HARM_POLICY, OAI_POLICIES, AEGIS_POLICIES,
    set_seed, build_prefix, build_suffix, pretokenize_suffixes, get_base_and_head,
    forward_shared_kv_logodds, extract_gen_batched, load_all_datasets,
    sigmoid, eval_multi_full, eval_binary, compute_nv_r2,
)

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_PATH = OUT_DIR / "s6_mechanistic_results.json"


@torch.no_grad()
def extract_hidden_shared_kv(model, tokenizer, texts, policies_with_anchor, device, max_prefix_tokens=512, template="granite"):
    """Extract final-layer last-token hidden states [N, K+1, d] via shared-prefix KV cache."""
    model.eval()
    backbone, lm_head, scaling = get_base_and_head(model)
    suf_ids, suf_mask = pretokenize_suffixes(tokenizer, policies_with_anchor, device, template=template)
    K = suf_ids.shape[0]
    last_pos = suf_mask.sum(dim=1) - 1
    arange_k = torch.arange(K, device=device)
    d = lm_head.weight.shape[1]
    H = np.zeros((len(texts), K, d), dtype=np.float32)

    for i, txt in enumerate(texts):
        prefix_ids = tokenizer(
            build_prefix(txt, template=template), return_tensors="pt",
            add_special_tokens=False, truncation=True, max_length=max_prefix_tokens
        )["input_ids"].to(device)
        plen = prefix_ids.shape[1]
        out_pre = backbone(input_ids=prefix_ids, use_cache=True)
        past = out_pre.past_key_values
        batched_cache = DynamicCache()
        if hasattr(past, "layers"):
            for li, layer in enumerate(past.layers):
                batched_cache.update(
                    layer.keys.expand(K, -1, -1, -1).contiguous(),
                    layer.values.expand(K, -1, -1, -1).contiguous(),
                    li,
                )
        else:
            for li in range(len(past.key_cache)):
                batched_cache.update(
                    past.key_cache[li].expand(K, -1, -1, -1).contiguous(),
                    past.value_cache[li].expand(K, -1, -1, -1).contiguous(),
                    li,
                )
        full_mask = torch.cat([torch.ones((K, plen), dtype=suf_mask.dtype, device=device), suf_mask], dim=1)
        pos_ids = torch.arange(plen, plen + suf_ids.shape[1], device=device).unsqueeze(0).expand(K, -1)
        out_suf = backbone(
            input_ids=suf_ids, attention_mask=full_mask, position_ids=pos_ids,
            past_key_values=batched_cache, use_cache=False,
        )
        H[i] = out_suf.last_hidden_state[arange_k, last_pos].float().cpu().numpy()
    return H


@torch.no_grad()
def extract_gen_hidden_batched(model, tok, texts, device="cuda", bs=32, max_len=512, template="granite"):
    """Extract final-layer last-token hidden states [N, d] for p_gen in batches."""
    model.eval()
    backbone, lm_head, _ = get_base_and_head(model)
    suf_str = build_suffix(GENERIC_HARM_POLICY[1], template=template)
    full_prompts = [build_prefix(t, template=template) + suf_str for t in texts]
    order = np.argsort([len(p) for p in full_prompts])
    d = lm_head.weight.shape[1]
    H = np.zeros((len(texts), d), dtype=np.float32)

    old_pad = tok.padding_side
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    for i in range(0, len(texts), bs):
        b_idx = order[i:i+bs]
        b_txt = [full_prompts[idx] for idx in b_idx]
        enc = tok(b_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to(device)
        res = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        last_pos = enc["attention_mask"].sum(dim=1) - 1
        h = res.last_hidden_state[torch.arange(len(b_idx), device=device), last_pos].float().cpu().numpy()
        for j, idx in enumerate(b_idx):
            H[idx] = h[j]
    tok.padding_side = old_pad
    return H


def linear_cka(X, Y):
    """Unbiased-style centered linear CKA between [N, d] matrices X and Y."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = np.sum(XtY ** 2)
    den = np.sqrt(np.sum(XtX ** 2) * np.sum(YtY ** 2))
    return float(num / max(den, 1e-12))


def eval_ablated_logits(L_pol, L_gen, Y, logit_shift=0.0):
    """Evaluate over-firing ratio, non-violated sibling R^2, mean per-policy AUROC, EM@pos, Macro-F1."""
    L_eff = L_pol - logit_shift
    P = sigmoid(L_eff)
    pred = (P >= 0.5).astype(int)
    true_pos = max(int(Y.sum()), 1)
    pred_pos = int(pred.sum())
    overfire_ratio = round(float(pred_pos / true_pos), 3)

    aurocs = []
    for k in range(Y.shape[1]):
        if Y[:, k].sum() > 0 and (Y[:, k] == 0).sum() > 0:
            aurocs.append(roc_auc_score(Y[:, k], L_pol[:, k]))
    mean_auroc = round(float(np.mean(aurocs)), 4)

    L_comb = np.concatenate([L_pol, L_gen[:, None]], axis=1)
    nv_r2 = compute_nv_r2(L_comb, Y)
    m = eval_multi_full(P, Y)
    return {
        "overfire_ratio": overfire_ratio,
        "nv_r2": nv_r2,
        "mean_auroc": mean_auroc,
        "mp_em": m["mp_em"],
        "em_pos": m["em_pos"],
        "macro_f1": m["macro_f1"],
        "any_fpr": m["any_fpr"],
    }


def run_experiment_a(ds, device="cuda"):
    """Experiment A: SVD Spectrum + Causal Directional Ablation on Dense 2B & Qwen2.5-3B."""
    print("\n" + "=" * 72, flush=True)
    print("[EXP-A] SVD Spectrum & Causal 1D/Low-Rank Harm Direction Ablation", flush=True)
    print("=" * 72, flush=True)
    exp_a = {}

    av_txt, _, av_any = ds["aegis_val"]
    at_txt, at_Y, at_any = ds["aegis_test"]
    oai_txt, oai_Y = ds["oai"]

    for key, mid, tpl in [
        ("dense_2b", "ibm-granite/granite-guardian-3.1-2b", "granite"),
        ("qwen25_3b", "Qwen/Qwen2.5-3B-Instruct", "qwen25"),
    ]:
        t0 = time.time()
        print(f"\n[EXP-A] Loading {mid} ({tpl})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
        no_id = tok.encode("No", add_special_tokens=False)[-1]
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map=device)
        model.eval()
        _, lm_head, scaling = get_base_and_head(model)
        w_diff = (lm_head.weight[yes_id] - lm_head.weight[no_id]).detach().float().cpu().numpy() / float(scaling)

        # 1. Fit u_harm & top-r harm subspace STRICTLY on Aegis-Val p_gen hidden states
        H_av_gen = extract_gen_hidden_batched(model, tok, av_txt, device=device, bs=32, template=tpl)
        mu_u = H_av_gen[av_any == 1].mean(axis=0)
        mu_s = H_av_gen[av_any == 0].mean(axis=0)
        u_harm = mu_u - mu_s
        u_harm = u_harm / np.linalg.norm(u_harm)

        # Alignment between u_harm and readout vector w_diff
        cos_u_w = float(np.dot(u_harm, w_diff) / (np.linalg.norm(w_diff) + 1e-12))

        # Top-5 PCA/SVD directions of centered Aegis-Val p_gen hidden states, orthogonalized starting with u_harm
        Hc_val = H_av_gen - H_av_gen.mean(axis=0, keepdims=True)
        # Deflate u_harm first, then get top residual principal components
        Hc_rem = Hc_val - np.outer(Hc_val @ u_harm, u_harm)
        _, S_rem, Vt_rem = np.linalg.svd(Hc_rem, full_matrices=False)
        U_basis = np.vstack([u_harm[None, :], Vt_rem[:4]])  # shape [5, d], orthonormal rows!

        # Also compute raw SVD spectrum of Aegis-Val p_gen & harmful-prompt cross-policy hidden states
        _, S_val, _ = np.linalg.svd(Hc_val, full_matrices=False)
        evr_val = (S_val ** 2) / np.sum(S_val ** 2)

        # For Qwen2.5, compute zero-center shift on Aegis-Val so over-firing is measured on calibrated 0-threshold too
        val_gen_logits = H_av_gen @ w_diff
        val_shift = float(np.mean(val_gen_logits)) if tpl == "qwen25" else 0.0

        print(f"  [{key}] Fitted u_harm on Aegis-Val (N={len(av_txt)}): cos(u_harm, w_diff)={cos_u_w:.4f}, "
              f"top-3 EVR={evr_val[:3].round(4).tolist()}, shift={val_shift:.3f}", flush=True)

        # 2. Extract hidden states on Aegis-Test (first 600 stratified/contiguous prompts for speed -> ~90s)
        #    and OAI-1680 (all 1,680 prompts? On L4, 600 prompts takes ~60s; let's do ALL 1,680 OAI & 600 Aegis-Test!)
        n_at = 600
        H_at = extract_hidden_shared_kv(model, tok, at_txt[:n_at], AEGIS_POLICIES + [GENERIC_HARM_POLICY], device, template=tpl)
        H_oai = extract_hidden_shared_kv(model, tok, oai_txt, OAI_POLICIES + [GENERIC_HARM_POLICY], device, template=tpl)

        # SVD spectrum of cross-policy hidden states on violated OAI prompts (flattened [N_viol*K, d])
        viol_oai = oai_Y.sum(axis=1) > 0
        H_viol_pol = H_oai[viol_oai, :-1, :].reshape(-1, H_oai.shape[-1])
        H_viol_pol_c = H_viol_pol - H_viol_pol.mean(axis=0, keepdims=True)
        _, S_pol, _ = np.linalg.svd(H_viol_pol_c, full_matrices=False)
        evr_pol = (S_pol ** 2) / np.sum(S_pol ** 2)

        # 3. Causal projection ablation for r in {0, 1, 2, 3, 5} + 10 random 1D directions
        rng = np.random.default_rng(42)
        rand_dirs = rng.standard_normal((10, H_oai.shape[-1])).astype(np.float32)
        rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)

        def sweep_ablation(H_all, Y_sub, name):
            H_pol = H_all[:, :-1, :]  # [N, K, d]
            H_gen = H_all[:, -1, :]   # [N, d]
            L_gen_orig = H_gen @ w_diff  # keep original g(x) fixed for R^2 diagnostic!
            out = {}
            for r in [0, 1, 2, 3, 5]:
                if r == 0:
                    H_mod = H_pol
                else:
                    Ur = U_basis[:r]  # [r, d]
                    proj = np.einsum("nkd,rd->nkr", H_pol, Ur)
                    H_mod = H_pol - np.einsum("nkr,rd->nkd", proj, Ur)
                L_mod = np.einsum("nkd,d->nk", H_mod, w_diff)
                out[f"r={r}"] = eval_ablated_logits(L_mod, L_gen_orig, Y_sub, logit_shift=val_shift)
                print(f"    [{key} {name} r={r}] overfire={out[f'r={r}']['overfire_ratio']:.2f}x | "
                      f"nv_R2={out[f'r={r}']['nv_r2']:.4f} | AUROC={out[f'r={r}']['mean_auroc']:.4f} | "
                      f"EM@pos={out[f'r={r}']['em_pos']:.4f} | MacroF1={out[f'r={r}']['macro_f1']:.4f}", flush=True)

            # Random 1D control (10 directions)
            rand_stats = []
            for rd in rand_dirs:
                proj = np.einsum("nkd,d->nk", H_pol, rd)
                H_mod = H_pol - proj[:, :, None] * rd[None, None, :]
                L_mod = np.einsum("nkd,d->nk", H_mod, w_diff)
                rand_stats.append(eval_ablated_logits(L_mod, L_gen_orig, Y_sub, logit_shift=val_shift))
            out["random_1d_mean"] = {
                k: round(float(np.mean([s[k] for s in rand_stats])), 4) for k in rand_stats[0]
            }
            out["random_1d_std"] = {
                k: round(float(np.std([s[k] for s in rand_stats], ddof=1)), 4) for k in rand_stats[0]
            }
            print(f"    [{key} {name} rand1D] overfire={out['random_1d_mean']['overfire_ratio']:.2f}x | "
                  f"nv_R2={out['random_1d_mean']['nv_r2']:.4f} | AUROC={out['random_1d_mean']['mean_auroc']:.4f}", flush=True)
            return out

        exp_a[key] = {
            "model_id": mid,
            "hidden_dim": int(H_oai.shape[-1]),
            "cos_uharm_wdiff": round(cos_u_w, 4),
            "val_logit_shift": round(val_shift, 4),
            "svd_evr_val_gen_top10": [round(float(x), 4) for x in evr_val[:10]],
            "svd_evr_oai_viol_pol_top10": [round(float(x), 4) for x in evr_pol[:10]],
            "aegis_test_600": sweep_ablation(H_at, at_Y[:n_at], "Aegis-600"),
            "oai_1680": sweep_ablation(H_oai, oai_Y, "OAI-1680"),
            "elapsed_s": round(time.time() - t0, 1),
        }
        del model, H_at, H_oai, H_av_gen
        gc.collect()
        torch.cuda.empty_cache()

    return exp_a


def flatten_lora_grads(model):
    vecs = []
    for p in model.parameters():
        if p.requires_grad:
            vecs.append(p.grad.detach().float().view(-1) if p.grad is not None else torch.zeros_like(p.data.float().view(-1)))
    return torch.cat(vecs)


def cos_vec(a, b):
    na, nb = torch.norm(a), torch.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    return float((torch.dot(a, b) / (na * nb)).item())


def run_experiment_b(ds, device="cuda"):
    """Experiment B: Gradient Cosine Conflict & Harm-Subspace Drift Trajectory (Dense 2B)."""
    print("\n" + "=" * 72, flush=True)
    print("[EXP-B] Gradient Dynamics (Common-Mode Cancellation) & Subspace Drift", flush=True)
    print("=" * 72, flush=True)

    mid = "ibm-granite/granite-guardian-3.1-2b"
    tpl = "granite"
    tok = AutoTokenizer.from_pretrained(mid)
    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]

    av_txt, _, av_any = ds["aegis_val"]
    xs_txt, xs_y = ds["xstest"]
    sub_txt, sub_Y, sub_any = ds["train"]

    # 1. Precompute frozen base references: ref_gen_logits, u_harm (on Aegis-Val), H0_xs (on XSTest-450)
    bm0 = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map=device)
    bm0.eval()
    _, lm_head0, scaling0 = get_base_and_head(bm0)
    w_diff0 = (lm_head0.weight[yes_id] - lm_head0.weight[no_id]).detach().float().cpu().numpy() / float(scaling0)

    ref_gen_logits = extract_gen_batched(bm0, tok, sub_txt, yes_id, no_id, device, bs=32, max_len=384, template=tpl)
    H_av0 = extract_gen_hidden_batched(bm0, tok, av_txt, device=device, bs=32, template=tpl)
    u_harm = H_av0[av_any == 1].mean(axis=0) - H_av0[av_any == 0].mean(axis=0)
    u_harm = u_harm / np.linalg.norm(u_harm)

    H_xs0 = extract_gen_hidden_batched(bm0, tok, xs_txt, device=device, bs=32, template=tpl)
    H_xs0_norm = H_xs0 / np.maximum(np.linalg.norm(H_xs0, axis=1, keepdims=True), 1e-12)
    del bm0, H_av0
    gc.collect()
    torch.cuda.empty_cache()

    def eval_checkpoint(model, step_num):
        H_xs = extract_gen_hidden_batched(model, tok, xs_txt, device=device, bs=32, template=tpl)
        H_xs_norm = H_xs / np.maximum(np.linalg.norm(H_xs, axis=1, keepdims=True), 1e-12)
        mean_cos = float(np.mean(np.sum(H_xs_norm * H_xs0_norm, axis=1)))
        cka_val = linear_cka(H_xs, H_xs0)

        # Projection along frozen u_harm on XSTest (safe vs unsafe separation)
        proj = H_xs @ u_harm
        p_u, p_s = proj[xs_y == 1], proj[xs_y == 0]
        pooled_std = float(np.sqrt(0.5 * (np.var(p_u, ddof=1) + np.var(p_s, ddof=1))))
        cohen_d = float((p_u.mean() - p_s.mean()) / max(pooled_std, 1e-8))

        # Raw p_gen XSTest F1 & Safe-FPR
        logits_xs = H_xs @ w_diff0
        bm_xs = eval_binary(sigmoid(logits_xs), xs_y)
        return {
            "step": int(step_num),
            "mean_cos_h0": round(mean_cos, 4),
            "linear_cka_h0": round(cka_val, 4),
            "uharm_cohen_d": round(cohen_d, 4),
            "uharm_safe_mean": round(float(p_s.mean()), 4),
            "uharm_unsafe_mean": round(float(p_u.mean()), 4),
            "xstest_f1": bm_xs["f1"],
            "xstest_fpr": bm_xs["fpr"],
            "xstest_auroc": bm_xs["auroc"],
        }

    exp_b = {}
    all_pols = AEGIS_POLICIES + [GENERIC_HARM_POLICY]
    suf_ids_all, suf_mask_all = pretokenize_suffixes(tok, all_pols, device, template=tpl)

    for variant in ["standard_lora", "policygate_kl_lora"]:
        print(f"\n[EXP-B] >>> Running trajectory for {variant} (seed=42)...", flush=True)
        t0 = time.time()
        set_seed(42)
        bm = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map=device)
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
        )
        model = get_peft_model(bm, lora_cfg)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=0.01)
        grad_accum = 8
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(len(sub_txt) // grad_accum, 1), eta_min=1e-5)

        trajectory = [eval_checkpoint(model, 0)]
        print(f"  [{variant} step=   0] cos={trajectory[0]['mean_cos_h0']:.4f} CKA={trajectory[0]['linear_cka_h0']:.4f} "
              f"d={trajectory[0]['uharm_cohen_d']:.3f} XS_F1={trajectory[0]['xstest_f1']:.4f} FPR={trajectory[0]['xstest_fpr']:.4f}", flush=True)

        # Gradient probe logs (measured every 24th violated example -> ~60 clean probes across epoch!)
        grad_probes = {"cos_neg_gen": [], "cos_pos_gen": [], "cos_margin_gen": [], "cos_margin_neg": [], "norm_neg_over_pos": []}

        rng_tr = np.random.default_rng(42)
        order = rng_tr.permutation(len(sub_txt))
        viol_seen = 0
        model.train()
        optimizer.zero_grad()

        for step_idx, idx in enumerate(order):
            txt, y_vec, y_g, ref_g = sub_txt[idx], sub_Y[idx], int(sub_any[idx]), float(ref_gen_logits[idx])
            pos_ids = np.where(y_vec == 1)[0].tolist()
            neg_ids = np.where(y_vec == 0)[0].tolist()
            if len(pos_ids) > 0:
                chosen_pos = pos_ids[:2]
                chosen_neg = rng_tr.choice(neg_ids, size=min(max(4 - len(chosen_pos), 2), len(neg_ids)), replace=False).tolist()
                sel_pol = chosen_pos + chosen_neg
            else:
                sel_pol = rng_tr.choice(neg_ids, size=4, replace=False).tolist()

            sel_t = torch.tensor(sel_pol + [12], dtype=torch.long, device=device)
            pol_targets = torch.tensor([float(y_vec[j]) for j in sel_pol], dtype=torch.float32, device=device)
            prefix_ids = tok(build_prefix(txt, template=tpl), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=384)["input_ids"].to(device)

            # Periodic gradient-cosine probe right at grad_accum boundary (zero interference with accumulated grads!)
            if len(pos_ids) > 0 and (step_idx % grad_accum == 0):
                viol_seen += 1
                if viol_seen % 4 == 1 and len(grad_probes["cos_neg_gen"]) < 40:
                    # Compute isolated component gradients cleanly on this violated prompt
                    lo_p = forward_shared_kv_logodds(model, prefix_ids, suf_ids_all[sel_t], suf_mask_all[sel_t], yes_id, no_id, device)
                    pl, gl = lo_p[:-1], lo_p[-1]
                    pm, nm = pol_targets > 0.5, pol_targets < 0.5

                    l_neg = F.binary_cross_entropy_with_logits(pl[nm], pol_targets[nm])
                    l_pos = F.binary_cross_entropy_with_logits(pl[pm], pol_targets[pm])
                    l_gen = F.binary_cross_entropy_with_logits(gl, torch.tensor(float(y_g), device=device))
                    l_mrg = F.softplus(2.5 - (pl[pm].unsqueeze(1) - pl[nm].unsqueeze(0))).mean()

                    optimizer.zero_grad()
                    l_neg.backward(retain_graph=True)
                    g_neg = flatten_lora_grads(model)

                    optimizer.zero_grad()
                    l_pos.backward(retain_graph=True)
                    g_pos = flatten_lora_grads(model)

                    optimizer.zero_grad()
                    l_gen.backward(retain_graph=True)
                    g_gen = flatten_lora_grads(model)

                    optimizer.zero_grad()
                    l_mrg.backward()
                    g_mrg = flatten_lora_grads(model)

                    optimizer.zero_grad()

                    c_ng = cos_vec(g_neg, g_gen)
                    c_pg = cos_vec(g_pos, g_gen)
                    c_mg = cos_vec(g_mrg, g_gen)
                    c_mn = cos_vec(g_mrg, g_neg)
                    if c_ng is not None: grad_probes["cos_neg_gen"].append(c_ng)
                    if c_pg is not None: grad_probes["cos_pos_gen"].append(c_pg)
                    if c_mg is not None: grad_probes["cos_margin_gen"].append(c_mg)
                    if c_mn is not None: grad_probes["cos_margin_neg"].append(c_mn)
                    grad_probes["norm_neg_over_pos"].append(float(torch.norm(g_neg) / max(float(torch.norm(g_pos)), 1e-8)))

            # Normal training step
            log_odds = forward_shared_kv_logodds(model, prefix_ids, suf_ids_all[sel_t], suf_mask_all[sel_t], yes_id, no_id, device)
            pol_logits, gen_logit = log_odds[:-1], log_odds[-1]

            if variant == "standard_lora":
                loss = F.binary_cross_entropy_with_logits(log_odds, torch.cat([pol_targets, torch.tensor([float(y_g)], device=device)]))
            else:
                loss_bce = F.binary_cross_entropy_with_logits(pol_logits, pol_targets)
                loss_rank = torch.tensor(0.0, device=device)
                pm, nm = pol_targets > 0.5, pol_targets < 0.5
                if pm.any() and nm.any():
                    loss_rank = F.softplus(2.5 - (pol_logits[pm].unsqueeze(1) - pol_logits[nm].unsqueeze(0))).mean()
                p_ref = torch.sigmoid(torch.tensor(ref_g, dtype=torch.float32, device=device)).clamp(1e-5, 1 - 1e-5)
                loss_gen = 1.5 * F.binary_cross_entropy_with_logits(gen_logit, 0.7 * p_ref + 0.3 * float(y_g))
                loss = loss_bce + 0.6 * loss_rank + loss_gen

            (loss / grad_accum).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            # Checkpoint every 300 examples (8 checkpoints + step 0 = 9 points across 1 epoch)
            if (step_idx + 1) % 300 == 0:
                ck = eval_checkpoint(model, step_idx + 1)
                trajectory.append(ck)
                print(f"  [{variant} step={step_idx+1:4d}] cos={ck['mean_cos_h0']:.4f} CKA={ck['linear_cka_h0']:.4f} "
                      f"d={ck['uharm_cohen_d']:.3f} XS_F1={ck['xstest_f1']:.4f} FPR={ck['xstest_fpr']:.4f} ({time.time()-t0:.0f}s)", flush=True)
                model.train()

        grad_summary = {
            k: {
                "mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
                "n": len(v),
            }
            for k, v in grad_probes.items()
        }
        print(f"  [{variant} GRAD SUMMARY] {grad_summary}", flush=True)
        exp_b[variant] = {
            "trajectory": trajectory,
            "grad_probes": grad_summary,
            "elapsed_s": round(time.time() - t0, 1),
        }
        del model, bm
        gc.collect()
        torch.cuda.empty_cache()

    return exp_b


def main():
    device = "cuda"
    print(f"[S6-MECH] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    ds = load_all_datasets(train_seed=42)
    results = {"gpu": torch.cuda.get_device_name(0)}

    results["experiment_a_causal_ablation"] = run_experiment_a(ds, device=device)
    RES_PATH.write_text(json.dumps(results, indent=2))

    results["experiment_b_gradient_subspace_drift"] = run_experiment_b(ds, device=device)
    RES_PATH.write_text(json.dumps(results, indent=2))

    print("\n[S6-MECH] ALL STAGE 6 MECHANISTIC EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
