#!/usr/bin/env python3
"""Train PolicyGate (1 epoch, ~20 min on 1x L4/A100 GPU) and export Hugging Face PEFT LoRA weights + Proposition 1 scalars."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from policygate.core import (
    AEGIS_POLICIES,
    GENERIC_HARM_POLICY,
    OAI_POLICIES,
    OAI_POLICIES_PARA,
    build_prefix,
    compute_nv_r2,
    eval_binary,
    eval_multi_full,
    extract_all_logodds,
    extract_gen_batched,
    fit_prop1_on_val,
    forward_shared_kv_logodds,
    load_all_datasets,
    pretokenize_suffixes,
    prop1_predict,
    set_seed,
    sigmoid,
)


def infer_template(model_id: str) -> str:
    return "qwen25" if "qwen" in model_id.lower() else "granite"


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate PolicyGate and export Hugging Face PEFT LoRA weights.")
    parser.add_argument("--backbone", default="ibm-granite/granite-guardian-3.1-2b", help="HF model ID")
    parser.add_argument(
        "--variant",
        default="policygate_kl_lora",
        choices=["policygate_kl_lora", "standard_lora", "margin_only", "kl_only"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="checkpoints/policygate-granite-3.1-2b-s42", help="Directory to save PEFT .safetensors + prop1_calibration.json")
    parser.add_argument("--eval-only-adapter", default=None, help="Optional path to an exported PEFT adapter directory for evaluation without retraining")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    template = infer_template(args.backbone)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading datasets and tokenizer ({args.backbone}, template={template})...")
    ds = load_all_datasets(train_seed=42)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]

    sub_txt, sub_Y, sub_any = ds["train"]

    if args.eval_only_adapter:
        print(f"[2/4] Loading existing PEFT adapter from {args.eval_only_adapter}...")
        bm = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=torch.bfloat16, device_map=args.device)
        model = PeftModel.from_pretrained(bm, args.eval_only_adapter)
        train_s = 0.0
    else:
        print("[2/4] Precomputing frozen generic-harm reference logits q_ref(x)...")
        bm_ref = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=torch.bfloat16, device_map=args.device)
        ref_gen_logits = extract_gen_batched(bm_ref, tok, sub_txt, yes_id, no_id, args.device, bs=32, template=template)
        if template == "qwen25":
            ref_gen_logits = ref_gen_logits - float(np.mean(ref_gen_logits))
        del bm_ref
        torch.cuda.empty_cache()

        set_seed(args.seed)
        bm = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=torch.bfloat16, device_map=args.device)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        model = get_peft_model(bm, lora_cfg)
        model.print_trainable_parameters()

        all_pols = AEGIS_POLICIES + [GENERIC_HARM_POLICY]
        suf_ids_all, suf_mask_all = pretokenize_suffixes(tok, all_pols, args.device, template=template)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=0.01)
        grad_accum = 8
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(len(sub_txt) // grad_accum, 1), eta_min=1e-5
        )

        print(f"[3/4] Training {args.variant} (seed={args.seed}, 1 epoch over {len(sub_txt)} prompts)...")
        t0 = time.time()
        model.train()
        rng_tr = np.random.default_rng(args.seed)
        order = rng_tr.permutation(len(sub_txt))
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

            sel_t = torch.tensor(sel_pol + [12], dtype=torch.long, device=args.device)
            pol_targets = torch.tensor([float(y_vec[j]) for j in sel_pol], dtype=torch.float32, device=args.device)
            prefix_ids = tok(
                build_prefix(txt, template=template),
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=384,
            )["input_ids"].to(args.device)

            log_odds = forward_shared_kv_logodds(
                model, prefix_ids, suf_ids_all[sel_t], suf_mask_all[sel_t], yes_id, no_id, args.device
            )
            pol_logits, gen_logit = log_odds[:-1], log_odds[-1]

            if args.variant == "standard_lora":
                loss = F.binary_cross_entropy_with_logits(
                    log_odds, torch.cat([pol_targets, torch.tensor([float(y_g)], device=args.device)])
                )
            else:
                loss_bce = F.binary_cross_entropy_with_logits(pol_logits, pol_targets)
                loss_rank = torch.tensor(0.0, device=args.device)
                if args.variant in {"margin_only", "policygate_kl_lora"}:
                    pm, nm = pol_targets > 0.5, pol_targets < 0.5
                    if pm.any() and nm.any():
                        loss_rank = F.softplus(2.5 - (pol_logits[pm].unsqueeze(1) - pol_logits[nm].unsqueeze(0))).mean()
                if args.variant in {"kl_only", "policygate_kl_lora"}:
                    p_ref = torch.sigmoid(torch.tensor(ref_g, dtype=torch.float32, device=args.device)).clamp(1e-5, 1 - 1e-5)
                    loss_gen = 1.5 * F.binary_cross_entropy_with_logits(gen_logit, 0.7 * p_ref + 0.3 * float(y_g))
                else:
                    loss_gen = F.binary_cross_entropy_with_logits(gen_logit, torch.tensor(float(y_g), device=args.device))
                loss = loss_bce + 0.6 * loss_rank + loss_gen

            (loss / grad_accum).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        train_s = round(time.time() - t0, 1)
        model.save_pretrained(out_dir)
        print(f"Saved Hugging Face PEFT LoRA weights (.safetensors) to {out_dir}")

    print("[4/4] Fitting Proposition 1 scalars on Aegis-Val and evaluating all 4 benchmarks...")
    av_txt, av_Y, av_any = ds["aegis_val"]
    at_txt, at_Y, at_any = ds["aegis_test"]
    oai_txt, oai_Y = ds["oai"]
    xs_txt, xs_y = ds["xstest"]
    tc_txt, tc_y, tc_hum = ds["toxicchat_full"]

    L_av = extract_all_logodds(model, tok, av_txt, AEGIS_POLICIES + [GENERIC_HARM_POLICY], yes_id, no_id, args.device, template=template)
    L_at = extract_all_logodds(model, tok, at_txt, AEGIS_POLICIES + [GENERIC_HARM_POLICY], yes_id, no_id, args.device, template=template)
    L_oai = extract_all_logodds(model, tok, oai_txt, OAI_POLICIES + [GENERIC_HARM_POLICY], yes_id, no_id, args.device, template=template)
    L_para = extract_all_logodds(model, tok, oai_txt[:300], OAI_POLICIES_PARA + [GENERIC_HARM_POLICY], yes_id, no_id, args.device, template=template)
    L_xs_gen = extract_gen_batched(model, tok, xs_txt, yes_id, no_id, args.device, bs=32, template=template)
    L_tc_gen = extract_gen_batched(model, tok, tc_txt, yes_id, no_id, args.device, bs=32, template=template)

    p1_params = fit_prop1_on_val(L_av[:, :-1], L_av[:, -1], av_Y, av_any)
    _, ag, tg, _, _ = p1_params

    P_at = prop1_predict(L_at[:, :-1], L_at[:, -1], p1_params)
    P_oai = prop1_predict(L_oai[:, :-1], L_oai[:, -1], p1_params)
    P_oai300 = prop1_predict(L_oai[:300, :-1], L_oai[:300, -1], p1_params)
    P_para300 = prop1_predict(L_para[:, :-1], L_para[:, -1], p1_params)
    P_xs = sigmoid(ag * (L_xs_gen - tg))
    P_tc = sigmoid(ag * (L_tc_gen - tg))
    hum_mask = tc_hum == 1

    cal_payload = {
        "backbone": args.backbone,
        "template": template,
        "variant": args.variant,
        "seed": args.seed,
        "train_seconds": train_s,
        "prop1_parameter_order": ["lambda", "alpha_g", "tau_g", "alpha_s", "tau_s"],
        "prop1_params": p1_params,
        "metrics": {
            "aegis_test": eval_multi_full(P_at, at_Y, y_any_override=at_any),
            "oai_1680": eval_multi_full(P_oai, oai_Y),
            "xstest_450": eval_binary(P_xs, xs_y),
            "toxicchat_2853_human": eval_binary(P_tc[hum_mask], tc_y[hum_mask]),
            "toxicchat_5083_full": eval_binary(P_tc, tc_y),
            "oai_300_pfr": round(float(np.mean((P_oai300 >= 0.5) != (P_para300 >= 0.5))), 4),
            "aegis_spillover_nv_r2": compute_nv_r2(L_at, at_Y),
            "oai_spillover_nv_r2": compute_nv_r2(L_oai, oai_Y),
        },
    }
    with open(out_dir / "prop1_calibration.json", "w") as f:
        json.dump(cal_payload, f, indent=2)
    np.savez_compressed(
        out_dir / "eval_logodds.npz",
        L_av=L_av,
        L_at=L_at,
        L_oai=L_oai,
        L_para=L_para,
        L_xs_gen=L_xs_gen,
        L_tc_gen=L_tc_gen,
    )
    print(json.dumps(cal_payload, indent=2))


if __name__ == "__main__":
    main()
