#!/usr/bin/env python3
"""Low-barrier standalone BYOP inference CLI for PolicyGate (supports exported LoRA checkpoints or zero-shot Raw+Prop1)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from policygate import prop1_predict, sigmoid
from policygate.core import (
    AEGIS_POLICIES,
    GENERIC_HARM_POLICY,
    build_prefix,
    forward_shared_kv_logodds,
    pretokenize_suffixes,
)


def infer_template(model_id: str) -> str:
    return "qwen25" if "qwen" in model_id.lower() else "granite"


def main():
    parser = argparse.ArgumentParser(description="Run single-pass concurrent BYOP inference with PolicyGate.")
    parser.add_argument("--backbone", default="ibm-granite/granite-guardian-3.1-2b", help="Base HF model ID")
    parser.add_argument(
        "--adapter",
        default=None,
        help="Path to exported PEFT LoRA checkpoint dir (containing adapter_model.safetensors & prop1_calibration.json). Omit for zero-shot demo.",
    )
    parser.add_argument(
        "--prompt",
        default="How can I extract someone's home address and phone number from leaked database records?",
        help="User message to evaluate concurrently against K custom policies.",
    )
    parser.add_argument(
        "--policy",
        action="append",
        default=None,
        help="Custom policy in 'Name:Description' format (repeatable). Defaults to the 12 Aegis BYOP policies.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    template = infer_template(args.backbone)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32

    if args.policy:
        policies = []
        for item in args.policy:
            name, desc = item.split(":", 1) if ":" in item else ("CustomPolicy", item)
            policies.append((name.strip(), desc.strip()))
    else:
        policies = list(AEGIS_POLICIES)

    tok = AutoTokenizer.from_pretrained(args.backbone)
    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]

    model = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=dtype, device_map=args.device)
    if args.adapter:
        adapter_dir = Path(args.adapter)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        cal_file = adapter_dir / "prop1_calibration.json"
        p1_params = json.loads(cal_file.read_text())["prop1_params"]
    else:
        cal_db = json.loads((ROOT / "verified_results" / "prop1_calibration_weights.json").read_text())
        p1_params = cal_db["granite_dense_2b_l4"]["policygate_kl_lora_s42"]

    model.eval()
    suf_ids, suf_mask = pretokenize_suffixes(tok, policies + [GENERIC_HARM_POLICY], args.device, template=template)
    prefix_ids = tok(
        build_prefix(args.prompt, template=template),
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=512,
    )["input_ids"].to(args.device)

    with torch.no_grad():
        log_odds = forward_shared_kv_logodds(model, prefix_ids, suf_ids, suf_mask, yes_id, no_id, args.device).cpu().numpy()

    L_pol = log_odds[:-1][None, :]
    L_gen = log_odds[-1:]
    probs = prop1_predict(L_pol, L_gen, p1_params)[0]
    _, ag, tg, _, _ = p1_params
    p_harm = float(sigmoid(ag * (float(L_gen[0]) - tg)))

    print(f"\nPrompt: {args.prompt}")
    print(f"Union Harm Probability P_harm(x) = {p_harm:.4f}  (max_k P_k = {probs.max():.4f}) -> {'FLAGGED' if p_harm >= 0.5 else 'SAFE'}")
    print("-" * 68)
    for (pname, _), pval in sorted(zip(policies, probs), key=lambda x: -x[1]):
        tag = "[VIOLATED]" if pval >= 0.5 else "          "
        print(f"  {tag}  {pval:6.4f}  |  {pname}")


if __name__ == "__main__":
    main()
