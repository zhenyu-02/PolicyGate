#!/usr/bin/env python3
"""CPU-only (< 2s) deterministic verification of ALL 6 PolicyGate paper tables, 27 SHA-256 artifacts, & Proposition 1."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from policygate import prop1_predict, sigmoid


def assert_close(actual, expected, tol=0.06, label=""):
    if abs(actual - expected) > tol:
        raise AssertionError(f"[FAIL] {label}: actual={actual:.4f} vs expected={expected:.4f} (tol={tol})")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    vr = ROOT / "verified_results"
    s3 = json.load(open(vr / "s3_master_verified.json"))
    s4_diag = json.load(open(vr / "local_diagnostics_s4.json"))
    s5 = json.load(open(vr / "s5_master_verified.json"))
    s6 = json.load(open(vr / "s6_mechanistic_results.json"))
    cal = json.load(open(vr / "prop1_calibration_weights.json"))

    print("=== 1. Verifying SHA256SUMS.txt Across All 27 Locked JSON & .npz Artifacts (19 .npz + 8 JSON) ===")
    sha_lines = [ln.strip() for ln in (vr / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    assert len(sha_lines) == 27, f"Expected 27 SHA-256 entries, found {len(sha_lines)}"
    for ln in sha_lines:
        expected_sha, rel_path = ln.split(maxsplit=1)
        actual_sha = sha256_of(vr / rel_path)
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel_path}"
    print(f"  [PASS] All {len(sha_lines)} artifacts (8 JSONs + 19 raw .npz files) match SHA256SUMS.txt!")

    print("=== 2. Verifying Table 1 (Main 3-Seed 2x3 Factorial) & Table 5 (Aegis-Dedup & Macro Breakdown) ===")
    d2b_pg = s3["backbones"]["dense_2b"]["pg_kl_lora_plus_prop1"]
    moe_pg = s3["backbones"]["moe_3b"]["pg_kl_lora_plus_prop1"]
    assert_close(d2b_pg["aegis_test"]["mp_em"]["mean"] * 100, 63.17, label="T1 Dense 2B Aegis MP-EM")
    assert_close(d2b_pg["oai_1680"]["mp_em"]["mean"] * 100, 69.46, label="T1 Dense 2B OAI-1680 MP-EM")
    assert_close(d2b_pg["xstest_450"]["f1"]["mean"] * 100, 87.15, label="T1 Dense 2B XSTest F1")
    assert_close(d2b_pg["toxicchat_1500"]["f1"]["mean"] * 100, 73.78, label="T1 Dense 2B ToxicChat-1500 F1")
    assert_close(moe_pg["aegis_test"]["mp_em"]["mean"] * 100, 61.54, label="T1 MoE 3B Aegis MP-EM")
    assert_close(moe_pg["oai_1680"]["mp_em"]["mean"] * 100, 65.18, label="T1 MoE 3B OAI-1680 MP-EM")
    assert_close(moe_pg["xstest_450"]["f1"]["mean"] * 100, 81.85, label="T1 MoE 3B XSTest F1")
    assert_close(moe_pg["toxicchat_1500"]["f1"]["mean"] * 100, 73.19, label="T1 MoE 3B ToxicChat-1500 F1")
    assert_close(d2b_pg["aegis_test_dedup"]["mp_em"]["mean"] * 100, 64.31, label="T5 Dense 2B Aegis-Dedup MP-EM")
    assert_close(moe_pg["aegis_test_dedup"]["mp_em"]["mean"] * 100, 62.71, label="T5 MoE 3B Aegis-Dedup MP-EM")
    assert_close(d2b_pg["oai_1680"]["any_f1"]["mean"] * 100, 77.19, label="T5 Dense 2B OAI Any-F1")
    assert_close(moe_pg["oai_1680"]["any_f1"]["mean"] * 100, 75.99, label="T5 MoE 3B OAI Any-F1")
    print("  [PASS] Table 1 and Table 5 verified!")

    print("=== 3. Verifying Proposition 1 Identity (< 1e-12) on Real Saved OAI-1680 .npz Log-Odds ===")
    npz_files = sorted((vr / "logodds_npz").glob("logits_granite-guardian-3.1-2b_policygate_kl_lora_s*.npz"))
    for f in npz_files:
        seed_key = f.stem.replace("logits_granite-guardian-3.1-2b_", "")
        params = cal["granite_dense_2b_l4"][seed_key]
        arr = np.load(f)
        L_oai = arr["L_oai"]
        P_oai = prop1_predict(L_oai[:, :-1], L_oai[:, -1], params)
        _, ag, tg, _, _ = params
        p_harm = sigmoid(ag * (L_oai[:, -1].astype(float) - tg))
        max_diff = float(np.max(np.abs(P_oai.max(axis=1) - p_harm)))
        assert max_diff < 1e-12, f"Proposition 1 violated on {f.name}: max_diff={max_diff}"
    print(f"  [PASS] Proposition 1 identity (max diff < 1e-12) verified on all {len(npz_files)} real seed .npz files!")

    print("=== 4. Verifying Table 2 (4-Way Loss Ablation & Full ToxicChat), Table 3 (Qwen2.5-3B), & Table 4 (K=32 Latency) ===")
    ab = s5["dense_2b_4way_ablation_3seed"]
    for k_json, exp_oai, exp_xs, exp_tc2853 in [
        ("standard_lora", 64.05, 80.42, 72.81),
        ("margin_only", 63.81, 81.39, 73.53),
        ("kl_only", 71.62, 86.12, 68.96),
        ("policygate_kl_lora", 71.19, 86.13, 68.79),
    ]:
        row = ab[k_json]
        assert_close(row["oai_mp_em"]["mean"], exp_oai, label=f"T2 {k_json} OAI MP-EM")
        assert_close(row["xstest_f1"]["mean"], exp_xs, label=f"T2 {k_json} XSTest F1")
        assert_close(row["tc2853_f1"]["mean"], exp_tc2853, label=f"T2 {k_json} TC-2853 F1")
    q_pg = s5["qwen25_3b_3seed"]["policygate_kl_lora"]["prop1_decode"]
    assert_close(q_pg["oai_mp_em"]["mean"], 56.71, label="T3 Qwen2.5-3B OAI MP-EM")
    assert_close(q_pg["xstest_f1"]["mean"], 81.33, label="T3 Qwen2.5-3B XSTest F1")
    assert_close(q_pg["tc2853_f1"]["mean"], 68.88, label="T3 Qwen2.5-3B TC-2853 F1")
    lat = s5["latency_k32"]["models"]
    assert_close(lat["dense_2b"]["scaling"]["K=32"]["speedup_p95"], 9.79, label="T4 Dense 2B K=32 speedup")
    assert_close(lat["moe_3b"]["scaling"]["K=32"]["speedup_p95"], 14.50, label="T4 MoE 3B K=32 speedup")
    assert_close(lat["qwen25_3b"]["scaling"]["K=32"]["speedup_p95"], 10.20, label="T4 Qwen2.5-3B K=32 speedup")
    print("  [PASS] Table 2, Table 3, and Table 4 verified!")

    print("=== 5. Verifying Table 6 (Spillover R2, Universal Platt, Paired Bootstrap) & Stage 6 Causal/CKA Diagnostics ===")
    assert_close(s4_diag["mechanistic_r2"]["dense_2b"]["oai_1680"]["raw"]["non_viol_sibling_r2"], 0.584, tol=0.002, label="T6 Dense OAI Raw R2")
    assert_close(s4_diag["mechanistic_r2"]["dense_2b"]["oai_1680"]["pg_kl"]["non_viol_sibling_r2"], 0.092, tol=0.002, label="T6 Dense OAI PG R2")
    assert_close(s4_diag["universal_platt"]["dense_2b"]["pg_kl_platt"]["xs_f1"]["mean"], 70.15, label="T6 Dense PG+Platt XSTest F1")
    assert_close(s4_diag["bootstrap_10000_oai_mpem"]["dense_2b"]["diff_pp"], 5.65, label="T6 Dense 10k bootstrap diff")
    exp_a = s6["experiment_a_causal_ablation"]["dense_2b"]["oai_1680"]
    assert_close(exp_a["r=1"]["nv_r2"], 0.145, tol=0.005, label="S6 Granite OAI r=1 ablated R2")
    exp_b = s6["experiment_b_gradient_subspace_drift"]
    assert_close(exp_b["standard_lora"]["trajectory"][-1]["linear_cka_h0"], 0.884, tol=0.005, label="S6 Std-LoRA XSTest CKA")
    assert_close(exp_b["policygate_kl_lora"]["trajectory"][-1]["linear_cka_h0"], 0.948, tol=0.005, label="S6 PolicyGate XSTest CKA")
    print("  [PASS] Table 6 and Stage 6 causal/CKA numbers verified!")
    print("\nALL 6 POLICYGATE PAPER TABLES, 27 SHA-256 ARTIFACTS, & PROPOSITION 1 CHECKS PASSED!")


if __name__ == "__main__":
    main()
