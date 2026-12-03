"""Unit tests for head-to-head statistical testing, BH-FDR, Win/Tie/Loss & discordance attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcell_approach.evaluation.head_to_head import (
    analyze_discordance,
    benjamini_hochberg_fdr,
    classify_win_tie_loss,
    cluster_paired_bootstrap,
    compare_reference_vs_competitors,
    delong_paired_test,
    metric_intra_group_macro_auroc,
    metric_patient_fr,
    metric_patient_ttif,
    spearman_correlation_matrix,
)


def test_delong_paired_detects_clear_winner_and_identical_tie():
    rng = np.random.default_rng(7)
    n = 300
    y = np.array([0] * 150 + [1] * 150)
    strong = y * 1.8 + rng.normal(0, 1.0, size=n)
    weak = y * 0.3 + rng.normal(0, 1.0, size=n)

    res = delong_paired_test(y, strong, weak)
    assert res["auc_a"] > res["auc_b"] + 0.15
    assert res["p_value"] < 1e-4
    assert res["ci_low"] > 0.0

    tie = delong_paired_test(y, strong, strong)
    assert tie["diff"] == 0.0
    assert tie["p_value"] == 1.0


def test_benjamini_hochberg_fdr_monotonic_and_bounded():
    raw = [0.001, 0.02, 0.04, 0.50]
    q = benjamini_hochberg_fdr(raw)
    assert len(q) == 4
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert q[0] <= q[1] <= q[2] <= q[3]
    assert abs(q[0] - 0.004) < 1e-9


def test_cluster_bootstrap_and_win_tie_loss_matrix():
    rng = np.random.default_rng(11)
    rows = []
    for cl in range(60):
        allele = "HLA-A*02:01" if cl % 2 == 0 else "HLA-B*07:02"
        label = 1 if (cl % 3 == 0) else 0
        for rep in range(3):
            s_ref = (1.5 if label else 0.0) + rng.normal(0, 0.6)
            s_bad = (0.1 if label else 0.0) + rng.normal(0, 0.9)
            s_near = s_ref + rng.normal(0, 0.05)
            rows.append(
                {
                    "peptide": f"SIINFEK{cl:02d}{rep}",
                    "canonical_allele": allele,
                    "source_organism": "viral_x",
                    "regime": "viral",
                    "cluster_id": f"C{cl}",
                    "label": label,
                    "ref_model": s_ref,
                    "weak_model": s_bad,
                    "near_model": s_near,
                }
            )
    df = pd.DataFrame(rows)
    boot = cluster_paired_bootstrap(
        df["label"].to_numpy(),
        df["ref_model"].to_numpy(),
        df["weak_model"].to_numpy(),
        df["cluster_id"].to_numpy(),
        metric_fn=metric_intra_group_macro_auroc,
        group_ids=df["canonical_allele"].to_numpy(),
        n_boot=400,
        seed=42,
    )
    assert boot["diff"] > 0.20
    assert boot["p_value"] < 0.02

    comp_df = compare_reference_vs_competitors(
        df,
        ref_col="ref_model",
        comp_cols=["weak_model", "near_model"],
        n_boot=400,
        seed=42,
    )
    verdict_weak = comp_df.loc[comp_df["competitor"] == "weak_model", "verdict_pooled_auroc"].iloc[0]
    verdict_near = comp_df.loc[comp_df["competitor"] == "near_model", "verdict_pooled_auroc"].iloc[0]
    assert verdict_weak == "WIN"
    assert verdict_near == "TIE"
    assert classify_win_tie_loss(0.005, 0.001, practical_margin=0.015) == "TIE"
    assert classify_win_tie_loss(-0.05, 0.01, practical_margin=0.015) == "LOSS"


def test_patient_ttif_fr_spearman_and_discordance():
    df = pd.DataFrame(
        {
            "peptide": [f"AAAA{i:05d}" for i in range(60)],
            "canonical_allele": ["HLA-C*07:02"] * 45 + ["HLA-A*02:01"] * 15,
            "regime": ["viral"] * 60,
            "patient_id": ["P1"] * 30 + ["P2"] * 30,
            "label": ([1] * 6 + [0] * 24) * 2,
            # Ref weak on HLA-C, strong on HLA-A; comp strong everywhere
            "ref_score": ([0.4] * 6 + [0.6] * 24) + ([0.4] * 6 + [0.55] * 9 + [0.1] * 15),
            "comp_score": ([0.95] * 6 + [0.1] * 24) * 2,
        }
    )
    ttif_c = metric_patient_ttif(
        df["label"].to_numpy(), df["comp_score"].to_numpy(), df["patient_id"].to_numpy(), k=10
    )
    fr_c = metric_patient_fr(
        df["label"].to_numpy(), df["comp_score"].to_numpy(), df["patient_id"].to_numpy(), k=10
    )
    assert ttif_c == 0.6
    assert fr_c == 1.0

    sp = spearman_correlation_matrix(df, ["ref_score", "comp_score"])
    assert sp.loc["ref_score", "ref_score"] == 1.0
    assert -1.0 <= sp.loc["ref_score", "comp_score"] <= 1.0

    disc = analyze_discordance(df, "ref_score", "comp_score", min_slice_n=40, gap_threshold=0.05)
    assert disc["n_shared"] == 60
    assert any(h["slice"] == "HLA-C" for h in disc["v3_hypotheses"])


def test_v4_caliper_hard_negatives_and_stratified_oof_ece():
    from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives
    from tcell_approach.evaluation.head_to_head import evaluate_predictor_summary

    rng = np.random.default_rng(123)
    rows = []
    # Allele 1: matched pos & neg; Allele 2: 0 negatives (MUST be dropped when drop_unmatched_positives=True!)
    for i in range(60):
        rows.append({
            "peptide": f"AAAA{i:05d}KKKKKK",
            "canonical_allele": "HLA-DRB1*01:01",
            "source_organism": "virus_a",
            "cluster_id": f"C_pos_{i}",
            "label": 1,
            "rank_el": float(rng.uniform(0.1, 4.5)),
            "model_a": float(rng.uniform(0.55, 0.95)),
        })
    for i in range(180):
        rows.append({
            "peptide": f"BBBB{i:05d}LLLLLL",
            "canonical_allele": "HLA-DRB1*01:01",
            "source_organism": "virus_a",
            "cluster_id": f"C_neg_{i}",
            "label": 0,
            "rank_el": float(rng.uniform(0.1, 4.5)),
            "model_a": float(rng.uniform(0.05, 0.45)),
        })
    for i in range(15):
        rows.append({
            "peptide": f"CCCC{i:05d}MMMMMM",
            "canonical_allele": "HLA-DRB1*15:01",
            "source_organism": "virus_b",
            "cluster_id": f"C_unmatched_{i}",
            "label": 1,
            "rank_el": 0.5,
            "model_a": 0.9,
        })
    df = pd.DataFrame(rows)
    hn = sample_presentation_matched_hard_negatives(
        df, neg_per_pos=2, max_rank_el=5.0, caliper_log10_rank=0.25, drop_unmatched_positives=True, seed=42
    )
    assert "HLA-DRB1*15:01" not in set(hn["canonical_allele"])
    hn["neg_rank_el"] = -np.log10(np.maximum(1e-4, hn["rank_el"]))
    s_el = evaluate_predictor_summary(hn, "neg_rank_el")
    assert 0.44 <= s_el["pooled_auroc"] <= 0.56
    assert s_el["n_alleles_intra"] == 1
    assert s_el["n_neg_clusters"] >= 40
    assert s_el["ece_iso_oof"] is not None and s_el["ece_iso_oof"] < 0.20
