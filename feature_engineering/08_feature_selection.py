# 08_feature_selection.py
# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 9 — FEATURE SELECTION (signal-aware)
#
# Key changes in this version:
#   - SELECTION_ALWAYS_KEEP imported from config (protects confirmed-strong
#     features: irs_risk_score, bank_deposit_ratio_log, flag_irs_high, etc.)
#   - AUC threshold raised from 0.52 to 0.53 (144/240 were noise at 0.52)
#   - Inverted-direction features flagged but NOT auto-removed (tree models
#     handle inversion natively; manual decision to remove)
#   - Correlation filter uses dropped-set tracking (no zombie comparisons)
#   - Feature report includes direction and fraud/clean means
#   - ASCII only throughout (no Unicode block characters)
# ═══════════════════════════════════════════════════════════════════════════════

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import gc
import warnings
warnings.filterwarnings("ignore")

from config import (
    ENGINEERED_DIR, FINAL_DIR, YEARS, TRAIN_YEARS,
    ALWAYS_DROP, RANDOM_STATE, EPS,
    SELECTION_ALWAYS_KEEP,
)


def run():
    print("=" * 65)
    print("PHASE 9 -- FEATURE SELECTION (signal-aware)")
    print("=" * 65)

    # ── Load training sample ──────────────────────────────────────────────────
    print("\n  Loading training sample...")
    frames = []
    for year in TRAIN_YEARS:
        p = ENGINEERED_DIR / f"year_{year}_engineered.parquet"
        if not p.exists():
            print(f"  year_{year}: MISSING -- skipped")
            continue

        n_rows      = pq.read_metadata(p).num_rows
        sample_size = min(50_000, n_rows)
        df          = pd.read_parquet(p).sample(
            n=sample_size, random_state=RANDOM_STATE
        )
        frames.append(df)
        print(f"  year_{year}: sampled {sample_size:,} / {n_rows:,} rows")
        del df; gc.collect()

    if not frames:
        print("  [FAIL] No training data found")
        return

    train_sample = pd.concat(frames, ignore_index=True)
    del frames; gc.collect()
    print(f"\n  Sample: {len(train_sample):,} rows x {train_sample.shape[1]} cols")
    print(f"  Protected features: {len(SELECTION_ALWAYS_KEEP)}")

    # ── Step 1: Remove always-drop columns ────────────────────────────────────
    drop_1 = [c for c in ALWAYS_DROP if c in train_sample.columns]
    train_sample.drop(columns=drop_1, errors="ignore", inplace=True)
    print(f"\n  Step 1 -- Dropped leakage/identifier cols  : {len(drop_1)}")

    # ── Step 2: Drop non-numeric ──────────────────────────────────────────────
    non_numeric = train_sample.select_dtypes(exclude="number").columns.tolist()
    drop_str    = [c for c in non_numeric if c not in SELECTION_ALWAYS_KEEP]
    train_sample.drop(columns=drop_str, errors="ignore", inplace=True)
    print(f"  Step 2 -- Dropped non-numeric cols         : {len(drop_str)}")

    # ── Step 3: Near-zero variance ────────────────────────────────────────────
    numeric_cols = [c for c in train_sample.select_dtypes("number").columns
                    if c != "fraud_label"]
    low_var = [
        c for c in numeric_cols
        if train_sample[c].std() < 1e-6
        and c not in SELECTION_ALWAYS_KEEP
    ]
    train_sample.drop(columns=low_var, errors="ignore", inplace=True)
    print(f"  Step 3 -- Dropped near-zero variance       : {len(low_var)}")
    if low_var:
        print(f"           Examples: {low_var[:5]}")

    # ── Step 4: AUC filter with direction check ───────────────────────────────
    print("\n  Step 4 -- Computing per-feature AUC...")
    numeric_cols = [c for c in train_sample.select_dtypes("number").columns
                    if c != "fraud_label"]
    y_true       = train_sample["fraud_label"].values
    fraud_mask   = y_true == 1
    auc_records  = []

    for col in numeric_cols:
        vals = train_sample[col].fillna(0).values
        try:
            raw_auc   = roc_auc_score(y_true, vals)
            auc       = max(raw_auc, 1 - raw_auc)
            direction = "+" if raw_auc >= 0.5 else "-"
        except Exception:
            auc, direction = 0.50, "?"

        fraud_mean = float(train_sample.loc[fraud_mask,  col].mean())
        clean_mean = float(train_sample.loc[~fraud_mask, col].mean())

        auc_records.append({
            "feature":    col,
            "auc":        auc,
            "direction":  direction,
            "fraud_mean": fraud_mean,
            "clean_mean": clean_mean,
        })

    auc_df = pd.DataFrame(auc_records).sort_values("auc", ascending=False)

    # Report inverted features — informational only, not auto-removed
    inverted = auc_df[
        (auc_df["direction"] == "-") &
        (auc_df["auc"] > 0.53) &
        (~auc_df["feature"].isin(SELECTION_ALWAYS_KEEP))
    ]
    if len(inverted) > 0:
        print(f"\n  Inverted-direction features (AUC>0.53, higher=less fraud):")
        print(f"  [INFO] Kept -- tree models handle inversion natively.")
        for _, row in inverted.iterrows():
            print(f"    {row['feature']:<45} AUC={row['auc']:.4f}")

    # Remove weak features
    weak = auc_df[
        (auc_df["auc"] < 0.53) &
        (~auc_df["feature"].isin(SELECTION_ALWAYS_KEEP))
    ]["feature"].tolist()
    train_sample.drop(columns=weak, errors="ignore", inplace=True)
    print(f"\n  Removed weak features (AUC < 0.53)        : {len(weak)}")

    # ── Step 5: Correlation filter ────────────────────────────────────────────
    print("\n  Step 5 -- Removing highly correlated features (r > 0.95)...")
    remaining = [c for c in train_sample.select_dtypes("number").columns
                 if c != "fraud_label"]
    corr  = train_sample[remaining].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    # Track dropped set — prevents zombie comparisons where col A is kept
    # thinking col B beats it, but col B was already dropped.
    dropped = set()
    for col in upper.columns:
        if col in SELECTION_ALWAYS_KEEP or col in dropped:
            continue
        live_partners = [
            c for c in upper.index[upper[col] > 0.95].tolist()
            if c not in dropped
        ]
        if not live_partners:
            continue
        my_auc   = auc_df[auc_df["feature"] == col]["auc"].values
        my_auc   = float(my_auc[0]) if len(my_auc) else 0.5
        peer_max = auc_df[auc_df["feature"].isin(live_partners)]["auc"].max()
        if my_auc <= peer_max:
            dropped.add(col)

    train_sample.drop(columns=list(dropped), errors="ignore", inplace=True)
    print(f"  Removed correlated features               : {len(dropped)}")

    # ── Final feature list ────────────────────────────────────────────────────
    final_features = [
        c for c in train_sample.select_dtypes("number").columns
        if c != "fraud_label"
    ]
    print(f"\n  FINAL FEATURE COUNT: {len(final_features)}")

    # ── Save reports ──────────────────────────────────────────────────────────
    final_auc = (
        auc_df[auc_df["feature"].isin(final_features)]
        .sort_values("auc", ascending=False)
    )
    final_auc.to_csv(FINAL_DIR / "feature_report.csv", index=False)

    with open(FINAL_DIR / "selected_features.txt", "w") as f:
        for feat in final_features:
            f.write(feat + "\n")

    print(f"\n  Top 20 features by AUC:")
    print(f"  {'Feature':<45} {'AUC':>6} {'Dir':>4} "
          f"{'Fraud_mean':>12} {'Clean_mean':>12}")
    print(f"  {'-' * 83}")
    for _, row in final_auc.head(20).iterrows():
        bar = "#" * int((row["auc"] - 0.5) * 100)
        print(
            f"  {row['feature']:<45} {row['auc']:.4f} {row['direction']:>4} "
            f"{row['fraud_mean']:>12.4f} {row['clean_mean']:>12.4f}  {bar}"
        )

    # ── Apply to all year files ───────────────────────────────────────────────
    print(f"\n  Writing final files...")
    metadata_cols = ["fraud_label", "tax_year", "state", "taxpayer_type"]
    keep_cols     = list(dict.fromkeys(final_features + metadata_cols))

    for year in YEARS:
        p_in  = ENGINEERED_DIR / f"year_{year}_engineered.parquet"
        p_out = FINAL_DIR      / f"year_{year}_final.parquet"

        if not p_in.exists():
            print(f"  year_{year}: MISSING -- skipped")
            continue

        df        = pd.read_parquet(p_in)
        available = [c for c in keep_cols if c in df.columns]
        missing   = [c for c in keep_cols if c not in df.columns]

        for mc in missing:
            df[mc] = np.int8(0) if mc.startswith(
                ("state_", "tt_", "age_", "flag_", "has_")
            ) else np.float32(0.0)
            available.append(mc)

        df_final = df[available]
        df_final.to_parquet(p_out, index=False)
        size_mb  = p_out.stat().st_size / 1e6
        print(
            f"  year_{year}: {len(df_final):,} rows x "
            f"{df_final.shape[1]} cols -> {size_mb:.0f} MB"
        )
        del df, df_final; gc.collect()

    print(f"\n{'=' * 65}")
    print("PHASE 9 COMPLETE")
    print()
    print("  Confirmed strong features (diagnose_data_generator.py):")
    print("    irs_risk_score / irs_block_score_nl      AUC=0.730")
    print("    bank_deposit_ratio / _log                AUC=0.612")
    print("    composite_z_score / zscore_block         AUC=0.661")
    print("    network_risk_score                       AUC=0.610")
    print()
    print("  Run diagnose_separation.py to verify improvement.")


if __name__ == "__main__":
    run()