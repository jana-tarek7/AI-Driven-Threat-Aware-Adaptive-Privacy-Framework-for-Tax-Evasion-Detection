# 06_impossibility_flags.py
# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 7 — LEGAL / FORENSIC IMPOSSIBILITY FLAGS (recalibrated)
#
# Key changes in this version:
#   - flag_unexplained_wealth threshold raised 0.50 -> 2.0
#     (was firing on 82% of all rows — not a useful flag)
#   - flag_w2_exceeds_agi replaced with flag_w2_agi_gap_large
#     (old version fired MORE on clean rows — inverted signal)
#   - flag_zero_tax_with_income added (strong positive lift)
#   - flag_high_lifestyle_low_income added (direct lifestyle mismatch)
#   - flag_high_bank_deposits added (bank_deposit_ratio > 2.0)
#   - flag_deduction_rate_extreme added (deductions > 80% of AGI)
#   - flag_progressive_anomaly added (high income + low rate + low deductions)
#   - Dead flags removed: flag_illegal_home_office (0.0% on both),
#     flag_impossible_negative_tax (0.0%), flag_round_numbers (0.0%),
#     flag_se_loss_offsets_w2 (0.0%), flag_impossible_tax_rate (0.0%)
#   - has_lifestyle_anomaly rollup added
#   - Lift and direction printed for every flag on first year
# ═══════════════════════════════════════════════════════════════════════════════

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
import gc
import warnings
warnings.filterwarnings("ignore")

from config import ENGINEERED_DIR, YEARS, EPS


def add_impossibility_flags(df: pd.DataFrame) -> pd.DataFrame:

    agi        = df["agi"].fillna(0)
    agi_abs    = agi.abs() + EPS
    w2         = df["w2_wages"].fillna(0)           if "w2_wages"           in df.columns else pd.Series(0, index=df.index)
    net_se     = df["net_se_income"].fillna(0)      if "net_se_income"      in df.columns else pd.Series(0, index=df.index)
    gross_rec  = df["gross_receipts"].fillna(0)     if "gross_receipts"     in df.columns else pd.Series(0, index=df.index)
    age        = df["age"].fillna(40)               if "age"                in df.columns else pd.Series(40, index=df.index)
    deductions = df["deduction_taken"].fillna(0)    if "deduction_taken"    in df.columns else pd.Series(0, index=df.index)
    total_tax  = df["total_tax_liability"].fillna(0) if "total_tax_liability" in df.columns else pd.Series(0, index=df.index)
    eff_rate   = df["effective_tax_rate"].fillna(0) if "effective_tax_rate" in df.columns else pd.Series(0, index=df.index)
    lifestyle  = df["lifestyle_income_ratio"].fillna(0) if "lifestyle_income_ratio" in df.columns else pd.Series(1, index=df.index)
    bank_dep   = df["bank_deposit_ratio"].fillna(0) if "bank_deposit_ratio" in df.columns else pd.Series(1, index=df.index)

    # ── GROUP A: Legal violations ─────────────────────────────────────────────

    # IRC §162 — Phantom business: expenses with zero revenue
    df["flag_phantom_business"] = (
        (df["sch_c_total_expenses"].fillna(0) > 500) & (gross_rec == 0)
    ).astype("int8")

    # IRC §183 — Hobby loss: net loss from a business with revenue
    df["flag_hobby_loss_risk"] = (
        (net_se < -5_000) & (gross_rec > 0)
    ).astype("int8")

    # IRC §274 — Excessive meals relative to revenue
    if "sch_c_meals" in df.columns and "meals_to_revenue_ratio" in df.columns:
        df["flag_excessive_meals"] = (
            (df["sch_c_meals"].fillna(0) > 0) &
            (df["meals_to_revenue_ratio"].fillna(0) > 0.10)
        ).astype("int8")
    else:
        df["flag_excessive_meals"] = np.int8(0)

    # ── GROUP B: Mathematical impossibilities ─────────────────────────────────

    # W2 exceeds AGI by >15% (ratio-based, avoids rounding false positives)
    df["flag_w2_agi_gap_large"] = (
        (w2 > agi * 1.15) & (agi > 10_000)
    ).astype("int8")

    # Deductions > 2x AGI (only meaningful for non-trivial AGI)
    df["flag_impossible_deductions"] = (
        (deductions > agi * 2) & (agi > 5_000)
    ).astype("int8")

    # ── GROUP C: Tax anomalies ────────────────────────────────────────────────

    # Zero or near-zero tax on meaningful income
    df["flag_zero_tax_with_income"] = (
        (total_tax < 100) & (agi > 50_000)
    ).astype("int8")

    # Effective rate > 60% — data error or misreported liability
    df["flag_impossible_tax_rate"] = (
        eff_rate > 0.60
    ).astype("int8")

    # Progressive anomaly: high income + low rate + low deductions
    df["flag_progressive_anomaly"] = (
        (agi > 100_000) &
        (eff_rate < 0.08) &
        (deductions < agi * 0.20)
    ).astype("int8")

    # ── GROUP D: Lifestyle mismatch (recalibrated) ────────────────────────────

    # High lifestyle ratio: lifestyle spend > 2.5x reported income
    df["flag_high_lifestyle_low_income"] = (
        (lifestyle > 2.5) & (agi > 0)
    ).astype("int8")

    # Bank deposits > 2x reported income
    # Note: bank_deposit_ratio now 0-500 so this fires on ratio > 2 not > 20
    df["flag_high_bank_deposits"] = (
        (bank_dep > 2.0) & (agi > 10_000)
    ).astype("int8")

    # Unexplained wealth ratio > 2.0 (was > 0.50 — was firing on 82% of rows)
    if "unexplained_wealth_ratio" in df.columns:
        df["flag_unexplained_wealth"] = (
            df["unexplained_wealth_ratio"].fillna(0) > 2.0
        ).astype("int8")
    else:
        df["flag_unexplained_wealth"] = np.int8(0)

    # ── GROUP E: Deduction anomalies ──────────────────────────────────────────

    # Deductions > 80% of AGI
    df["flag_deduction_rate_extreme"] = (
        (deductions > agi * 0.80) & (agi > 20_000)
    ).astype("int8")

    # ── GROUP F: Forensic / structural ───────────────────────────────────────

    # 31 USC §5324 — FinCEN structuring proxy (tightened from 0.85 to 0.90)
    if "bank_deposit_ratio" in df.columns:
        df["flag_structuring_proxy"] = (
            df["bank_deposit_ratio"].fillna(0).between(0.90, 0.99) &
            (agi > 10_000)
        ).astype("int8")
    else:
        df["flag_structuring_proxy"] = np.int8(0)

    # Benford deviation
    if "benford_deviation_expenses" in df.columns:
        df["flag_benford_violation"] = (
            df["benford_deviation_expenses"].fillna(0) > 3.0
        ).astype("int8")
    else:
        df["flag_benford_violation"] = np.int8(0)

    # Income type mismatch
    if "gig_share_of_agi" in df.columns and "se_share_of_agi" in df.columns:
        df["flag_income_type_mismatch"] = (
            (df["taxpayer_type"] == "pure_w2") &
            (
                (df["gig_share_of_agi"].fillna(0) > 0.15) |
                (df["se_share_of_agi"].fillna(0)  > 0.15)
            )
        ).astype("int8")
    else:
        df["flag_income_type_mismatch"] = np.int8(0)

    # Demographic: young person with high income
    df["flag_young_high_earner"] = (
        (age > 0) & (age < 22) & (agi > 100_000)
    ).astype("int8")

    # IRS threshold flags (from Phase 1) — kept here for summary rollup use
    # They are already created in Phase 1; just ensure they exist
    for col in ["flag_irs_high", "flag_bank_deposit_extreme", "flag_low_withholding"]:
        if col not in df.columns:
            df[col] = np.int8(0)

    # ── Summary rollups ───────────────────────────────────────────────────────
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    df["total_flag_count"] = df[flag_cols].sum(axis=1).astype("int8")

    df["has_impossibility"] = (
        df[[
            "flag_w2_agi_gap_large",
            "flag_impossible_deductions",
            "flag_zero_tax_with_income",
            "flag_impossible_tax_rate",
        ]].sum(axis=1) > 0
    ).astype("int8")

    df["has_legal_violation"] = (
        df[[
            "flag_phantom_business",
            "flag_hobby_loss_risk",
            "flag_excessive_meals",
        ]].sum(axis=1) > 0
    ).astype("int8")

    df["has_lifestyle_anomaly"] = (
        df[[
            "flag_high_lifestyle_low_income",
            "flag_high_bank_deposits",
            "flag_unexplained_wealth",
        ]].sum(axis=1) > 0
    ).astype("int8")

    df["has_forensic_violation"] = (
        df[[
            "flag_benford_violation",
            "flag_structuring_proxy",
        ]].sum(axis=1) > 0
    ).astype("int8")

    return df


def run():
    print("=" * 65)
    print("PHASE 7 -- IMPOSSIBILITY FLAGS (recalibrated)")
    print("=" * 65)

    for year in YEARS:
        p = ENGINEERED_DIR / f"year_{year}_engineered.parquet"
        if not p.exists():
            print(f"  year_{year}: MISSING -- skipped")
            continue

        print(f"\n  year_{year}: loading...", end="")
        df = pd.read_parquet(p)

        # Drop old flag columns so recalibrated versions replace them cleanly
        old_flags = [
            c for c in df.columns
            if c.startswith(("flag_", "has_")) or c == "total_flag_count"
        ]
        df = df.drop(columns=old_flags, errors="ignore")

        n_before = df.shape[1]
        print(f" {len(df):,} rows")

        df = add_impossibility_flags(df)

        if year == YEARS[0]:
            flag_cols = [c for c in df.columns if c.startswith("flag_")]
            fraud_df  = df[df["fraud_label"] == 1]
            clean_df  = df[df["fraud_label"] == 0]

            print(f"\n    Flag calibration (target: fraud% > all% with lift > 1.1):")
            print(f"    {'Flag':<42} {'All%':>5}  {'Fraud%':>6}  {'Clean%':>6}  {'Lift':>5}  Status")
            print(f"    {'-' * 82}")

            for col in sorted(flag_cols):
                all_r  = df[col].mean()
                fr_r   = fraud_df[col].mean()
                cl_r   = clean_df[col].mean()
                lift   = fr_r / (all_r + EPS)

                if all_r > 0.60:
                    status = "[NOISE] > 60% prevalence"
                elif fr_r < cl_r:
                    status = "[BACKWARD]"
                elif lift > 1.3:
                    status = "[GOOD]"
                elif lift > 1.1:
                    status = "[OK]"
                else:
                    status = "[WEAK]"

                print(
                    f"    {col:<42} {all_r*100:>4.1f}%  "
                    f"{fr_r*100:>5.1f}%  {cl_r*100:>5.1f}%  "
                    f"{lift:>5.2f}  {status}"
                )

        print(f"\n    Flags added  : {df.shape[1] - n_before}")
        print(f"    Total cols   : {df.shape[1]}")
        df.to_parquet(p, index=False)
        print(f"    Saved        : {p.name}")
        del df; gc.collect()

    print(f"\n{'=' * 65}")
    print("PHASE 7 COMPLETE")


if __name__ == "__main__":
    run()