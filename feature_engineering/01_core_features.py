# 01_core_features.py
# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — CORE FEATURE ENGINEERING
#
# Key changes in this version:
#   - add_block1_lifestyle: bank_deposit features use log-normalized values
#     bank_deposit_ratio now 0-500, raw gap values are now much larger,
#     log version used for lifestyle_deposit_combined to stay on same scale
#   - add_block2_tax_burden: withholding signal added (low_withholding_indicator)
#   - income_band NaN -> "UNKNOWN" (prevents string "nan" in groupby keys)
#   - Shannon entropy uses exact masked computation (no EPS denominator bias)
# ═══════════════════════════════════════════════════════════════════════════════

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
import gc
import warnings
warnings.filterwarnings("ignore")

from config import (
    CLEAN_DIR, ENGINEERED_DIR, YEARS,
    INCOME_SOURCE_COLS, SCH_C_COLS,
    INCOME_BANDS, INCOME_BAND_LABELS, EPS,
)


def compute_vectorized_entropy(df: pd.DataFrame, columns: list) -> np.ndarray:
    """
    Fully vectorized Shannon entropy over a subset of DataFrame columns.
    Exact masked computation — no additive EPS in denominator or log.
    Rows with all-zero values return entropy 0 (minimum diversity).
    """
    present  = [c for c in columns if c in df.columns]
    if not present:
        return np.zeros(len(df), dtype=np.float32)

    matrix   = np.maximum(df[present].fillna(0.0).values, 0.0)
    row_sums = matrix.sum(axis=1)
    nz_mask  = row_sums > 0
    entropy  = np.zeros(len(df), dtype=np.float64)

    if nz_mask.any():
        m_nz      = matrix[nz_mask]
        s_nz      = row_sums[nz_mask, np.newaxis]
        probs     = m_nz / s_nz
        log_probs = np.where(
            probs > 0,
            np.log2(np.where(probs > 0, probs, 1.0)),
            0.0,
        )
        entropy[nz_mask] = -(probs * log_probs).sum(axis=1)

    return entropy.astype(np.float32)


def add_block1_lifestyle(df: pd.DataFrame) -> pd.DataFrame:
    """Block 1: Lifestyle vs income mismatch signals."""

    # bank_deposit_ratio now ranges 0-500.
    # Use log version for scale-compatible derived features.
    bdr     = df["bank_deposit_ratio"].fillna(0)
    bdr_log = (
        df["bank_deposit_ratio_log"].fillna(0)
        if "bank_deposit_ratio_log" in df.columns
        else pd.Series(np.log1p(np.maximum(bdr, 0)), index=df.index)
    )

    df["absolute_lifestyle_gap"] = (
        (df["lifestyle_income_ratio"].fillna(0) * df["agi"]) - df["agi"]
    ).clip(-1_000_000, 5_000_000).astype("float32")

    # bank_deposit_gap uses the clipped bdr (0-500)
    df["bank_deposit_gap"] = (
        (bdr * df["agi"]) - df["agi"]
    ).clip(-1_000_000, 25_000_000).astype("float32")

    df["bank_deposit_gap_ratio"] = (
        df["bank_deposit_gap"] / (df["agi"].abs() + EPS)
    ).clip(-5, 500).astype("float32")

    # Log-scale gap ratio — more stable than raw ratio for composites
    df["bank_deposit_gap_ratio_log"] = (
        np.log1p(np.maximum(df["bank_deposit_gap_ratio"], 0))
    ).astype("float32")

    df["absolute_lifestyle_spend"] = (
        df["lifestyle_income_ratio"].fillna(0) * df["agi"]
    ).clip(0, 10_000_000).astype("float32")

    df["unexplained_cash_proxy"] = (
        df["bank_deposit_gap"] - df["deduction_taken"].fillna(0)
    ).clip(-1_000_000, 25_000_000).astype("float32")

    # lifestyle_deposit_combined uses log bdr to keep both terms on same scale
    df["lifestyle_deposit_combined"] = (
        df["lifestyle_income_ratio"].fillna(0) + bdr_log
    ).clip(0, 30).astype("float32")

    # income_band: NaN -> "UNKNOWN" prevents string "nan" in groupby keys
    df["income_band"] = (
        pd.cut(
            df["agi"],
            bins=INCOME_BANDS,
            labels=INCOME_BAND_LABELS,
            right=False,
        )
        .cat.add_categories(["UNKNOWN"])
        .fillna("UNKNOWN")
        .astype(str)
    )

    return df


def add_block2_tax_burden(df: pd.DataFrame) -> pd.DataFrame:
    """Block 2: Tax burden signals."""

    df["tax_rate_gap"] = (
        df["expected_tax_rate"] - df["effective_tax_rate"].fillna(0)
    ).clip(-0.5, 0.5).astype("float32")

    df["tax_rate_gap_ratio"] = (
        df["tax_rate_gap"] / (df["expected_tax_rate"].abs() + EPS)
    ).clip(-2, 2).astype("float32")

    df["underpayment_proxy"] = (
        df["tax_rate_gap"] * df["agi"]
    ).clip(-500_000, 1_000_000).astype("float32")

    df["bracket_rate_ratio"] = (
        df["effective_tax_rate"].fillna(0) /
        (df["expected_tax_rate"] + EPS)
    ).clip(0, 2).astype("float32")

    computed_rate = (
        df["total_tax_liability"].fillna(0) / (df["agi"].abs() + EPS)
    ).clip(0, 1)
    df["effective_rate_consistency_error"] = (
        (df["effective_tax_rate"].fillna(0) - computed_rate).abs()
    ).clip(0, 1).astype("float32")

    # Withholding signal: diagnostic AUC=0.552 INVERTED.
    # Lower withholding relative to income = higher fraud risk.
    # Use pre-computed withholding_rate from Phase 1 if available.
    if "withholding_rate" in df.columns:
        df["low_withholding_indicator"] = (
            1.0 - df["withholding_rate"].fillna(0).clip(0, 1)
        ).astype("float32")
    elif "federal_withheld" in df.columns:
        fw_log = np.log1p(np.maximum(df["federal_withheld"].fillna(0), 0))
        df["low_withholding_indicator"] = (
            1.0 - (fw_log / 12.0).clip(0, 1)
        ).astype("float32")
    else:
        df["low_withholding_indicator"] = np.float32(0.5)

    # Progressive anomaly: all three conditions required
    if "deduction_taken" in df.columns:
        df["progressive_anomaly"] = (
            (df["agi"] > 100_000) &
            (df["effective_tax_rate"].fillna(0) < 0.08) &
            (df["deduction_taken"].fillna(0) < df["agi"] * 0.20)
        ).astype("int8")
    else:
        df["progressive_anomaly"] = (
            (df["agi"] > 100_000) &
            (df["effective_tax_rate"].fillna(0) < 0.08)
        ).astype("int8")

    return df


def add_block3_deductions(df: pd.DataFrame) -> pd.DataFrame:
    """Block 3: Deduction signals."""

    df["deduction_per_1k_agi"] = (
        df["deduction_taken"].fillna(0) /
        (df["agi"].abs() + EPS) * 1000
    ).clip(0, 2000).astype("float32")

    df["net_deduction_rate"] = (
        df["deduction_taken"].fillna(0) /
        (df["agi"].abs() + EPS)
    ).clip(0, 5).astype("float32")

    sch_c_present = [c for c in SCH_C_COLS if c in df.columns]
    df["sch_c_total_expenses"] = (
        df[sch_c_present].fillna(0).sum(axis=1)
    ).astype("float32")

    df["sch_c_to_revenue_ratio"] = (
        df["sch_c_total_expenses"] /
        (df["gross_receipts"].fillna(0) + EPS)
    ).clip(0, 10).astype("float32")

    if "sch_c_meals" in df.columns:
        df["meals_to_revenue_ratio"] = (
            df["sch_c_meals"].fillna(0) /
            (df["gross_receipts"].fillna(0) + EPS)
        ).clip(0, 5).astype("float32")

    if "sch_c_car_truck" in df.columns:
        df["car_to_revenue_ratio"] = (
            df["sch_c_car_truck"].fillna(0) /
            (df["gross_receipts"].fillna(0) + EPS)
        ).clip(0, 5).astype("float32")

    if "sch_c_home_office" in df.columns:
        df["home_office_w2_flag"] = (
            (df["sch_c_home_office"].fillna(0) > 0) &
            (df["w2_wages"].fillna(0) > 0) &
            (df["net_se_income"].fillna(0) == 0)
        ).astype("int8")

    df["phantom_business_flag"] = (
        (df["sch_c_total_expenses"] > 500) &
        (df["gross_receipts"].fillna(0) == 0)
    ).astype("int8")

    df["se_perpetual_loss"] = (
        df["net_se_income"].fillna(0) < -1000
    ).astype("int8")

    if len(sch_c_present) > 1:
        df["expense_concentration"] = (
            df[sch_c_present].fillna(0).max(axis=1) /
            (df["sch_c_total_expenses"] + EPS)
        ).clip(0, 1).astype("float32")
    else:
        df["expense_concentration"] = np.float32(1.0)

    df["expense_entropy"] = compute_vectorized_entropy(df, sch_c_present)

    return df


def add_block4_income_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Block 4: Income source signals."""

    agi_abs = df["agi"].abs() + EPS

    df["w2_share_of_agi"]         = (df["w2_wages"].fillna(0)         / agi_abs).clip(0,    1).astype("float32")
    df["se_share_of_agi"]         = (df["net_se_income"].fillna(0)    / agi_abs).clip(-0.5, 1).astype("float32")
    df["gig_share_of_agi"]        = (df["gig_net"].fillna(0)          / agi_abs).clip(0,    1).astype("float32")
    df["rental_share_of_agi"]     = (df["rental_net"].fillna(0)       / agi_abs).clip(-0.5, 1).astype("float32")
    df["investment_share_of_agi"] = (
        (df["dividends"].fillna(0) +
         df["capital_gains_lt"].fillna(0) +
         df["interest_income"].fillna(0)) / agi_abs
    ).clip(0, 1).astype("float32")

    income_cols_present = [c for c in INCOME_SOURCE_COLS if c in df.columns]
    df["income_stream_count"] = (
        df[income_cols_present].fillna(0).gt(0).sum(axis=1)
    ).astype("int8")

    df["income_entropy"] = compute_vectorized_entropy(df, income_cols_present)

    df["income_concentration"] = (
        df[income_cols_present].fillna(0).max(axis=1) / agi_abs
    ).clip(0, 1).astype("float32")

    df["has_cash_business"] = (
        df["gross_receipts"].fillna(0) > 0
    ).astype("int8")

    df["cash_business_dominance"] = (
        df["gross_receipts"].fillna(0) / agi_abs
    ).clip(0, 5).astype("float32")

    df["se_loss_offsetting_w2"] = (
        (df["net_se_income"].fillna(0) < -1000) &
        (df["w2_wages"].fillna(0) > 0)
    ).astype("int8")

    df["income_type_mismatch"] = (
        (df["taxpayer_type"] == "pure_w2") &
        (
            (df["gig_share_of_agi"] > 0.10) |
            (df["se_share_of_agi"]  > 0.10)
        )
    ).astype("int8")

    return df


def add_block5_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Block 5: Internal consistency signals."""

    df["impossible_w2_exceeds_agi"] = (
        df["w2_wages"].fillna(0) > df["agi"] + 100
    ).astype("int8")

    df["deduction_exceeds_agi"] = (
        df["deduction_taken"].fillna(0) > df["agi"] + 100
    ).astype("int8")

    df["impossible_negative_tax_high_income"] = (
        (df["total_tax_liability"].fillna(0) < 0) &
        (df["agi"] > 100_000)
    ).astype("int8")

    df["impossible_rate_above_one"] = (
        df["effective_tax_rate"].fillna(0) > 1.0
    ).astype("int8")

    if "taxable_income" in df.columns:
        expected_taxable = df["agi"] - df["deduction_taken"].fillna(0)
        df["taxable_income_error"] = (
            (df["taxable_income"] - expected_taxable).abs()
        ).clip(0, 1_000_000).astype("float32")
        df["taxable_income_error_ratio"] = (
            df["taxable_income_error"] / (df["agi"].abs() + EPS)
        ).clip(0, 5).astype("float32")

        reconstructed_tax = (
            df["taxable_income"].fillna(0) * df["effective_tax_rate"].fillna(0)
        )
        df["tax_liability_error"] = (
            (df["total_tax_liability"].fillna(0) - reconstructed_tax).abs()
        ).clip(0, 500_000).astype("float32")

    df["expense_without_revenue_amount"] = (
        df["sch_c_total_expenses"] *
        (df["gross_receipts"].fillna(0) == 0).astype(int)
    ).clip(0, 1_000_000).astype("float32")

    df["business_profit_margin"] = np.where(
        df["gross_receipts"].fillna(0) > 0,
        (
            (df["gross_receipts"].fillna(0) - df["sch_c_total_expenses"]) /
            (df["gross_receipts"].fillna(0) + EPS)
        ).clip(-2, 1),
        np.nan,
    ).astype("float32")

    df["negative_margin_flag"] = (
        df["business_profit_margin"].fillna(0) < -0.1
    ).astype("int8")

    return df


def add_temporal_context(df: pd.DataFrame) -> pd.DataFrame:
    """Temporal and demographic context features."""

    df["years_since_base"] = (df["tax_year"] - 2019).astype("int8")
    df["is_covid_year"]    = df["tax_year"].isin([2020, 2021]).astype("int8")
    df["is_recent_year"]   = df["tax_year"].isin([2024, 2025]).astype("int8")

    df["age_group"] = pd.cut(
        df["age"].fillna(45),
        bins=[0, 25, 35, 50, 65, 200],
        labels=["under_25", "25_35", "35_50", "50_65", "over_65"],
    ).astype(str)

    df["is_near_retirement"]     = df["age"].fillna(0).between(60, 70).astype("int8")
    df["is_young_high_earner"]   = ((df["age"].fillna(0) < 30) & (df["agi"] > 150_000)).astype("int8")
    df["retired_high_se_income"] = ((df["age"].fillna(0) > 65) & (df["net_se_income"].fillna(0) > 50_000)).astype("int8")

    return df


def run():
    print("=" * 65)
    print("PHASE 2 -- CORE FEATURE ENGINEERING (Blocks 1-5)")
    print("=" * 65)

    for year in YEARS:
        p_in  = CLEAN_DIR      / f"year_{year}_clean.parquet"
        p_out = ENGINEERED_DIR / f"year_{year}_engineered.parquet"

        if not p_in.exists():
            print(f"  year_{year}: clean file MISSING -- skipped")
            continue

        print(f"\n  year_{year}: loading...", end="")
        df       = pd.read_parquet(p_in)
        n_before = df.shape[1]
        print(f" {len(df):,} rows x {n_before} cols")

        df = add_block1_lifestyle(df);      print(f"    Block 1 [OK] lifestyle")
        df = add_block2_tax_burden(df);     print(f"    Block 2 [OK] tax burden")
        df = add_block3_deductions(df);     print(f"    Block 3 [OK] deductions")
        df = add_block4_income_sources(df); print(f"    Block 4 [OK] income sources")
        df = add_block5_consistency(df);    print(f"    Block 5 [OK] consistency")
        df = add_temporal_context(df);      print(f"    Block 6 [OK] temporal context")

        print(f"    New features : {df.shape[1] - n_before}")
        print(f"    Total cols   : {df.shape[1]}")

        df.to_parquet(p_out, index=False)
        print(f"    Saved -> {p_out.name}")
        del df; gc.collect()

    print(f"\n{'=' * 65}")
    print(f"PHASE 2 COMPLETE -- Output: {ENGINEERED_DIR}")


if __name__ == "__main__":
    run()