# diagnose_separation.py
# ═══════════════════════════════════════════════════════════════════════════════
# SEPARATION DIAGNOSTIC
# Tells you exactly which features separate fraud from clean,
# which are noise, and which are backwards.
# Run BEFORE modifying any pipeline code.
# ═══════════════════════════════════════════════════════════════════════════════

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

from config import ENGINEERED_DIR, TRAIN_YEARS, EPS


def run():
    print("=" * 70)
    print("SEPARATION DIAGNOSTIC")
    print("=" * 70)

    # Load one training year — fast, representative
    year  = TRAIN_YEARS[0]
    p     = ENGINEERED_DIR / f"year_{year}_engineered.parquet"
    if not p.exists():
        print(f"  [FAIL] {p} not found — run pipeline phases 1-7 first")
        return

    print(f"\n  Loading year_{year}...")
    df = pd.read_parquet(p)
    print(f"  Rows: {len(df):,}  |  Cols: {df.shape[1]}")
    print(f"  Fraud rate: {df['fraud_label'].mean()*100:.2f}%")

    fraud = df[df["fraud_label"] == 1]
    clean = df[df["fraud_label"] == 0]
    print(f"  Fraud rows: {len(fraud):,}  |  Clean rows: {len(clean):,}")

    # ── 1. Per-feature AUC and mean separation ────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 1 — Per-feature AUC (numeric features only)")
    print("  Sorted by AUC descending. AUC=1.0 is perfect, 0.5 is noise.")
    print("  Direction: + means higher value = more fraud (correct)")
    print("             - means higher value = less fraud (inverted)")
    print("=" * 70)

    numeric_cols = [
        c for c in df.select_dtypes("number").columns
        if c not in ("fraud_label", "tax_year")
    ]
    y = df["fraud_label"].values

    records = []
    for col in numeric_cols:
        vals = df[col].fillna(0).values
        try:
            raw_auc = roc_auc_score(y, vals)
            auc     = max(raw_auc, 1 - raw_auc)
            direction = "+" if raw_auc >= 0.5 else "-"
        except Exception:
            auc, direction = 0.5, "?"

        fraud_mean = float(fraud[col].mean()) if col in fraud.columns else np.nan
        clean_mean = float(clean[col].mean()) if col in clean.columns else np.nan
        gap        = fraud_mean - clean_mean

        records.append({
            "feature":    col,
            "auc":        auc,
            "direction":  direction,
            "fraud_mean": fraud_mean,
            "clean_mean": clean_mean,
            "mean_gap":   gap,
        })

    auc_df = (
        pd.DataFrame(records)
        .sort_values("auc", ascending=False)
        .reset_index(drop=True)
    )

    # Top 30
    print(f"\n  TOP 30 (best separators):")
    print(f"  {'Feature':<45} {'AUC':>6} {'Dir':>4} {'Fraud_mean':>12} {'Clean_mean':>12} {'Gap':>10}")
    print(f"  {'-'*91}")
    for _, row in auc_df.head(30).iterrows():
        print(
            f"  {row['feature']:<45} {row['auc']:.4f} {row['direction']:>4} "
            f"{row['fraud_mean']:>12.4f} {row['clean_mean']:>12.4f} "
            f"{row['mean_gap']:>10.4f}"
        )

    # Bottom 20 (noise / backwards)
    print(f"\n  BOTTOM 20 (weakest / backwards):")
    print(f"  {'Feature':<45} {'AUC':>6} {'Dir':>4} {'Fraud_mean':>12} {'Clean_mean':>12} {'Gap':>10}")
    print(f"  {'-'*91}")
    for _, row in auc_df.tail(20).iterrows():
        print(
            f"  {row['feature']:<45} {row['auc']:.4f} {row['direction']:>4} "
            f"{row['fraud_mean']:>12.4f} {row['clean_mean']:>12.4f} "
            f"{row['mean_gap']:>10.4f}"
        )

    # ── 2. Flag-specific analysis ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 2 — Flag analysis")
    print("  For binary flags: shows prevalence and lift over base rate")
    print("=" * 70)

    flag_cols   = [c for c in df.columns if c.startswith(("flag_", "has_"))]
    base_rate   = df["fraud_label"].mean()

    print(f"\n  Base fraud rate: {base_rate*100:.2f}%")
    print(f"\n  {'Flag':<42} {'All%':>6} {'Fraud%':>7} {'Clean%':>7} {'Lift':>6} {'AUC':>6} {'Status'}")
    print(f"  {'-'*85}")

    flag_records = []
    for col in sorted(flag_cols):
        all_rate   = df[col].mean()
        fraud_rate_col = fraud[col].mean()
        clean_rate_col = clean[col].mean()
        lift       = fraud_rate_col / (all_rate + EPS)

        try:
            raw_auc = roc_auc_score(y, df[col].fillna(0).values)
            auc     = max(raw_auc, 1 - raw_auc)
        except Exception:
            auc = 0.5

        # Classify
        if all_rate > 0.60:
            status = "[NOISE] fires too broadly"
        elif fraud_rate_col < clean_rate_col:
            status = "[BACKWARD] wrong direction"
        elif lift < 1.05:
            status = "[WEAK] minimal lift"
        elif lift > 1.5:
            status = "[GOOD]"
        else:
            status = "[OK]"

        print(
            f"  {col:<42} {all_rate*100:>5.1f}% "
            f"{fraud_rate_col*100:>6.1f}% "
            f"{clean_rate_col*100:>6.1f}% "
            f"{lift:>6.2f} {auc:>6.4f}  {status}"
        )

        flag_records.append({
            "flag":             col,
            "all_rate":         all_rate,
            "fraud_rate":       fraud_rate_col,
            "clean_rate":       clean_rate_col,
            "lift":             lift,
            "auc":              auc,
            "status":           status,
        })

    # ── 3. Raw signal column investigation ───────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 3 — Raw signal columns that SHOULD be strong predictors")
    print("  Checking the actual source columns the pipeline is built on.")
    print("=" * 70)

    signal_cols = [
        "lifestyle_income_ratio", "bank_deposit_ratio",
        "utility_income_ratio", "deduction_income_ratio",
        "effective_tax_rate", "irs_risk_score",
        "agi", "effective_rate_vs_zone",
        "gross_income_mismatch_ratio",
        "unexplained_wealth_ratio", "unexplained_wealth_index",
        "cash_t_method_gap_ratio",
    ]

    print(f"\n  {'Column':<40} {'AUC':>6} {'Dir':>4} {'Fraud_p50':>10} {'Clean_p50':>10} {'Fraud_p90':>10} {'Clean_p90':>10}")
    print(f"  {'-'*92}")

    for col in signal_cols:
        if col not in df.columns:
            print(f"  {col:<40} MISSING")
            continue

        vals = df[col].fillna(0).values
        try:
            raw_auc = roc_auc_score(y, vals)
            auc     = max(raw_auc, 1 - raw_auc)
            direction = "+" if raw_auc >= 0.5 else "-"
        except Exception:
            auc, direction = 0.5, "?"

        fp50 = float(fraud[col].quantile(0.50))
        cp50 = float(clean[col].quantile(0.50))
        fp90 = float(fraud[col].quantile(0.90))
        cp90 = float(clean[col].quantile(0.90))

        print(
            f"  {col:<40} {auc:.4f} {direction:>4} "
            f"{fp50:>10.4f} {cp50:>10.4f} "
            f"{fp90:>10.4f} {cp90:>10.4f}"
        )

    # ── 4. Distribution of the master score ───────────────────────────────────
    if "master_fraud_propensity" in df.columns:
        print("\n" + "=" * 70)
        print("SECTION 4 — master_fraud_propensity distribution")
        print("=" * 70)

        for label, subset in [("ALL", df), ("FRAUD", fraud), ("CLEAN", clean)]:
            s = subset["master_fraud_propensity"]
            print(
                f"  {label:<6}: min={s.min():.4f}  p10={s.quantile(0.10):.4f}  "
                f"p25={s.quantile(0.25):.4f}  median={s.median():.4f}  "
                f"p75={s.quantile(0.75):.4f}  p90={s.quantile(0.90):.4f}  "
                f"max={s.max():.4f}"
            )

        # Overlap analysis — what fraction of fraud scores > clean 75th pct?
        clean_p75 = clean["master_fraud_propensity"].quantile(0.75)
        fraud_above = (fraud["master_fraud_propensity"] > clean_p75).mean()
        print(f"\n  Fraction of fraud rows scoring above clean p75: {fraud_above*100:.1f}%")
        print(f"  (If this is close to 25%, the score is not separating at all)")

    # ── 5. Key diagnosis summary ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 5 — DIAGNOSIS SUMMARY")
    print("=" * 70)

    top5     = auc_df.head(5)["feature"].tolist()
    top5_auc = auc_df.head(5)["auc"].tolist()
    weak_n   = (auc_df["auc"] < 0.52).sum()
    back_n   = (auc_df["direction"] == "-").sum()
    noise_flags = [r["flag"] for r in flag_records if "NOISE" in r.get("status", "")]
    back_flags  = [r["flag"] for r in flag_records if "BACKWARD" in r.get("status", "")]

    print(f"\n  Best 5 features by AUC:")
    for f, a in zip(top5, top5_auc):
        print(f"    {f:<45} AUC={a:.4f}")

    print(f"\n  Features with AUC < 0.52 (noise): {weak_n} / {len(auc_df)}")
    print(f"  Features with inverted direction : {back_n} / {len(auc_df)}")

    if noise_flags:
        print(f"\n  Flags firing too broadly (>60% of rows):")
        for fl in noise_flags:
            print(f"    {fl}")

    if back_flags:
        print(f"\n  Flags firing BACKWARDS (more on clean than fraud):")
        for fl in back_flags:
            print(f"    {fl}")

    # Likely root cause
    print("\n  LIKELY ROOT CAUSES:")
    if any(a > 0.65 for a in top5_auc):
        print("  [A] At least one strong raw signal exists — composite")
        print("      score is diluting it by averaging with weak features.")
        print("      FIX: Increase weights on strong features, drop weak ones.")
    else:
        print("  [A] No single feature has AUC > 0.65 — the underlying")
        print("      signals in this synthetic dataset may be weak or the")
        print("      fraud label may not correlate strongly with the available columns.")

    if noise_flags:
        print("  [B] Broad flags (>60% prevalence) are dominating the composite.")
        print("      flag_unexplained_wealth at 82% is essentially constant.")
        print("      FIX: Raise threshold or replace with a ratio-based score.")

    if back_flags:
        print("  [C] Backwards flags are adding anti-signal to the composite.")
        print("      FIX: Invert or remove these flags.")

    print(f"\n  Save the full AUC table to: diagnose_auc.csv")
    auc_df.to_csv("diagnose_auc.csv", index=False)
    pd.DataFrame(flag_records).to_csv("diagnose_flags.csv", index=False)
    print("  Done.")


if __name__ == "__main__":
    run()