# diagnose_data_generator.py
# ═══════════════════════════════════════════════════════════════════════════════
# Reverse-engineer how fraud_label was assigned in the synthetic data.
# Run this BEFORE modifying any pipeline code.
# Output tells you exactly which raw columns the label was built from.
# ═══════════════════════════════════════════════════════════════════════════════

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

from config import BY_YEAR, TRAIN_YEARS, EPS


def run():
    print("=" * 70)
    print("DATA GENERATOR REVERSE-ENGINEERING")
    print("Finds which RAW columns actually determine fraud_label")
    print("=" * 70)

    # Load raw data — NOT engineered — to see original signal
    year = TRAIN_YEARS[0]
    p    = BY_YEAR / f"year_{year}.parquet"
    if not p.exists():
        print(f"[FAIL] {p} not found")
        return

    print(f"\nLoading raw year_{year}...")
    df = pd.read_parquet(p)
    print(f"Rows: {len(df):,}  |  Cols: {df.shape[1]}")
    print(f"Fraud rate: {df['fraud_label'].mean()*100:.2f}%")

    fraud = df[df["fraud_label"] == 1]
    clean = df[df["fraud_label"] == 0]

    # ── 1. AUC of every RAW column ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 1 — AUC of every RAW column against fraud_label")
    print("This tells you what the data generator used to assign labels.")
    print("=" * 70)

    leakage_cols = {"fraud_label", "fraud_type", "fraud_category",
                    "data_source", "person_id", "employer_id"}
    y            = df["fraud_label"].values
    records      = []

    for col in df.columns:
        if col in leakage_cols:
            continue

        # Encode categoricals
        s = df[col].copy()
        if s.dtype == object or str(s.dtype) == "category":
            le = LabelEncoder()
            s  = pd.Series(
                le.fit_transform(s.fillna("MISSING").astype(str)),
                index=s.index,
            )

        vals = s.fillna(s.median() if s.dtype != object else 0).values
        try:
            raw_auc = roc_auc_score(y, vals)
            auc     = max(raw_auc, 1 - raw_auc)
            direction = "+" if raw_auc >= 0.5 else "-"
        except Exception:
            auc, direction = 0.5, "?"

        fm = float(fraud[col].mean()) if col in fraud.columns and df[col].dtype != object else np.nan
        cm = float(clean[col].mean()) if col in clean.columns and df[col].dtype != object else np.nan

        records.append({
            "column":    col,
            "dtype":     str(df[col].dtype),
            "auc":       auc,
            "direction": direction,
            "null_pct":  df[col].isnull().mean() * 100,
            "fraud_mean":fm,
            "clean_mean":cm,
            "gap":       fm - cm if (fm is not None and cm is not None) else np.nan,
        })

    auc_df = (
        pd.DataFrame(records)
        .sort_values("auc", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n  ALL RAW COLUMNS by AUC (top 40):")
    print(f"  {'Column':<40} {'AUC':>6} {'Dir':>4} {'Null%':>6} "
          f"{'Fraud_mean':>12} {'Clean_mean':>12} {'Gap':>10}")
    print(f"  {'-'*92}")
    for _, row in auc_df.head(40).iterrows():
        print(
            f"  {row['column']:<40} {row['auc']:.4f} {row['direction']:>4} "
            f"{row['null_pct']:>5.1f}% "
            f"{row['fraud_mean']:>12.4f} {row['clean_mean']:>12.4f} "
            f"{row['gap']:>10.4f}"
        )

    # Strong signal columns (AUC > 0.55)
    strong = auc_df[auc_df["auc"] > 0.55]
    print(f"\n  Columns with AUC > 0.55: {len(strong)}")
    for _, row in strong.iterrows():
        print(f"    {row['column']:<40} AUC={row['auc']:.4f}  dir={row['direction']}")

    # ── 2. Decision tree to find exact label logic ────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 2 — Decision tree on raw columns")
    print("A shallow tree reveals the exact rules used to assign fraud_label.")
    print("=" * 70)

    # Use only columns with AUC > 0.55 for the tree
    strong_cols = strong["column"].tolist()
    if not strong_cols:
        print("  No strong columns found — tree cannot be built.")
    else:
        X = df[strong_cols].copy()
        for col in X.columns:
            if X[col].dtype == object or str(X[col].dtype) == "category":
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].fillna("MISSING").astype(str))
        X = X.fillna(X.median())

        tree = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=1000,
            random_state=42,
        )
        tree.fit(X, y)
        tree_acc = (tree.predict(X) == y).mean()

        print(f"\n  Tree accuracy on training data: {tree_acc*100:.2f}%")
        print(f"  (If > 85%, the tree has found the generation rules)")
        print(f"\n  Decision tree rules:")
        print(export_text(tree, feature_names=strong_cols))

    # ── 3. Conditional distributions of strong signals ────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 3 — Distribution of strong signals by fraud label")
    print("=" * 70)

    for col in strong["column"].tolist()[:10]:
        if df[col].dtype == object:
            continue
        s_fraud = df.loc[df["fraud_label"] == 1, col].dropna()
        s_clean = df.loc[df["fraud_label"] == 0, col].dropna()
        print(f"\n  {col}:")
        print(f"    Fraud: p10={s_fraud.quantile(.10):.3f}  p25={s_fraud.quantile(.25):.3f}  "
              f"p50={s_fraud.quantile(.50):.3f}  p75={s_fraud.quantile(.75):.3f}  "
              f"p90={s_fraud.quantile(.90):.3f}")
        print(f"    Clean: p10={s_clean.quantile(.10):.3f}  p25={s_clean.quantile(.25):.3f}  "
              f"p50={s_clean.quantile(.50):.3f}  p75={s_clean.quantile(.75):.3f}  "
              f"p90={s_clean.quantile(.90):.3f}")

    # ── 4. Check fraud_type / fraud_category if present ──────────────────────
    print("\n" + "=" * 70)
    print("SECTION 4 — fraud_type / fraud_category breakdown")
    print("These columns reveal WHAT KIND of fraud was simulated.")
    print("=" * 70)

    for col in ["fraud_type", "fraud_category"]:
        if col not in df.columns:
            print(f"  {col}: NOT PRESENT in raw data")
            continue
        print(f"\n  {col} value counts:")
        vc = df[col].value_counts(dropna=False).head(20)
        for val, cnt in vc.items():
            pct = cnt / len(df) * 100
            bar = "#" * int(pct * 2)
            print(f"    {str(val):<35} {cnt:>8,}  {pct:>5.1f}%  {bar}")

    # ── 5. Null pattern analysis ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 5 — Null pattern: do fraud rows have MORE nulls?")
    print("Some generators assign fraud by leaving certain fields blank.")
    print("=" * 70)

    fraud_null_rate = df[df["fraud_label"] == 1].isnull().mean().mean()
    clean_null_rate = df[df["fraud_label"] == 0].isnull().mean().mean()
    print(f"  Mean null rate — fraud rows : {fraud_null_rate*100:.2f}%")
    print(f"  Mean null rate — clean rows : {clean_null_rate*100:.2f}%")

    # Per-column null rate difference
    null_diff = (
        df[df["fraud_label"] == 1].isnull().mean() -
        df[df["fraud_label"] == 0].isnull().mean()
    ).sort_values(ascending=False)

    print(f"\n  Columns with largest null-rate difference (fraud vs clean):")
    print(f"  {'Column':<40} {'Fraud_null%':>12} {'Clean_null%':>12} {'Diff':>8}")
    print(f"  {'-'*74}")
    for col, diff in null_diff.head(20).items():
        fn = df[df["fraud_label"] == 1][col].isnull().mean() * 100
        cn = df[df["fraud_label"] == 0][col].isnull().mean() * 100
        marker = " <-- SIGNAL" if abs(diff) > 0.05 else ""
        print(f"  {col:<40} {fn:>11.2f}% {cn:>11.2f}% {diff*100:>7.2f}%{marker}")

    # ── 6. Correlation between strong raw signals ─────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 6 — Correlation between strong raw signals")
    print("Tells you if strong features are redundant with each other.")
    print("=" * 70)

    strong_numeric = [
        c for c in strong["column"].tolist()
        if df[c].dtype not in (object,) and str(df[c].dtype) != "category"
    ][:15]

    if strong_numeric:
        corr_mat = df[strong_numeric].corr().round(3)
        print(f"\n  Correlation matrix ({len(strong_numeric)} strong numeric columns):")
        print(f"  {'':<30}", end="")
        for c in strong_numeric:
            print(f"  {c[:8]:>8}", end="")
        print()
        for r in strong_numeric:
            print(f"  {r:<30}", end="")
            for c in strong_numeric:
                val = corr_mat.loc[r, c]
                marker = " **" if abs(val) > 0.8 and r != c else "   "
                print(f"  {val:>8.3f}", end="")
            print()

    # ── 7. Save outputs ───────────────────────────────────────────────────────
    auc_df.to_csv("raw_column_auc.csv", index=False)
    print(f"\n  Saved: raw_column_auc.csv")
    print(f"\n{'=' * 70}")
    print("GENERATOR DIAGNOSTIC COMPLETE")
    print()
    print("  KEY QUESTION: Is tree accuracy in Section 2 above 85%?")
    print("  If YES: the fraud rules are simple and deterministic.")
    print("          Build features that directly encode those rules.")
    print("  If NO:  fraud was assigned with noise/randomness.")
    print("          Focus feature engineering on the top AUC columns only.")


if __name__ == "__main__":
    run()