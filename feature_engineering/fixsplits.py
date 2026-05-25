import pandas as pd
from pathlib import Path

BASE = Path(r"D:\tax_evasion_synthetic_data\scripts_and_outputs\merged_splits")
FEATURED = BASE / "featured" / "final"

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]

# =========================================================
# STEP 1: Discover actual state values FROM the data
#         instead of hardcoding them
# =========================================================

print("\nDiscovering actual state values from files...\n")

all_states = set()

for year in YEARS:
    file_path = FEATURED / f"year_{year}_final.parquet"
    df_state  = pd.read_parquet(file_path, columns=["state"])
    
    found = set(df_state["state"].dropna().unique())
    all_states.update(found)
    
    print(f"  [{year}] states found: {sorted(found)}")

print(f"\nAll unique states across all years: {sorted(all_states)}")

# =========================================================
# STEP 2: Map whatever is in the data -> safe filename
#         Works regardless of spacing / casing / underscores
# =========================================================

def to_safe_filename(state_value: str) -> str:
    """Convert any state string to a safe filename."""
    return state_value.strip().lower().replace(" ", "_")

# =========================================================
# VALIDATION
# =========================================================

REQUIRED_COLUMNS = ["state"]
REQUIRED_STATES  = {
    "california", "florida", "illinois", "new_york", "texas"
}   # safe filename versions — for validation only

print("\n" + "="*60)
print("  PRE-FLIGHT VALIDATION")
print("="*60 + "\n")

validation_passed = True
issues            = []

for year in YEARS:
    file_path = FEATURED / f"year_{year}_final.parquet"

    # Check 1: File exists
    if not file_path.exists():
        issues.append(f"  ❌ [{year}] File not found: {file_path}")
        validation_passed = False
        continue

    # Check 2: Readable
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        issues.append(f"  ❌ [{year}] Corrupted/unreadable: {e}")
        validation_passed = False
        continue

    # Check 3: Not empty
    if df.empty:
        issues.append(f"  ❌ [{year}] File is empty")
        validation_passed = False
        continue

    # Check 4: Required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"  ❌ [{year}] Missing columns: {missing_cols}")
        validation_passed = False
        continue

    # Check 5: Nulls in state
    null_count = df["state"].isna().sum()
    if null_count > 0:
        issues.append(f"  ❌ [{year}] 'state' has {null_count:,} nulls")
        validation_passed = False

    # Check 6: Check all 5 expected states present
    #           Compare using safe filename version
    found_safe    = {to_safe_filename(s) for s in df["state"].dropna().unique()}
    missing_states = REQUIRED_STATES - found_safe
    unknown_states = found_safe - REQUIRED_STATES

    if missing_states:
        issues.append(
            f"  ❌ [{year}] Missing states (safe names): {missing_states}\n"
            f"             Actual values in file: {sorted(df['state'].unique())}"
        )
        validation_passed = False
    if unknown_states:
        issues.append(f"  ⚠️  [{year}] Unexpected states: {unknown_states}")

    print(f"  ✅ [{year}] OK — shape: {df.shape} | states: {sorted(df['state'].unique())}")

if issues:
    print("\n" + "="*60)
    print("  ISSUES FOUND")
    print("="*60)
    for issue in issues:
        print(issue)

if not validation_passed:
    print("\n❌ VALIDATION FAILED — Fix issues above before proceeding.")
    raise SystemExit(1)

print("\n✅ All files passed validation. Proceeding...\n")

# =========================================================
# LOAD
# =========================================================

print("="*60)
print("  LOADING FILES")
print("="*60 + "\n")

dfs = []

for year in YEARS:
    file_path = FEATURED / f"year_{year}_final.parquet"
    df        = pd.read_parquet(file_path)
    df["year"] = year   # inject year since it's not in the files
    dfs.append(df)
    print(f"  Loaded: {file_path.name} | shape: {df.shape}")

all_final = pd.concat(dfs, ignore_index=True)

# ── Normalize state to safe filename format ONCE ──────────────
# This makes splitting work regardless of source format
all_final["state_safe"] = all_final["state"].apply(to_safe_filename)

print(f"\n  Combined shape : {all_final.shape}")
print(f"  States (raw)   : {sorted(all_final['state'].unique())}")
print(f"  States (safe)  : {sorted(all_final['state_safe'].unique())}")
print(f"  Years          : {sorted(all_final['year'].unique())}")

# =========================================================
# HELPER
# =========================================================

def save_parquet(df: pd.DataFrame, path: Path, label: str) -> None:
    df.to_parquet(path, index=False)
    print(f"  ✅ {label:<45}  shape: {df.shape}")

# =========================================================
# SPLIT BY STATE
# =========================================================

STATE_FINAL = BASE / "featured" / "final_by_state"
STATE_FINAL.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("  SPLIT BY STATE")
print("="*60 + "\n")

# Use state_safe for filtering AND filename
for state_safe in sorted(all_final["state_safe"].unique()):

    state_df = all_final[all_final["state_safe"] == state_safe].drop(
        columns=["state_safe", "year"]  # clean up injected columns
    )

    out_path = STATE_FINAL / f"{state_safe}_final.parquet"
    save_parquet(state_df, out_path, label=state_safe)

# =========================================================
# SPLIT BY STATE × YEAR
# =========================================================

STATE_YEAR_FINAL = BASE / "featured" / "final_by_state_by_year"
STATE_YEAR_FINAL.mkdir(parents=True, exist_ok=True)

print("\n" + "="*60)
print("  SPLIT BY STATE × YEAR")
print("="*60 + "\n")

for state_safe in sorted(all_final["state_safe"].unique()):
    for year in YEARS:

        chunk = all_final[
            (all_final["state_safe"] == state_safe) &
            (all_final["year"]       == year)
        ].drop(columns=["state_safe", "year"])  # clean up injected columns

        if chunk.empty:
            print(f"  ⚠️  No data for {state_safe} / {year} — skipped")
            continue

        out_path = STATE_YEAR_FINAL / f"{state_safe}_{year}_final.parquet"
        save_parquet(chunk, out_path, label=f"{state_safe}_{year}")

# =========================================================
# SUMMARY
# =========================================================

total_state      = len(list(STATE_FINAL.glob("*.parquet")))
total_state_year = len(list(STATE_YEAR_FINAL.glob("*.parquet")))
n_states         = all_final["state_safe"].nunique()
expected         = n_states * len(YEARS)

print("\n" + "="*60)
print("  SUMMARY")
print("="*60)
print(f"\n  State files saved        : {total_state}  / {n_states}")
print(f"  State × Year files saved : {total_state_year} / {expected}")
print("\n✅ Done.\n")