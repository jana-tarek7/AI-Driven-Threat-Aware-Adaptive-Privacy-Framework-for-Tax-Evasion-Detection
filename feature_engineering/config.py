# config.py
# ═══════════════════════════════════════════════════════════════════════════════
# SHARED CONFIGURATION
#
# Key changes in this version:
#   - bank_deposit_ratio clip raised 20 -> 500 (fraud mean=443, clean=61)
#   - FIXED_NORM_BOUNDS updated for bank_deposit and cash_t features
#   - Z_SCORE_WEIGHTS rebalanced: irs_risk_score 0.20->0.40, bank 0.20->0.25
#   - RAW_SIGNAL_COLS defined (features created before clipping in Phase 1)
#   - SELECTION_ALWAYS_KEEP defined (protects confirmed-strong features)
#   - federal_withheld added to SIGNAL_COLS
#   - VALID_INCOME_BANDS added for fixed-vocabulary encoding
#   - BENFORD_EXPECTED assertions added
# ═══════════════════════════════════════════════════════════════════════════════

from pathlib import Path
import numpy as np

# ── Root paths ────────────────────────────────────────────────────────────────
DATA_ROOT = Path(r"D:\tax_evasion_synthetic_data\scripts_and_outputs\merged_splits")
FE_ROOT   = DATA_ROOT / "featured"

# ── Input folders ─────────────────────────────────────────────────────────────
BY_YEAR       = DATA_ROOT / "split_by_year"
BY_STATE      = DATA_ROOT / "split_by_state"
BY_STATE_YEAR = DATA_ROOT / "split_by_state_by_year"

# ── Output folders ────────────────────────────────────────────────────────────
CLEAN_DIR      = FE_ROOT / "clean"
ENGINEERED_DIR = FE_ROOT / "engineered"
PEER_DIR       = FE_ROOT / "peer_stats"
FINAL_DIR      = FE_ROOT / "final"

for folder in [FE_ROOT, CLEAN_DIR, ENGINEERED_DIR, PEER_DIR, FINAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ── Dataset constants ─────────────────────────────────────────────────────────
STATES      = ["California", "Florida", "Texas", "New York", "Illinois"]
YEARS       = list(range(2019, 2026))
TRAIN_YEARS = [2019, 2020, 2021, 2022, 2023]
TEST_YEARS  = [2024, 2025]

# ── Fixed categorical vocabularies ───────────────────────────────────────────
# Never use pd.get_dummies() — these vocabularies ensure identical schema
# across all years and at inference time.
VALID_STATES = ["California", "Florida", "Texas", "New York", "Illinois"]
VALID_TAXPAYER_TYPES = [
    "pure_w2", "business_owner", "gig_only", "investor",
    "multi_biz_owner", "pure_se", "retired", "w2_with_side_biz",
]
VALID_AGE_GROUPS = ["under_25", "25_35", "35_50", "50_65", "over_65"]
VALID_INCOME_BANDS = [
    "under_25k", "25k_50k",   "50k_75k",   "75k_100k",
    "100k_150k", "150k_250k", "250k_500k", "500k_1M", "over_1M", "UNKNOWN",
]

# ── Income bands ──────────────────────────────────────────────────────────────
INCOME_BANDS = [
    0, 25_000, 50_000, 75_000, 100_000,
    150_000, 250_000, 500_000, 1_000_000, float("inf"),
]
INCOME_BAND_LABELS = [
    "under_25k", "25k_50k",   "50k_75k",  "75k_100k",
    "100k_150k", "150k_250k", "250k_500k","500k_1M", "over_1M",
]

# ── Tax brackets (cumulative absolute thresholds) ─────────────────────────────
# Each (thresh, rate): income between prev_thresh and thresh is taxed at rate.
# Final entry uses float("inf") as sentinel — handled explicitly in
# compute_expected_tax_rate to avoid inf - inf = nan.
TAX_BRACKETS = [
    (10_000,       0.10),
    (40_000,       0.12),
    (85_000,       0.22),
    (165_000,      0.24),
    (215_000,      0.32),
    (540_000,      0.35),
    (float("inf"), 0.37),
]

# ── Column groups ─────────────────────────────────────────────────────────────
SCH_C_COLS = [
    "sch_c_advertising", "sch_c_car_truck", "sch_c_meals",
    "sch_c_home_office", "sch_c_wages",     "sch_c_depreciation",
]
INCOME_SOURCE_COLS = [
    "w2_wages", "net_se_income", "gig_net",
    "rental_net", "dividends", "capital_gains_lt", "interest_income",
]

# SIGNAL_COLS: imputed by group median in Phase 1.
# federal_withheld added — diagnostic confirmed AUC=0.552.
SIGNAL_COLS = [
    "lifestyle_income_ratio", "bank_deposit_ratio",
    "utility_income_ratio",   "deduction_income_ratio",
    "effective_rate_vs_zone", "irs_risk_score",
    "federal_withheld",
]

ZERO_FILL_COLS = [
    "gig_net", "rental_net", "dividends", "capital_gains_lt",
    "interest_income", "gross_receipts",
] + SCH_C_COLS

LEAKAGE_COLS    = ["fraud_type", "fraud_category", "data_source"]
IDENTIFIER_COLS = ["person_id", "employer_id"]

# RAW_SIGNAL_COLS: created before clipping in Phase 1.
# Listed here for documentation and for Phase 9 SELECTION_ALWAYS_KEEP.
RAW_SIGNAL_COLS = [
    "bank_deposit_ratio_log",
    "bank_deposit_ratio_sq_log",
    "flag_bank_deposit_extreme",
    "flag_bank_deposit_high",
    "flag_irs_high",
    "flag_irs_very_high",
    "flag_irs_moderate",
    "irs_risk_score_sq",
    "withholding_rate",
    "flag_low_withholding",
    "federal_withheld_log",
    "zone_risk",
]

# ── Outlier clip bounds ───────────────────────────────────────────────────────
# CHANGED: bank_deposit_ratio raised from 20 to 500.
# Diagnostic: fraud mean=443, clean mean=61 in raw data.
# Previous clip at 20 compressed both distributions to the same range,
# destroying the strongest secondary predictor.
CLIP_BOUNDS = {
    "agi":                    (0,         10_000_000),
    "taxable_income":         (-500_000,  10_000_000),
    "w2_wages":               (0,          5_000_000),
    "net_se_income":          (-500_000,   5_000_000),
    "gig_net":                (-200_000,   2_000_000),
    "rental_net":             (-200_000,   2_000_000),
    "dividends":              (0,          5_000_000),
    "capital_gains_lt":       (-500_000,   5_000_000),
    "interest_income":        (0,          2_000_000),
    "gross_receipts":         (0,         20_000_000),
    "total_tax_liability":    (-50_000,    5_000_000),
    "deduction_taken":        (0,          5_000_000),
    "effective_tax_rate":     (0,          0.65),
    "lifestyle_income_ratio": (0,          20),
    "bank_deposit_ratio":     (0,          500),      # CHANGED from 20
    "utility_income_ratio":   (0,          5),
    "deduction_income_ratio": (0,          5),
    "irs_risk_score":         (0,          100),
    "age":                    (16,         100),
}

# ── Fixed normalization bounds ────────────────────────────────────────────────
# Computed from 2019-2023 training data (1st/99th percentiles).
# Every feature used in stable_norm01() for composite or DIF scoring
# must have an entry here.
# Binary/flag features are NOT listed — stable_norm01 bypasses them.
FIXED_NORM_BOUNDS: dict[str, tuple[float, float]] = {

    # Lifestyle block
    "lifestyle_income_ratio":    (0.02,    3.45),
    "bank_deposit_ratio":        (0.10,  200.00),   # CHANGED from (0.10, 2.10)
    "utility_income_ratio":      (0.00,    0.45),
    "unexplained_wealth_ratio":  (0.00,    5.20),

    # Tax burden block
    "tax_rate_gap":              (-0.15,   0.35),
    "underpayment_proxy":        (0.00,   25_000.0),
    "bracket_rate_ratio":        (0.00,    1.50),

    # Deduction block
    "net_deduction_rate":        (0.05,    0.88),
    "sch_c_to_revenue_ratio":    (0.10,    1.25),
    "expense_entropy":           (0.50,    4.10),
    "total_flag_count":          (0.00,    8.00),

    # DIF proxy Z-score inputs
    "z_deduction_income_ratio":  (-3.50,   3.50),
    "z_lifestyle_income_ratio":  (-3.50,   3.50),
    "z_sch_c_to_revenue_ratio":  (-3.50,   3.50),

    # Forensic components
    "benford_deviation_expenses": (0.00,   8.50),
    "round_number_ratio":         (0.00,   0.85),
    "cash_t_method_gap_ratio":    (-1.00, 300.00),   # CHANGED from (-1, 6)
    "lifestyle_asset_score":      (0.05,   4.20),

    # Phase 8 block inputs
    "irs_risk_score":             (0.00,  100.00),
    "bank_deposit_ratio_log":     (0.00,    6.20),
    "composite_z_score":          (-3.00,   3.00),
    "federal_withheld":           (0.00,  20_000.0),
    "withholding_rate":           (0.00,    0.30),
    "zone_risk":                  (0.00,    4.00),
}

# ── Z-score feature list and weights ─────────────────────────────────────────
Z_SCORE_FEATURES = [
    "lifestyle_income_ratio", "bank_deposit_ratio",
    "deduction_income_ratio", "utility_income_ratio",
    "effective_tax_rate",     "irs_risk_score",
    "sch_c_to_revenue_ratio", "net_deduction_rate",
    "tax_rate_gap",           "income_entropy",
    "expense_entropy",
]

# CHANGED: irs_risk_score raised 0.20->0.40, bank_deposit raised 0.20->0.25.
# Weights derived from diagnostic AUC: irs=0.730, bank=0.612.
Z_SCORE_WEIGHTS = {
    "irs_risk_score":         0.40,
    "bank_deposit_ratio":     0.25,
    "lifestyle_income_ratio": 0.10,
    "deduction_income_ratio": 0.10,
    "tax_rate_gap":           0.08,
    "utility_income_ratio":   0.04,
    "expense_entropy":        0.03,
}

# ── Benford's Law expected distribution ──────────────────────────────────────
BENFORD_EXPECTED = np.array(
    [0.30103, 0.17609, 0.12494, 0.09691, 0.07918,
     0.06695, 0.05799, 0.05115, 0.04576],
    dtype=np.float32,
)
assert np.all(BENFORD_EXPECTED > 0),               "Benford values must be positive"
assert abs(BENFORD_EXPECTED.sum() - 1.0) < 0.001, "Benford must sum to ~1"

# ── ML constants ──────────────────────────────────────────────────────────────
RANDOM_STATE = 42
EPS          = 1e-9
M_WEIGHT     = 10.0   # m-estimate smoothing for peer target encoding

# ALWAYS_KEEP: protected from feature selection removal in Phase 9.
ALWAYS_KEEP = [
    "fraud_label", "tax_year", "state", "taxpayer_type",
    "agi", "composite_z_score",
]

# SELECTION_ALWAYS_KEEP: extends ALWAYS_KEEP with confirmed-strong features
# from diagnose_data_generator.py. These must not be removed by AUC or
# correlation filters regardless of computed statistics.
SELECTION_ALWAYS_KEEP = ALWAYS_KEEP + [
    "irs_risk_score",
    "irs_risk_score_sq",
    "z_irs_risk_score",
    "pct_irs_risk_score",
    "irs_block_score",
    "irs_block_score_nl",
    "bank_deposit_ratio",
    "bank_deposit_ratio_log",
    "bank_deposit_ratio_sq_log",
    "z_bank_deposit_ratio",
    "bank_deposit_block_score",
    "flag_irs_high",
    "flag_irs_very_high",
    "flag_irs_moderate",
    "flag_bank_deposit_extreme",
    "flag_bank_deposit_high",
    "flag_low_withholding",
    "withholding_rate",
    "withholding_block_score",
    "federal_withheld_log",
    "zone_risk",
    "network_risk_score",
    "network_block_score",
    "zscore_block_score",
    "master_fraud_propensity",
]

ALWAYS_DROP = LEAKAGE_COLS + IDENTIFIER_COLS + [
    "age_group", "income_band", "risk_tier",
]

print("Config loaded")
print(f"  Data root  : {DATA_ROOT}")
print(f"  Output root: {FE_ROOT}")