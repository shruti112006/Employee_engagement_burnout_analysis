"""Central configuration: column names, scale definitions, paths.
Keeping these in one place means later days never hard-code column names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Palo_Alto_Networks.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "employees_scored.csv"

# Ordinal 1-4 scales (1 = lowest, 4 = highest)
ENGAGEMENT_COLS = [
    "JobInvolvement",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
]
WLB_COL = "WorkLifeBalance"
ORDINAL_COLS = ENGAGEMENT_COLS + [WLB_COL]
SCALE_MIN, SCALE_MAX = 1, 4

# Other columns validated on Day 1
REQUIRED_COLS = ORDINAL_COLS + [
    "Attrition", "OverTime", "BusinessTravel", "Department", "JobRole",
    "JobLevel", "DistanceFromHome", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "TotalWorkingYears",
]
CATEGORY_VALUES = {
    "OverTime": {"Yes", "No"},
    "BusinessTravel": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"},
}

# ---- Day 2: KPI settings (all tunable) ----
LOW_WLB_THRESHOLD = 2            # WorkLifeBalance <= 2 counts as "low"
BURNOUT_LEVELS = {0: "Low", 1: "Medium", 2: "High"}   # keyed by number of risk flags
TRAVEL_WEIGHT = {"Non-Travel": 0.0, "Travel_Rarely": 0.5, "Travel_Frequently": 1.0}
OVERTIME_POINTS = 50             # workload stress: overtime contributes up to 50
TRAVEL_POINTS = 50               # workload stress: travel contributes up to 50
STRESS_BANDS = [(0, 25, "Low"), (25, 75, "Moderate"), (75, 100.01, "High")]

# Engagement bands on the 0-100 index (thresholds are tunable)
ENGAGEMENT_BANDS = [(0, 50, "Low"), (50, 70, "Moderate"), (70, 100.01, "High")]
