"""
Data validation, missing-value handling, normalization,
and the Engagement Index.

"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    CATEGORY_VALUES, ENGAGEMENT_BANDS, ENGAGEMENT_COLS, ORDINAL_COLS,
    PROCESSED_PATH, RAW_PATH, REQUIRED_COLS, SCALE_MAX, SCALE_MIN,
)


# ---------- 1. Load ----------
def load_raw(path=RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


# ---------- 2. Validate ----------
def validate(df: pd.DataFrame) -> dict:
    """Return a validation report. Never mutates df."""
    report = {"rows": len(df), "cols": df.shape[1], "issues": []}

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        report["issues"].append(f"Missing required columns: {missing_cols}")
        return report  # cannot continue safely

    report["missing_by_col"] = {
        c: int(n) for c, n in df[REQUIRED_COLS].isna().sum().items() if n > 0
    }
    report["duplicate_rows"] = int(df.duplicated().sum())

    for c in ORDINAL_COLS:
        bad = df[c].notna() & ~df[c].between(SCALE_MIN, SCALE_MAX)
        if bad.any():
            report["issues"].append(
                f"{c}: {int(bad.sum())} values outside {SCALE_MIN}-{SCALE_MAX}")

    for c, allowed in CATEGORY_VALUES.items():
        unexpected = set(df[c].dropna().unique()) - allowed
        if unexpected:
            report["issues"].append(f"{c}: unexpected values {unexpected}")

    if not set(df["Attrition"].dropna().unique()) <= {0, 1}:
        report["issues"].append("Attrition is not binary 0/1")

    report["ok"] = not report["issues"]
    return report


# ---------- 3. Clean ----------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Out-of-range ratings -> NaN, then NaN -> column median (ordinal data,
    so median is more appropriate than mean). Flags which rows were imputed."""
    out = df.copy()
    imputed = pd.Series(False, index=out.index)
    for c in ORDINAL_COLS:
        out.loc[~out[c].between(SCALE_MIN, SCALE_MAX), c] = np.nan
        was_na = out[c].isna()
        imputed |= was_na
        if was_na.any():
            out[c] = out[c].fillna(out[c].median())
    out["AnyRatingImputed"] = imputed
    return out


# ---------- 4. Normalize ----------
def normalize_1_4_to_100(s: pd.Series) -> pd.Series:
    """Min-max rescale a 1-4 rating to 0-100 so every dimension is comparable."""
    return (s - SCALE_MIN) / (SCALE_MAX - SCALE_MIN) * 100


def add_engagement_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ENGAGEMENT_COLS:
        out[f"{c}_100"] = normalize_1_4_to_100(out[c])

    norm_cols = [f"{c}_100" for c in ENGAGEMENT_COLS]
    # Primary score: equal-weight mean on a 0-100 scale (easy for HR to read)
    out["EngagementIndex"] = out[norm_cols].mean(axis=1)

    # Standardized score (z-score of the index) for statistical comparisons
    std = out["EngagementIndex"].std(ddof=0)
    out["EngagementZ"] = (out["EngagementIndex"] - out["EngagementIndex"].mean()) / (std if std else 1)

    bins = [b[0] for b in ENGAGEMENT_BANDS] + [ENGAGEMENT_BANDS[-1][1]]
    labels = [b[2] for b in ENGAGEMENT_BANDS]
    out["EngagementBand"] = pd.cut(
        out["EngagementIndex"], bins=bins, labels=labels, right=False)
    return out


# ---------- 5. Pipeline ----------
def build_dataset(path=RAW_PATH, save=True) -> pd.DataFrame:
    raw = load_raw(path)
    report = validate(raw)
    if report.get("issues") and "Missing required columns" in report["issues"][0]:
        raise ValueError(report["issues"][0])
    df = add_engagement_index(clean(raw))
    if save:
        PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_PATH, index=False)
    return df


if __name__ == "__main__":
    raw = load_raw()
    rep = validate(raw)
    print("VALIDATION REPORT")
    for k, v in rep.items():
        print(f"  {k}: {v}")
    df = build_dataset()
    print("\nENGAGEMENT INDEX (0-100)")
    print(df["EngagementIndex"].describe().round(2).to_string())
    print("\nBand counts:\n", df["EngagementBand"].value_counts().to_string())
    print(f"\nSaved -> {PROCESSED_PATH}")
