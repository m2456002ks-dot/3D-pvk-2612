import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.model_selection import KFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler

from kan import KAN
import seaborn as sns
sns.set_context('talk')

# ============================================================
# Settings
# ============================================================

TEST_FILE = "kan_cv_output/kan_oof_features.csv"


RESULT_DIR = Path(
    "features"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

KAN_TARGETS = [
    "KAN_pred_a",
    "KAN_pred_b",
    "KAN_pred_c",
    "KAN_pred_alpha",
    "KAN_pred_beta",
    "KAN_pred_gamma",
    "KAN_pred_volume",
    "KAN_pred_mean_d",
    "KAN_pred_var_d",
    "KAN_pred_mean_a90",
    "KAN_pred_var_a90",
    # "mean_a180",
    # "var_a180"
    "KAN_pred_perovskite_probability"
]
KAN_TARGETS = [
    "true_a",
    "true_b",
    "true_c",
    "true_alpha",
    "true_beta",
    "true_gamma",
    "true_volume",
    "true_mean_d",
    "true_var_d",
    "true_mean_a90",
    "true_var_a90",
    # "mean_a180",
    # "var_a180"
    "perovskite_true"
]

df = pd.read_csv(
    TEST_FILE
)

TARGET = "band_gap"

DROP_COLUMNS = [
    "Unnamed: 0"
]

# DROP_COLUMNS += [
#     col
#     for col in df.columns
#     if (
#         col.startswith("Tot")
#         or col.startswith("Dir")
#         or col.startswith("Ind")
#         or col.startswith("Low")
#         or col.startswith("E")
#         or col.startswith("Mass")
#     )
# ]


# ============================================================
# 5. Remove NaN
# ============================================================

df = df.dropna(
    subset=[TARGET]
).reset_index(
    drop=True
)


# ============================================================
# 6. Base features
# ============================================================

exclude_columns = set(
    [TARGET]
    + KAN_TARGETS
    + DROP_COLUMNS
)

BASE_FEATURE_COLUMNS = [
    col
    for col in df.columns
    if col not in exclude_columns
]

BASE_FEATURE_COLUMNS = [
    col
    for col in BASE_FEATURE_COLUMNS
    if pd.api.types.is_numeric_dtype(
        df[col]
    )
]


print()
print("=" * 80)
print("BASE FEATURES")
print("=" * 80)

print(
    "Number:",
    len(BASE_FEATURE_COLUMNS)
)

# ============================================================
# 7. X / y
# ============================================================

X_base = df[
    BASE_FEATURE_COLUMNS
].astype(np.float32)

# ============================================================
# Scatter plots: all features vs TARGET
# ============================================================

SCATTER_DIR = RESULT_DIR / "scatterplots"
SCATTER_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ------------------------------------------------------------
# Features to analyze
#   1. Base features in X_base
#   2. KAN targets
# ------------------------------------------------------------

scatter_features = (
     [
        col
        for col in KAN_TARGETS
        if col in df.columns
    ]
)

print()
print("=" * 80)
print("SCATTER PLOTS")
print("=" * 80)

print(
    "Number of features:",
    len(scatter_features)
)


# ------------------------------------------------------------
# Generate scatter plots
# ------------------------------------------------------------
print(df.head())
for feature in scatter_features:

    x = df[feature]
    y = df[TARGET]

    # 数値データのみ
    valid = (
        pd.to_numeric(x, errors="coerce").notna()
        & pd.to_numeric(y, errors="coerce").notna()
    )

    x_valid = pd.to_numeric(
        x[valid],
        errors="coerce"
    )

    y_valid = pd.to_numeric(
        y[valid],
        errors="coerce"
    )

    # 相関係数
    if len(x_valid) > 1:
        corr = x_valid.corr(y_valid)
    else:
        corr = np.nan

    plt.figure(
        figsize=(8, 7)
    )

    plt.scatter(
        x_valid,
        y_valid,
        alpha=0.6
    )

    plt.xlabel(
        feature,
        fontsize=20
    )

    plt.ylabel(
        TARGET,
        fontsize=20
    )

    # plt.title(
    #     f"{feature} vs {TARGET}\n"
    #     f"Pearson r = {corr:.3f}",
    #     fontsize=20
    # )

    plt.grid(False)

    plt.tight_layout()

    # ファイル名に使えない文字を置換
    safe_name = (
        str(feature)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )

    plt.savefig(
        SCATTER_DIR / f"{safe_name}_vs_{TARGET}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


print()
print(
    "Scatter plots saved to:",
    SCATTER_DIR
)