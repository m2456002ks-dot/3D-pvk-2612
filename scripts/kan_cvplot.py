#pip install matplotlib seaborn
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
sns.set_context('poster')

# ============================================================
# Settings
# ============================================================

TEST_FILE = "perov1.xlsx"

MODEL_DIR = Path(
    "kan_cv_output/models"
)

RESULT_DIR = Path(
    "kan_cv_results"
)

PLOT_DIR = (
    RESULT_DIR
    / "parity_plots"
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("DEVICE:", DEVICE)


# ============================================================
# CV settings
# ============================================================

N_SPLITS = 5
RANDOM_STATE = 42

# 代表として fold 1
REPRESENTATIVE_FOLD = 1


# ============================================================
# KAN targets
# ============================================================

KAN_TARGETS = [
    "a",
    "b",
    "c",
    "alpha",
    "beta",
    "gamma",
    "volume",
    "mean_d",
    "var_d",
    "mean_a90",
    "var_a90",
    "mean_a180",
    "var_a180"
]


# ============================================================
# KAN architecture
# kan_cv.py と完全に合わせる
# ============================================================

KAN_HIDDEN =5
KAN_GRID = 21
KAN_K = 3


# ============================================================
# Load data
# ============================================================

df = pd.read_excel(
    TEST_FILE
)

print()
print("=" * 70)
print("DATA")
print("=" * 70)

print(
    "Shape:",
    df.shape
)


# ============================================================
# Drop columns
# ============================================================

TARGET = "DirectGap_PBE"

DROP_COLUMNS = [
    "Unnamed: 0"
]

DROP_COLUMNS += [
    col
    for col in df.columns
    if (
        col.startswith("Tot")
        or col.startswith("Dir")
        or col.startswith("Ind")
        or col.startswith("Low")
        or col.startswith("E")
        or col.startswith("Mass")
    )
]


# ============================================================
# Remove NaN
#
# kan_cv.py と同じ処理
# ============================================================

df = df.dropna(
    subset=[
        TARGET
    ] + KAN_TARGETS
).reset_index(
    drop=True
)


print(
    "After NaN removal:",
    len(df)
)


# ============================================================
# KAN input features
# ============================================================

exclude_columns = set(
    [TARGET]
    + KAN_TARGETS
    + DROP_COLUMNS
)

KAN_FEATURE_COLUMNS = [
    col
    for col in df.columns
    if col not in exclude_columns
]

KAN_FEATURE_COLUMNS = [
    col
    for col in KAN_FEATURE_COLUMNS
    if pd.api.types.is_numeric_dtype(
        df[col]
    )
]


print()
print("=" * 70)
print("KAN INPUT FEATURES")
print("=" * 70)

print(
    "Number:",
    len(KAN_FEATURE_COLUMNS)
)


# ============================================================
# X
# ============================================================

X = df[
    KAN_FEATURE_COLUMNS
].values.astype(
    np.float32
)


# ============================================================
# KFold
#
# kan_cv.py と同じ設定
# ============================================================

kf = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


folds = list(
    kf.split(X)
)


# ============================================================
# Representative fold
# ============================================================

train_idx, valid_idx = folds[
    REPRESENTATIVE_FOLD - 1
]


X_valid = X[
    valid_idx
]


print()
print("=" * 70)
print(
    f"FOLD {REPRESENTATIVE_FOLD} VALIDATION"
)
print("=" * 70)

print(
    "Train samples:",
    len(train_idx)
)

print(
    "Validation samples:",
    len(valid_idx)
)


# ============================================================
# Prediction function
# ============================================================

def predict_kan_from_checkpoint(
    checkpoint_path,
    X
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Check feature count
    # --------------------------------------------------------

    n_features = checkpoint[
        "n_features"
    ]

    if n_features != X.shape[1]:

        raise ValueError(
            f"Feature number mismatch: "
            f"checkpoint={n_features}, "
            f"X={X.shape[1]}"
        )


    # --------------------------------------------------------
    # X scaler
    # --------------------------------------------------------

    x_scaler = StandardScaler()

    x_scaler.mean_ = np.asarray(
        checkpoint["x_mean"]
    )

    x_scaler.scale_ = np.asarray(
        checkpoint["x_scale"]
    )

    x_scaler.n_features_in_ = (
        len(
            x_scaler.mean_
        )
    )


    # --------------------------------------------------------
    # Y scaler
    # --------------------------------------------------------

    y_scaler = StandardScaler()

    y_scaler.mean_ = np.asarray(
        checkpoint["y_mean"]
    )

    y_scaler.scale_ = np.asarray(
        checkpoint["y_scale"]
    )

    y_scaler.n_features_in_ = (
        len(
            y_scaler.mean_
        )
    )


    # --------------------------------------------------------
    # KAN
    #
    # kan_cv.py と同じ
    # --------------------------------------------------------

    model = KAN(
        width=[
            n_features,
            KAN_HIDDEN,
            1
        ],
        grid=KAN_GRID,
        k=KAN_K,
        seed=42,
        device=DEVICE
    )

    model = model.float()


    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    X_scaled = x_scaler.transform(
        X
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
        device=DEVICE
    )


    with torch.no_grad():

        pred_scaled = model(
            X_tensor
        )


    pred_scaled = np.asarray(
        pred_scaled
        .detach()
        .cpu()
        .tolist(),
        dtype=np.float32
    )


    # --------------------------------------------------------
    # inverse scaling
    # --------------------------------------------------------

    pred = y_scaler.inverse_transform(
        pred_scaled
    )


    return pred.ravel()


# ============================================================
# Results
# ============================================================

results = []


# ============================================================
# Each KAN
# ============================================================

for target_name in KAN_TARGETS:

    print()
    print("=" * 70)

    print(
        f"KAN: {target_name}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # fold 1 checkpoint
    # --------------------------------------------------------

    checkpoint_path = (
        MODEL_DIR
        / target_name
        / f"fold{REPRESENTATIVE_FOLD}.pt"
    )


    if not checkpoint_path.exists():

        print(
            "WARNING: checkpoint not found:"
        )

        print(
            checkpoint_path
        )

        continue


    print(
        "Checkpoint:",
        checkpoint_path
    )


    # --------------------------------------------------------
    # True validation values
    # --------------------------------------------------------

    y_all = df[
        target_name
    ].values.astype(
        np.float32
    )

    y_valid = y_all[
        valid_idx
    ]


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    y_pred = predict_kan_from_checkpoint(
        checkpoint_path,
        X_valid
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_valid,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_valid,
            y_pred
        )
    )

    r2 = r2_score(
        y_valid,
        y_pred
    )


    print(
        f"N    = {len(y_valid)}"
    )

    print(
        f"MAE  = {mae:.6f}"
    )

    print(
        f"RMSE = {rmse:.6f}"
    )

    print(
        f"R2   = {r2:.6f}"
    )


    # ========================================================
    # Parity plot
    # ========================================================

    plt.figure(
        figsize=(6, 6)
    )

    plt.scatter(
        y_valid,
        y_pred,
        alpha=0.5
    )


    # Perfect prediction
    min_value = min(
        y_valid.min(),
        y_pred.min()
    )

    max_value = max(
        y_valid.max(),
        y_pred.max()
    )


    plt.plot(
        [
            min_value,
            max_value
        ],
        [
            min_value,
            max_value
        ],
        "r--"
    )


    plt.xlabel(
        f"True {target_name}"
    )

    plt.ylabel(
        f"Predicted {target_name}"
    )


    # plt.title(
    #     f"KAN {target_name} "
    #     f"(Fold {REPRESENTATIVE_FOLD} Validation)"
    # )


    # --------------------------------------------------------
    # Metricsを図に表示
    # --------------------------------------------------------

    # plt.text(
    #     0.05,
    #     0.95,
    #     (
    #         f"MAE = {mae:.4f}\n"
    #         f"RMSE = {rmse:.4f}\n"
    #         f"$R^2$ = {r2:.4f}\n"
    #         f"N = {len(y_valid)}"
    #     ),
    #     transform=plt.gca().transAxes,
    #     verticalalignment="top"
    # )


    plt.grid(
        False
    )

    # plt.legend()

    plt.tight_layout()


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    plot_path = (
        PLOT_DIR
        / (
            f"parity_KAN_"
            f"{target_name}_"
            f"fold{REPRESENTATIVE_FOLD}.png"
        )
    )


    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ========================================================
    # Save prediction
    # ========================================================

    pred_df = pd.DataFrame(
        {
            "original_index":
                valid_idx,

            "true":
                y_valid,

            "pred":
                y_pred
        }
    )


    pred_df.to_csv(
        RESULT_DIR
        / (
            f"prediction_"
            f"{target_name}_"
            f"fold{REPRESENTATIVE_FOLD}.csv"
        ),
        index=False
    )


    # ========================================================
    # Result
    # ========================================================

    results.append(
        {
            "target":
                target_name,

            "fold":
                REPRESENTATIVE_FOLD,

            "N":
                len(y_valid),

            "MAE":
                mae,

            "RMSE":
                rmse,

            "R2":
                r2
        }
    )


# ============================================================
# Summary
# ============================================================

results_df = pd.DataFrame(
    results
)


print()
print()
print("=" * 80)
print(
    f"KAN FOLD {REPRESENTATIVE_FOLD} "
    "VALIDATION PERFORMANCE"
)
print("=" * 80)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# Save summary
# ============================================================

results_df.to_csv(
    RESULT_DIR
    / (
        f"KAN_fold"
        f"{REPRESENTATIVE_FOLD}"
        f"_validation_metrics.csv"
    ),
    index=False
)


print()
print(
    "Parity plots:",
    PLOT_DIR
)