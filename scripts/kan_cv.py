# ============================================================
# kan_cv.py
#
# 5-fold CV KAN feature generation
#
# Regression KAN:
#   a, b, c, alpha, beta, gamma,
#   volume, mean_d, var_d,
#   mean_a90, var_a90,
#   mean_a180, var_a180
#
# Classification KAN:
#   perovskite -> probability
#
# Output:
#   kan_cv_output/
#       kan_oof_features.csv
#       kan_cv_metrics.csv
#       models/
#           a/
#               fold1.pt
#               ...
#           b/
#           ...
#           perovskite/
# ============================================================
#pip install pykan scikit-learn
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from kan import KAN

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    roc_auc_score
)


# ============================================================
# 0. Settings
# ============================================================

FILE = "perov1.xlsx"

OUTPUT_DIR = Path("kan_cv_output")
MODEL_DIR = OUTPUT_DIR / "models"

TARGET = "DirectGap_PBE"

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
    "var_a180",
]

PEROVSKITE_TARGET = "perovskite"

N_SPLITS = 5
RANDOM_STATE = 42

# KAN
KAN_EPOCHS = 100
KAN_LR = 1e-2
KAN_BATCH_SIZE = 32

KAN_HIDDEN = 5
KAN_GRID = 21
KAN_K = 3

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("DEVICE:", DEVICE)


# ============================================================
# 1. Seed
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_STATE)


# ============================================================
# 2. Create directories
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. Load data
# ============================================================

print()
print("=" * 80)
print("LOAD DATA")
print("=" * 80)

df = pd.read_excel(FILE)

print("Shape:", df.shape)


# ============================================================
# 4. Drop columns
# ============================================================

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
# 5. Check columns
# ============================================================

required_columns = (
    [TARGET]
    + KAN_TARGETS
    + [PEROVSKITE_TARGET]
)

missing = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing:

    raise ValueError(
        "Missing columns:\n"
        + "\n".join(missing)
    )


# ============================================================
# 6. Remove NaN
# ============================================================
#
# 回帰KANについて必要な列だけでdropnaする。
#
# perovskiteについては別途処理。
# ============================================================

regression_required = (
    [TARGET]
    + KAN_TARGETS
)

df = df.dropna(
    subset=regression_required
).reset_index(drop=True)

print(
    "Rows after regression NaN removal:",
    len(df)
)


# ============================================================
# 7. Define KAN input features
# ============================================================

exclude_columns = set(
    [TARGET]
    + KAN_TARGETS
    + DROP_COLUMNS
    + [PEROVSKITE_TARGET]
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

if len(KAN_FEATURE_COLUMNS) == 0:

    raise ValueError(
        "No KAN input features found."
    )


print()
print("=" * 80)
print("KAN INPUT FEATURES")
print("=" * 80)

print(
    "Number:",
    len(KAN_FEATURE_COLUMNS)
)

for col in KAN_FEATURE_COLUMNS:
    print(" ", col)


# ============================================================
# 8. Arrays
# ============================================================

X = df[
    KAN_FEATURE_COLUMNS
].values.astype(
    np.float32
)

Y_KAN = df[
    KAN_TARGETS
].values.astype(
    np.float32
)

y_bandgap = df[
    TARGET
].values.astype(
    np.float32
)


# ============================================================
# 9. Perovskite labels
# ============================================================

def convert_perovskite_label(value):

    if isinstance(value, str):

        value = value.strip().lower()

        if value in [
            "yes",
            "y",
            "true",
            "1"
        ]:
            return 1

        if value in [
            "no",
            "n",
            "false",
            "0"
        ]:
            return 0

    if value in [1, 1.0, True]:
        return 1

    if value in [0, 0.0, False]:
        return 0

    return np.nan


y_perovskite = np.array([
    convert_perovskite_label(v)
    for v in df[PEROVSKITE_TARGET]
])


if np.isnan(
    y_perovskite
).any():

    raise ValueError(
        "perovskite column contains "
        "unknown labels."
    )


y_perovskite = y_perovskite.astype(
    np.float32
)


# ============================================================
# 10. KAN model
# ============================================================

def create_kan(
    n_features,
    classification=False
):

    model = KAN(
        width=[
            n_features,
            KAN_HIDDEN,
            1
        ],
        grid=KAN_GRID,
        k=KAN_K,
        seed=RANDOM_STATE,
        device=DEVICE
    )

    model = model.float()

    return model


# ============================================================
# 11. Train regression KAN
# ============================================================

def train_regression_kan(
    X_train,
    y_train
):

    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )

    y_train = np.asarray(
        y_train,
        dtype=np.float32
    ).reshape(-1, 1)


    if len(X_train) != len(y_train):

        raise ValueError(
            f"X/y mismatch: "
            f"{len(X_train)} vs "
            f"{len(y_train)}"
        )


    # --------------------------------------------------------
    # Scaling
    # --------------------------------------------------------

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_scaled = x_scaler.fit_transform(
        X_train
    )

    y_scaled = y_scaler.fit_transform(
        y_train
    )


    # --------------------------------------------------------
    # Tensor
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_scaled,
        dtype=torch.float32
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=KAN_BATCH_SIZE,
        shuffle=True
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_kan(
        X_train.shape[1]
    )


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=KAN_LR
    )

    loss_fn = nn.MSELoss()


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    model.train()

    for epoch in range(
        KAN_EPOCHS
    ):

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            output = model(xb)

            loss = loss_fn(
                output,
                yb
            )

            loss.backward()

            optimizer.step()


    return (
        model,
        x_scaler,
        y_scaler
    )


# ============================================================
# 12. Predict regression KAN
# ============================================================

def predict_regression_kan(
    model,
    x_scaler,
    y_scaler,
    X_test
):

    X_scaled = x_scaler.transform(
        X_test
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    model.eval()

    with torch.no_grad():

        pred_scaled = model(
            X_tensor
        )

    pred_scaled = np.asarray(
        pred_scaled.detach()
        .cpu()
        .tolist(),
        dtype=np.float32
    )

    pred = y_scaler.inverse_transform(
        pred_scaled
    )

    return pred.reshape(-1)


# ============================================================
# 13. Train classification KAN
# ============================================================

def train_classification_kan(
    X_train,
    y_train
):

    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )

    y_train = np.asarray(
        y_train,
        dtype=np.float32
    ).reshape(-1, 1)


    # --------------------------------------------------------
    # Scaling
    # --------------------------------------------------------

    x_scaler = StandardScaler()

    X_scaled = x_scaler.fit_transform(
        X_train
    )


    # --------------------------------------------------------
    # Tensor
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train,
        dtype=torch.float32
    )


    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=KAN_BATCH_SIZE,
        shuffle=True
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_kan(
        X_train.shape[1],
        classification=True
    )


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=KAN_LR
    )

    loss_fn = nn.BCEWithLogitsLoss()


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    model.train()

    for epoch in range(
        KAN_EPOCHS
    ):

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            logits = model(xb)

            loss = loss_fn(
                logits,
                yb
            )

            loss.backward()

            optimizer.step()


    return (
        model,
        x_scaler
    )


# ============================================================
# 14. Predict classification KAN
# ============================================================

def predict_classification_kan(
    model,
    x_scaler,
    X_test
):

    X_scaled = x_scaler.transform(
        X_test
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    model.eval()

    with torch.no_grad():

        logits = model(
            X_tensor
        )

        probability = torch.sigmoid(
            logits
        )

    probability = np.asarray(
        probability.detach()
        .cpu()
        .tolist(),
        dtype=np.float32
    ).reshape(-1)

    return probability


# ============================================================
# 15. Save regression KAN
# ============================================================

def save_regression_kan(
    path,
    model,
    x_scaler,
    y_scaler,
    target_name
):

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "x_mean":
                x_scaler.mean_,

            "x_scale":
                x_scaler.scale_,

            "y_mean":
                y_scaler.mean_,

            "y_scale":
                y_scaler.scale_,

            "target_name":
                target_name,

            "KAN_FEATURE_COLUMNS":
                KAN_FEATURE_COLUMNS,

            "n_features":
                len(KAN_FEATURE_COLUMNS),

            "n_outputs":
                1,

            "grid":
                KAN_GRID,

            "k":
                KAN_K,

            "hidden":
                KAN_HIDDEN,
        },
        path
    )


# ============================================================
# 16. Save classification KAN
# ============================================================

def save_classification_kan(
    path,
    model,
    x_scaler
):

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "x_mean":
                x_scaler.mean_,

            "x_scale":
                x_scaler.scale_,

            "target_name":
                PEROVSKITE_TARGET,

            "KAN_FEATURE_COLUMNS":
                KAN_FEATURE_COLUMNS,

            "n_features":
                len(KAN_FEATURE_COLUMNS),

            "n_outputs":
                1,

            "grid":
                KAN_GRID,

            "k":
                KAN_K,

            "hidden":
                KAN_HIDDEN,
        },
        path
    )


# ============================================================
# 17. Outer OOF KAN generation
# ============================================================

kf = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ------------------------------------------------------------
# Storage
# ------------------------------------------------------------

kan_features = np.zeros(
    (
        len(df),
        len(KAN_TARGETS)
    ),
    dtype=np.float32
)

perovskite_probability = np.zeros(
    len(df),
    dtype=np.float32
)


metrics = []


# ============================================================
# 18. Regression KAN CV
# ============================================================

for target_idx, target_name in enumerate(
    KAN_TARGETS
):

    print()
    print()
    print("=" * 80)
    print(
        f"KAN TARGET: {target_name}"
    )
    print("=" * 80)


    y_target = Y_KAN[
        :, target_idx
    ]


    target_model_dir = (
        MODEL_DIR
        / target_name
    )

    target_model_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Fold
    # --------------------------------------------------------

    fold_metrics = []


    for fold, (
        train_idx,
        valid_idx
    ) in enumerate(
        kf.split(X),
        start=1
    ):

        print()
        print(
            f"[{target_name}] "
            f"Fold {fold}/{N_SPLITS}"
        )

        print(
            " train:",
            len(train_idx),
            "valid:",
            len(valid_idx)
        )


        X_train = X[
            train_idx
        ]

        X_valid = X[
            valid_idx
        ]

        y_train = y_target[
            train_idx
        ]

        y_valid = y_target[
            valid_idx
        ]


        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        (
            model,
            x_scaler,
            y_scaler
        ) = train_regression_kan(
            X_train,
            y_train
        )


        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        pred = predict_regression_kan(
            model,
            x_scaler,
            y_scaler,
            X_valid
        )


        # ----------------------------------------------------
        # OOF storage
        # ----------------------------------------------------

        kan_features[
            valid_idx,
            target_idx
        ] = pred


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        mae = mean_absolute_error(
            y_valid,
            pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_valid,
                pred
            )
        )

        r2 = r2_score(
            y_valid,
            pred
        )


        fold_metrics.append(
            [mae, rmse, r2]
        )


        metrics.append(
            {
                "target":
                    target_name,

                "type":
                    "regression",

                "fold":
                    fold,

                "MAE":
                    mae,

                "RMSE":
                    rmse,

                "R2":
                    r2,
            }
        )


        print(
            f" MAE  = {mae:.6f}"
        )

        print(
            f" RMSE = {rmse:.6f}"
        )

        print(
            f" R2   = {r2:.6f}"
        )


        # ----------------------------------------------------
        # Save model
        # ----------------------------------------------------

        save_regression_kan(
            target_model_dir
            / f"fold{fold}.pt",

            model,
            x_scaler,
            y_scaler,

            target_name
        )


    # --------------------------------------------------------
    # Overall OOF performance
    # --------------------------------------------------------

    oof_true = y_target

    oof_pred = kan_features[
        :,
        target_idx
    ]


    oof_mae = mean_absolute_error(
        oof_true,
        oof_pred
    )

    oof_rmse = np.sqrt(
        mean_squared_error(
            oof_true,
            oof_pred
        )
    )

    oof_r2 = r2_score(
        oof_true,
        oof_pred
    )


    metrics.append(
        {
            "target":
                target_name,

            "type":
                "regression_OOF",

            "fold":
                "OOF",

            "MAE":
                oof_mae,

            "RMSE":
                oof_rmse,

            "R2":
                oof_r2,
        }
    )


    print()
    print(
        f"[{target_name}] OOF"
    )

    print(
        f" MAE  = {oof_mae:.6f}"
    )

    print(
        f" RMSE = {oof_rmse:.6f}"
    )

    print(
        f" R2   = {oof_r2:.6f}"
    )


# ============================================================
# 19. Perovskite classification KAN
# ============================================================

print()
print()
print("=" * 80)
print("PEROVSKITE CLASSIFICATION KAN")
print("=" * 80)


perov_model_dir = (
    MODEL_DIR
    / "perovskite"
)

perov_model_dir.mkdir(
    parents=True,
    exist_ok=True
)


for fold, (
    train_idx,
    valid_idx
) in enumerate(
    kf.split(X),
    start=1
):

    print()
    print(
        f"[perovskite] "
        f"Fold {fold}/{N_SPLITS}"
    )


    X_train = X[
        train_idx
    ]

    X_valid = X[
        valid_idx
    ]

    y_train = y_perovskite[
        train_idx
    ]

    y_valid = y_perovskite[
        valid_idx
    ]


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    (
        model,
        x_scaler
    ) = train_classification_kan(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # Probability prediction
    # --------------------------------------------------------

    prob = predict_classification_kan(
        model,
        x_scaler,
        X_valid
    )


    # --------------------------------------------------------
    # OOF probability
    # --------------------------------------------------------

    perovskite_probability[
        valid_idx
    ] = prob


    # --------------------------------------------------------
    # Classification metrics
    # --------------------------------------------------------

    pred_label = (
        prob >= 0.5
    ).astype(
        np.float32
    )


    accuracy = accuracy_score(
        y_valid,
        pred_label
    )


    try:

        auc = roc_auc_score(
            y_valid,
            prob
        )

    except ValueError:

        auc = np.nan


    metrics.append(
        {
            "target":
                PEROVSKITE_TARGET,

            "type":
                "classification",

            "fold":
                fold,

            "MAE":
                np.nan,

            "RMSE":
                np.nan,

            "R2":
                accuracy,

            "Accuracy":
                accuracy,

            "ROC_AUC":
                auc,
        }
    )


    print(
        f" Accuracy = {accuracy:.6f}"
    )

    print(
        f" ROC-AUC  = {auc:.6f}"
    )


    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    save_classification_kan(
        perov_model_dir
        / f"fold{fold}.pt",

        model,
        x_scaler
    )
    # --------------------------------------------------------
    # Save data for SHAP
    # --------------------------------------------------------

    np.savez(
        perov_model_dir / f"fold{fold}_data.npz",

        X_train=X_train,
        X_valid=X_valid,

        y_train=y_train,
        y_valid=y_valid
    )


    # --------------------------------------------------------
    # Save feature names
    # --------------------------------------------------------

    np.save(
        perov_model_dir / "feature_names.npy",
        np.asarray(KAN_FEATURE_COLUMNS, dtype=object)
    )


# ============================================================
# 20. Create KAN feature DataFrame
# ============================================================

kan_feature_names = [
    f"KAN_pred_{name}"
    for name in KAN_TARGETS
]


kan_df = pd.DataFrame(
    kan_features,
    columns=kan_feature_names
)


# ------------------------------------------------------------
# Perovskite probability
# ------------------------------------------------------------

kan_df[
    "KAN_pred_perovskite_probability"
] = perovskite_probability


# ------------------------------------------------------------
# Original index
# ------------------------------------------------------------

kan_df.insert(
    0,
    "original_index",
    df.index
)


# ------------------------------------------------------------
# Original target values
# ------------------------------------------------------------

for target_name in KAN_TARGETS:

    kan_df[
        f"true_{target_name}"
    ] = df[
        target_name
    ].values


kan_df[
    "perovskite_true"
] = y_perovskite


kan_df[
    "band_gap"
] = y_bandgap


# ============================================================
# 21. Save OOF KAN features
# ============================================================

oof_path = (
    OUTPUT_DIR
    / "kan_oof_features.csv"
)

kan_df.to_csv(
    oof_path,
    index=False
)


print()
print("=" * 80)
print("OOF FEATURES SAVED")
print("=" * 80)

print(oof_path)

print(
    "Shape:",
    kan_df.shape
)


# ============================================================
# 22. Save metrics
# ============================================================

metrics_df = pd.DataFrame(
    metrics
)

metrics_path = (
    OUTPUT_DIR
    / "kan_cv_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


print()
print(
    "Metrics saved:",
    metrics_path
)


# ============================================================
# 23. Summary
# ============================================================

print()
print()
print("=" * 80)
print("KAN CV SUMMARY")
print("=" * 80)


for target_name in KAN_TARGETS:

    row = metrics_df[
        (
            metrics_df["target"]
            == target_name
        )
        &
        (
            metrics_df["type"]
            == "regression_OOF"
        )
    ]

    if len(row) == 0:
        continue

    row = row.iloc[0]

    print(
        f"{target_name:12s} "
        f"MAE={row['MAE']:.5f} "
        f"RMSE={row['RMSE']:.5f} "
        f"R2={row['R2']:.5f}"
    )


print()
print("Done.")