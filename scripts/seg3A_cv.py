# 別のcontainer pip install numpy shap seaborn pykan
#pip install "numpy<2"

import numpy as np
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


from kan import KAN
# ========================================================
# Device
# ========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ========================================================
# Paths
# ========================================================

perov_model_dir = Path(
    "kan_cv_output/models/perovskite"
)

folder_path = Path(
    "path/to/shap_output"
)

folder_path.mkdir(
    parents=True,
    exist_ok=True
)


# ========================================================
# Fold
# ========================================================

fold = 1


# ========================================================
# Load feature names
# ========================================================

feature_names = np.load(
    perov_model_dir / "feature_names.npy",
    allow_pickle=True
).tolist()


print(
    "Features:",
    feature_names
)


# ========================================================
# Load model checkpoint
# ========================================================

checkpoint = torch.load(
    perov_model_dir / f"fold{fold}.pt",
    map_location=DEVICE
)


# ========================================================
# Reconstruct model
# ========================================================
RANDOM_STATE = 42
# KAN

KAN_HIDDEN = 5
KAN_GRID = 21
KAN_K = 3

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
model = create_kan(
    checkpoint["n_features"],
    classification=True
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model = model.to(DEVICE)

model.eval()


# ========================================================
# Reconstruct scaler
# ========================================================

class SavedStandardScaler:

    def __init__(
        self,
        mean_,
        scale_
    ):

        self.mean_ = np.asarray(
            mean_,
            dtype=np.float32
        )

        self.scale_ = np.asarray(
            scale_,
            dtype=np.float32
        )


    def transform(
        self,
        X
    ):

        X = np.asarray(
            X,
            dtype=np.float32
        )

        return (
            X - self.mean_
        ) / self.scale_


x_scaler = SavedStandardScaler(
    checkpoint["x_mean"],
    checkpoint["x_scale"]
)


# ========================================================
# Load SHAP data
# ========================================================

data = np.load(
    perov_model_dir
    / f"fold{fold}_data.npz"
)


X_train_raw = data["X_train"]

X_valid_raw = data["X_valid"]

y_train = data["y_train"]

y_valid = data["y_valid"]


print(
    "X_train:",
    X_train_raw.shape
)

print(
    "X_valid:",
    X_valid_raw.shape
)


# ========================================================
# Scaling
# ========================================================

X_train_scaled = x_scaler.transform(
    X_train_raw
)

X_valid_scaled = x_scaler.transform(
    X_valid_raw
)


# KANにデータを通す
x_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32,
    device=DEVICE
)

with torch.no_grad():
    model(x_tensor)
#  pip show pykan
# Name: pykan
# Version: 0.2.8
# Summary: Kolmogorov Arnold Networks
# Home-page:
# Author: Ziming Liu
# Author-email: zmliu@mit.edu
# License:
# Location: /opt/conda/lib/python3.10/site-packages
# Requires:
# Required-by:

scores = model.feature_score.detach().cpu().numpy()
import pandas as pd
# 上位5特徴量
top_idx = np.argsort(scores)[::-1][:5]

df_importance = pd.DataFrame({
    "Feature": [feature_names[i] for i in top_idx],
    "Importance": scores[top_idx]
})

plt.figure(figsize=(5, 3))

sns.barplot(
    data=df_importance,
    x="Importance",
    y="Feature"
)

plt.xlabel("KAN feature attribution score")
plt.ylabel("")

plt.tight_layout()

plt.savefig(
    f"{folder_path}/kan_feature_importance_top5.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
# # これでplot可能
# model.plot()

# plt.savefig(
#     f"{folder_path}/kan_plot.png",
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.close()
# ========================================================
# SHAP prediction function
# ========================================================
def predict_proba(x_numpy):

    x_tensor = torch.as_tensor(
        x_numpy,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(x_tensor).flatten()

        probs = torch.sigmoid(logits)

    probs = probs.cpu().detach().numpy()

    return np.column_stack([
        1.0 - probs,
        probs
    ])
# ========================================================
# SHAP
# ========================================================

background = X_train_scaled[:100]

X_eval = X_valid_scaled[:50]


explainer = shap.Explainer(
    predict_proba,
    background,
    feature_names=feature_names
)


shap_values = explainer(
    X_eval
)


print(
    "shap_values.values.shape:",
    shap_values.values.shape
)


# ========================================================
# Class 0
# ========================================================

shap_values_class0 = shap.Explanation(

    values=shap_values.values[:, :, 0],

    base_values=shap_values.base_values[:, 0],

    data=shap_values.data,

    feature_names=feature_names
)


# ========================================================
# Class 1
# ========================================================

shap_values_class1 = shap.Explanation(

    values=shap_values.values[:, :, 1],

    base_values=shap_values.base_values[:, 1],

    data=shap_values.data,

    feature_names=feature_names
)


# ========================================================
# SHAP bar plot
# ========================================================

sns.set_context(
    "talk"
)


shap.plots.bar(
    shap_values_class1,
    max_display=4,
    show=False
)


plt.savefig(
    folder_path / "ml_volume_shap.png",
    bbox_inches="tight"
)


plt.close()


# ========================================================
# Mean absolute SHAP
# ========================================================

mean_shap = (
    np.abs(
        shap_values_class1.values
    )
    .mean(axis=0)
)


top_idx = np.argsort(
    mean_shap
)[::-1][:3]


top_features = [
    feature_names[i]
    for i in top_idx
]


print(
    "SHAP上位3特徴量:",
    top_features
)


# ========================================================
# Save ranking
# ========================================================

for idx in top_idx:

    print(
        f"{feature_names[idx]}:"
        f" {mean_shap[idx]:.6f}"
    )


# ========================================================
# SHAP scatter
# ========================================================

for feat in top_features:

    feat_idx = feature_names.index(
        feat
    )


    # SHAP value
    shap_vals = (
        shap_values_class1
        .values[:, feat_idx]
    )


    # IMPORTANT:
    # 横軸は標準化前の元データ
    feat_vals = (
        X_valid_raw[:50, feat_idx]
    )


    plt.figure(
        figsize=(5, 4)
    )


    plt.scatter(
        feat_vals,
        shap_vals,
        alpha=0.6
    )


    plt.xlabel(
        feat
    )


    plt.ylabel(
        "SHAP value (class 1)"
    )


    plt.tight_layout()


    plt.savefig(
        folder_path
        / f"shap_{feat}.png",
        bbox_inches="tight"
    )


    plt.close()