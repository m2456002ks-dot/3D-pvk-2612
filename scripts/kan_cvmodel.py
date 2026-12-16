# pip install shap
# ============================================================
# ml_grid_cv.py
#
# Outer 5-fold CV
#
# GridSearchCV:
#   RF
#   GBR
#   SVR
#   Ridge
#   LASSO
#
# Fixed:
#   LR
#   MLP
#
# Compare:
#   without KAN
#   with KAN
# ============================================================

from pathlib import Path
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    KFold,
    GridSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.svm import SVR

from sklearn.neural_network import MLPRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import seaborn as sns
sns.set_context("talk")

import shap
# ============================================================
# 1. Settings
# ============================================================

FILE = "perov1.xlsx"

TARGET = "DirectGap_PBE"

KAN_FEATURE_FILE = "kan_cv_output/kan_oof_features.csv"
#"models_eg/kan_structural_features.csv"


RESULT_DIR = Path(
    "ml_grid_cv_results_fin"
)

PLOT_DIR = (
    RESULT_DIR / "parity_plots"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTER_FOLDS = 5

INNER_FOLDS = 5

RANDOM_STATE = 42


# ============================================================
# 2. KAN features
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
    # "mean_a180",
    # "var_a180",
    "perovskite_probability"
]
KAN_FEATURE_NAMES = [
    f"KAN_pred_{x}"
    for x in KAN_TARGETS
]


# ============================================================
# 3. Load Excel
# ============================================================

df = pd.read_excel(
    FILE
)

print("=" * 80)
print("DATA")
print("=" * 80)

print(
    "Shape:",
    df.shape
)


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
DROP_COLUMNS += ["mean_a180","var_a180"]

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

y = df[
    TARGET
].astype(np.float32)
# ============================================================
# 8. Load KAN features
# ============================================================

kan_df = pd.read_csv(
    KAN_FEATURE_FILE
)

missing = [
    col
    for col in KAN_FEATURE_NAMES
    if col not in kan_df.columns
]

if missing:

    raise ValueError(
        "Missing KAN features:\n"
        + "\n".join(missing)
    )

X_kan = kan_df[
    KAN_FEATURE_NAMES
].astype(np.float32)

X_with_kan = pd.concat(
    [
        X_base.reset_index(drop=True),
        X_kan.reset_index(drop=True)
    ],
    axis=1
)


print(
    "X without KAN:",
    X_base.shape
)

print(
    "X with KAN:",
    X_with_kan.shape
)


# ============================================================
# 9. Models + parameter grids
# ============================================================
# ============================================================
# 9. Models + parameter grids
# ============================================================

models_and_params = [

    # --------------------------------------------------------
    # Linear Regression
    # --------------------------------------------------------

    (
        "LinearRegression",

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LinearRegression()
            )
        ]),

        {}
    ),


    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    (
        "RandomForest",

        RandomForestRegressor(
            random_state=0,
            n_jobs=-1
        ),

        {
            "n_estimators": [
                50,
                100
            ],

            "max_depth": [
                None,
                5,
                10
            ]
        }
    ),


    # --------------------------------------------------------
    # Gradient Boosting
    # --------------------------------------------------------

    (
        "GradientBoosting",

        GradientBoostingRegressor(
            random_state=0
        ),

        {
            "n_estimators": [
                50,
                100
            ],

            "learning_rate": [
                0.05,
                0.1
            ],

            "max_depth": [
                3,
                5
            ]
        }
    ),


    # --------------------------------------------------------
    # Ridge
    # --------------------------------------------------------

    (
        "Ridge",

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                Ridge()
            )
        ]),

        {
            "model__alpha": [
                0.1,
                1.0,
                10.0
            ]
        }
    ),


    # --------------------------------------------------------
    # LASSO
    # --------------------------------------------------------

    (
        "Lasso",

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                Lasso(
                    max_iter=10000
                )
            )
        ]),

        {
            "model__alpha": [
                0.01,
                0.1,
                1.0
            ]
        }
    ),


    # --------------------------------------------------------
    # SVR
    # --------------------------------------------------------

    (
        "SVR",

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                SVR()
            )
        ]),

        {
            "model__kernel": [
                "rbf"
            ],

            "model__C": [
                0.1,
                1,
                10
            ],

            "model__gamma": [
                "scale",
                "auto"
            ]
        }
    ),


    # --------------------------------------------------------
    # MLP
    # --------------------------------------------------------

    (
    "MLP",

    Pipeline([
        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            MLPRegressor(
                hidden_layer_sizes=(100,),
                activation="relu",
                alpha=0.001,
                max_iter=1000,
                random_state=0
            )
        )
    ]),

       {
        # "model__hidden_layer_sizes": [
        #     (50,),
        #     (100,)
        # ],
        # "model__activation": [
        #     "relu"
        # ],
        # "model__alpha": [
        #     0.0001,
        #     0.001
        # ]
    }
)
]
# ============================================================
# 12. Outer CV
# ============================================================

outer_cv = KFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# Results
# ============================================================

fold_results = []

best_params_results = []


# ============================================================
# 13. Outer CV
# ============================================================
CORR_THRESHOLD = 0.1
KAN_FEATURES = KAN_FEATURE_NAMES
for feature_type, X in [

    ("without_KAN", X_base),

    ("with_KAN", X_with_kan)

]:

    print()
    print("=" * 90)
    print(
        "FEATURE TYPE:",
        feature_type
    )
    print("=" * 90)


    for fold, (
        train_idx,
        test_idx
    ) in enumerate(
        outer_cv.split(X),
        start=1
    ):

        print()
        print("=" * 80)
        print(
            f"OUTER FOLD {fold}/{OUTER_FOLDS}"
        )
        print("=" * 80)


        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()

        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        corr = X_train.corrwith(y_train).abs()

        # 通常特徴量のみを削減対象にする
        candidate_features = [
            f for f in X_train.columns
            if f not in KAN_FEATURES
        ]

        selected_base_features = [
            f for f in candidate_features
            if corr[f] >= CORR_THRESHOLD
        ]

        # ---------------------------------------------
        # KAN特徴量は必ず残す
        # ---------------------------------------------

        if feature_type == "with_KAN":

            selected_features = (
                selected_base_features
                + [
                    f for f in KAN_FEATURES
                    if f in X_train.columns
                ]
            )

        else:

            selected_features = selected_base_features


        X_train_selected = X_train[
            selected_features
        ]

        X_test_selected = X_test[
            selected_features
        ]

        print(
            f"Selected features: "
            f"{len(selected_features)}"
        )


        # ====================================================
        # 各モデル
        # ====================================================

        for (
            model_name,
            estimator,
            param_grid
        ) in models_and_params:

            print()
            print(
                f"MODEL: {model_name}"
            )


            # ------------------------------------------------
            # Inner CV
            # ------------------------------------------------

            inner_cv = KFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=RANDOM_STATE
            )


            # ------------------------------------------------
            # GridSearch
            # ------------------------------------------------

            grid = GridSearchCV(

                estimator=estimator,

                param_grid=param_grid,

                cv=inner_cv,

                scoring="neg_root_mean_squared_error",

                n_jobs=-1,

                refit=True,

                verbose=0
            )


            # ------------------------------------------------
            # 学習
            # ------------------------------------------------

            grid.fit(
                X_train_selected,
                y_train
            )


            # ------------------------------------------------
            # 最適モデル
            # ------------------------------------------------

            best_model = (
                grid.best_estimator_
            )


            # ------------------------------------------------
            # Outer test prediction
            # ------------------------------------------------

            y_pred = best_model.predict(
                X_test_selected
            )


            # ------------------------------------------------
            # Metrics
            # ------------------------------------------------

            mae = mean_absolute_error(
                y_test,
                y_pred
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    y_pred
                )
            )

            r2 = r2_score(
                y_test,
                y_pred
            )


            print(
                f"MAE  = {mae:.5f}"
            )

            print(
                f"RMSE = {rmse:.5f}"
            )

            print(
                f"R2   = {r2:.5f}"
            )
            plt.figure(figsize=(6, 6))

            plt.scatter(
                y_test,
                y_pred,
                alpha=0.5
            )

            min_value = min(
                y_test.min(),
                y_pred.min()
            )

            max_value = max(
                y_test.max(),
                y_pred.max()
            )

            plt.plot(
                [min_value, max_value],
                [min_value, max_value],
                "r--",
                label="Ideal"
            )

            plt.xlabel("True Eg")
            plt.ylabel("Predicted Eg")

            # plt.title(
            #     f"{feature_type} - "
            #     f"{model_name} - Fold {fold}"
            # )

            # plt.legend()
            plt.grid(False)

            plt.tight_layout()

            plt.savefig(
                PLOT_DIR
                / f"{feature_type}_{model_name}_fold{fold}.png",
                dpi=300
            )

            plt.close()
            if True:
                try:

                    feature_names = (
                        BASE_FEATURE_COLUMNS
                        if feature_type == "without_KAN"
                        else (
                            BASE_FEATURE_COLUMNS
                            + KAN_FEATURE_NAMES
                        )
                    )

                    explainer = shap.Explainer(
                        best_model.predict,
                        X_test_selected,
                        feature_names=feature_names
                    )

                    shap_values = explainer(
                        X_test_selected
                    )

                    shap.plots.beeswarm(
                        shap_values,
                        max_display=10,
                        show=False
                    )

                    ax = plt.gca()

                    for label in ax.get_yticklabels():
                        label.set_fontsize(20)

                    for label in ax.get_xticklabels():
                        label.set_fontsize(18)

                    plt.tight_layout()

                    plt.savefig(
                        PLOT_DIR
                        / f"{feature_type}_{model_name}_fold{fold}_shap_micro.png",
                        dpi=300,
                        bbox_inches="tight"
                    )

                    plt.close()
                    feature_df = pd.DataFrame({
                        "feature": selected_features,
                        "is_KAN": [
                            f in KAN_FEATURES
                            for f in selected_features
                        ],
                        "correlation_with_Eg": [
                            corr.get(f, np.nan)
                            for f in selected_features
                        ]
                    })
                    # 全ほんとはモデルでなくていい
                    feature_df.to_csv(
                        PLOT_DIR / f"{feature_type}_{model_name}_fold{fold}_selected_features.csv",
                        index=False
                    )

                    prediction_df = pd.DataFrame({
                        "index": y_test.index,
                        "y_true": y_test.values,
                        "y_pred": y_pred,
                        "error": y_pred - y_test.values
                    })


                    prediction_df.to_csv(
                        PLOT_DIR / f"{feature_type}_{model_name}_fold{fold}_predictions.csv",
                        index=False
                    )

                except Exception as e:

                    print(
                        f"Error in SHAP for "
                        f"{feature_type} - "
                        f"{model_name} - "
                        f"Fold {fold}: {e}"
                    )

            print(
                "Best:",
                grid.best_params_
            )
            best_params_results.append({

                "feature_type":
                    feature_type,

                "model":
                    model_name,

                "fold":
                    fold,

                "best_cv_RMSE":
                    -grid.best_score_,

                "best_params":
                    str(grid.best_params_)
            })

            # ------------------------------------------------
            # 保存
            # ------------------------------------------------

            fold_results.append({

                "feature_type":
                    feature_type,

                "model":
                    model_name,

                "fold":
                    fold,

                "N":
                    len(y_test),

                "MAE":
                    mae,

                "RMSE":
                    rmse,

                "R2":
                    r2,

                "best_cv_RMSE":
                    -grid.best_score_,

                "best_params":
                    str(
                        grid.best_params_
                    )
            })

# ============================================================
# 14. DataFrames
# ============================================================

fold_df = pd.DataFrame(
    fold_results
)

params_df = pd.DataFrame(
    best_params_results
)


# ============================================================
# 15. Summary
# ============================================================

summary_df = (
    fold_df
    .groupby(
        [
            "feature_type",
            "model"
        ]
    )
    .agg(
        MAE_mean=(
            "MAE",
            "mean"
        ),

        MAE_std=(
            "MAE",
            "std"
        ),

        RMSE_mean=(
            "RMSE",
            "mean"
        ),

        RMSE_std=(
            "RMSE",
            "std"
        ),

        R2_mean=(
            "R2",
            "mean"
        ),

        R2_std=(
            "R2",
            "std"
        )
    )
    .reset_index()
)


# ============================================================
# 16. Print summary
# ============================================================

print()
print()
print("=" * 110)
print("FINAL 5-FOLD CV SUMMARY")
print("=" * 110)

print(
    summary_df.to_string(
        index=False
    )
)


# ============================================================
# 17. Save results
# ============================================================

fold_df.to_csv(
    RESULT_DIR
    / "fold_results.csv",
    index=False
)

summary_df.to_csv(
    RESULT_DIR
    / "summary_results.csv",
    index=False
)

params_df.to_csv(
    RESULT_DIR
    / "best_params.csv",
    index=False
)


# ============================================================
# 18. Save best parameters in readable text
# ============================================================

with open(
    RESULT_DIR / "best_params.txt",
    "w"
) as f:

    for row in best_params_results:

        f.write(
            f"{row['feature_type']} | "
            f"{row['model']} | "
            f"fold={row['fold']}\n"
        )

        f.write(
            f"    {row['best_params']}\n"
        )


print()
print(
    "Results saved to:",
    RESULT_DIR
)