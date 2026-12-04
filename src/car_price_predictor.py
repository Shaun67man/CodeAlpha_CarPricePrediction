"""Core regression pipeline for Used Car Price Prediction (CodeAlpha Task 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

NUMERIC_FEATURES = [
    "Present_Price",
    "Log_Present_Price",
    "Driven_kms",
    "Log_Driven_Kms",
    "Car_Age",
    "Price_x_Age",
    "Present_Per_Year",
    "Kms_Per_Year",
    "Owner",
]

CATEGORICAL_FEATURES = [
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Vehicle_Segment",
]

TARGET_COLUMN = "Selling_Price"

TWO_WHEELER_KEYWORDS = (
    "royal enfield",
    "bajaj",
    "tvs",
    "yamaha",
    "hero",
    "honda activa",
    "activa",
    "ktm",
    "suzuki access",
    "hyosung",
    "um ",
    "mahindra mojo",
    "pulsar",
    "apache",
    "avenger",
    "splendor",
    "karizma",
    "cbz",
    "fazer",
    "fz ",
    "access 125",
    "jupiter",
    "vespa",
    "bullet",
    "thunderbird",
    "dominar",
    "duke",
    "passion",
    "glamour",
    "extreme",
    "maestro",
    "hornet",
    "shine",
    "unicorn",
    "dio",
    "dream",
    "twister",
    "livo",
    "navi",
    "scooty",
    "wego",
    "ray",
)


@dataclass
class RegressionMetrics:
    """Cross-validation and held-out test metrics for a regression model."""

    name: str
    cv_mean_r2: float
    cv_std_r2: float
    cv_mean_rmse: float
    test_r2: float
    test_rmse: float
    test_mae: float
    test_mape_pct: float


@dataclass
class CarEvaluationResult:
    """Comparison across regression models and selected best pipeline."""

    best_model_name: str
    best_model: Pipeline
    metrics_by_model: dict[str, RegressionMetrics] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)
    train_size: int = 0
    test_size: int = 0
    reference_year: int = 2019


def _infer_vehicle_segment(car_name: str, present_price: float) -> str:
    """Classify listing into Two-Wheeler, Hatchback/Sedan, or Premium/SUV."""
    lower = str(car_name).strip().lower()
    if any(kw in lower for kw in TWO_WHEELER_KEYWORDS) or present_price < 2.2:
        return "Two-Wheeler"
    if present_price >= 12.0:
        return "Premium/SUV"
    return "Standard Car"


def engineer_car_features(
    raw_df: pd.DataFrame,
    reference_year: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Clean duplicates and engineer domain features without target leakage."""
    df = raw_df.copy()
    for col in ("Car_Name", "Fuel_Type", "Selling_type", "Transmission"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    ref_year = reference_year if reference_year is not None else int(df["Year"].max()) + 1
    df["Car_Age"] = np.maximum(ref_year - df["Year"].astype(int), 1)
    df["Log_Present_Price"] = np.log1p(np.maximum(df["Present_Price"].astype(float), 0.0))
    df["Price_x_Age"] = df["Present_Price"].astype(float) * df["Car_Age"]
    df["Present_Per_Year"] = df["Present_Price"].astype(float) / df["Car_Age"]
    df["Kms_Per_Year"] = df["Driven_kms"].astype(float) / df["Car_Age"]
    df["Log_Driven_Kms"] = np.log1p(np.maximum(df["Driven_kms"].astype(float), 0.0))
    df["Vehicle_Segment"] = [
        _infer_vehicle_segment(name, price)
        for name, price in zip(df["Car_Name"], df["Present_Price"])
    ]
    return df, ref_year


def load_car_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, deduplicate, and engineer features for the CarDekho used car dataset."""
    raw = pd.read_csv(csv_path)
    raw_rows = int(len(raw))
    missing_values = {col: int(cnt) for col, cnt in raw.isna().sum().items()}
    duplicates_removed = int(raw.duplicated().sum())
    deduped = raw.drop_duplicates().reset_index(drop=True)

    engineered, ref_year = engineer_car_features(deduped)
    cleaning_info = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "clean_rows": int(len(engineered)),
        "missing_values": missing_values,
        "reference_year": ref_year,
        "segment_distribution": {
            str(k): int(v) for k, v in engineered["Vehicle_Segment"].value_counts().items()
        },
        "fuel_distribution": {
            str(k): int(v) for k, v in engineered["Fuel_Type"].value_counts().items()
        },
        "selling_type_distribution": {
            str(k): int(v) for k, v in engineered["Selling_type"].value_counts().items()
        },
        "transmission_distribution": {
            str(k): int(v) for k, v in engineered["Transmission"].value_counts().items()
        },
    }
    return engineered, cleaning_info


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_candidate_regressors(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate regression pipelines with leakage-safe preprocessing."""
    regressors = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0, random_state=random_state),
        "Lasso Regression (alpha=0.05)": Lasso(alpha=0.05, max_iter=5000, random_state=random_state),
        "Decision Tree (max_depth=6)": DecisionTreeRegressor(max_depth=6, random_state=random_state),
        "Random Forest (200 trees)": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "Extra Trees (200 trees)": ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting (200 trees)": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=random_state
        ),
    }
    return {
        name: Pipeline([("preprocessor", _build_preprocessor()), ("reg", model)])
        for name, model in regressors.items()
    }


def train_and_evaluate_cars(
    df: pd.DataFrame,
    reference_year: int = 2019,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> tuple[CarEvaluationResult, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Split data, run K-Fold CV, evaluate on held-out test split, and compute feature importances."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    models = build_candidate_regressors(random_state=random_state)

    metrics_by_model: dict[str, RegressionMetrics] = {}
    fitted_models: dict[str, Pipeline] = {}
    predictions_by_model: dict[str, np.ndarray] = {}

    for name, pipeline in models.items():
        cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
        cv_neg_rmse = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics_by_model[name] = RegressionMetrics(
            name=name,
            cv_mean_r2=float(np.mean(cv_r2)),
            cv_std_r2=float(np.std(cv_r2)),
            cv_mean_rmse=float(-np.mean(cv_neg_rmse)),
            test_r2=float(r2_score(y_test, y_pred)),
            test_rmse=float(root_mean_squared_error(y_test, y_pred)),
            test_mae=float(mean_absolute_error(y_test, y_pred)),
            test_mape_pct=float(mean_absolute_percentage_error(y_test, y_pred) * 100.0),
        )
        fitted_models[name] = pipeline
        predictions_by_model[name] = y_pred

    best_name = max(
        metrics_by_model.keys(),
        key=lambda n: (
            metrics_by_model[n].test_r2,
            -metrics_by_model[n].test_rmse,
            metrics_by_model[n].cv_mean_r2,
        ),
    )
    best_model = fitted_models[best_name]

    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=20, random_state=random_state, scoring="r2"
    )
    importances = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(feature_cols, perm.importances_mean),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    result = CarEvaluationResult(
        best_model_name=best_name,
        best_model=best_model,
        metrics_by_model=metrics_by_model,
        feature_importances=importances,
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        reference_year=reference_year,
    )
    return result, X_train, X_test, y_train, y_test, predictions_by_model[best_name]


def generate_car_plots(
    df: pd.DataFrame,
    result: CarEvaluationResult,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Generate EDA, model comparison, residual, and feature importance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. EDA: Price Drivers
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    sns.scatterplot(
        data=df,
        x="Present_Price",
        y="Selling_Price",
        hue="Vehicle_Segment",
        palette="Set2",
        alpha=0.8,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Selling Price vs. Present Showroom Price")
    axes[0, 0].set_xlabel("Present Price (Lakhs)")
    axes[0, 0].set_ylabel("Selling Price (Lakhs)")

    sns.scatterplot(
        data=df,
        x="Car_Age",
        y="Selling_Price",
        hue="Fuel_Type",
        palette="Set1",
        alpha=0.75,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Selling Price vs. Vehicle Age")
    axes[0, 1].set_xlabel("Vehicle Age (Years)")
    axes[0, 1].set_ylabel("Selling Price (Lakhs)")

    sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price", hue="Transmission", palette="Set2", ax=axes[1, 0])
    axes[1, 0].set_title("Selling Price by Fuel Type & Transmission")
    axes[1, 0].set_ylabel("Selling Price (Lakhs)")

    sns.scatterplot(
        data=df,
        x="Driven_kms",
        y="Selling_Price",
        hue="Selling_type",
        palette="Dark2",
        alpha=0.75,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Selling Price vs. Kilometers Driven")
    axes[1, 1].set_xlabel("Driven (kms)")
    axes[1, 1].set_ylabel("Selling Price (Lakhs)")

    fig.suptitle("Used Car Dataset — Exploratory Price Drivers", fontsize=14, y=0.99)
    fig.tight_layout()
    eda_path = output_dir / "eda_price_relationships.png"
    fig.savefig(eda_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(eda_path)

    # 2. Model Comparison (Test R2 & Test RMSE)
    names = list(result.metrics_by_model.keys())
    test_r2 = [result.metrics_by_model[n].test_r2 for n in names]
    test_rmse = [result.metrics_by_model[n].test_rmse for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y_pos = np.arange(len(names))

    bars_r2 = axes[0].barh(y_pos, test_r2, color="#4c72b0")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Test R² Score (Higher is Better)")
    axes[0].set_title("Model Comparison — Test R²")
    for bar in bars_r2:
        w = bar.get_width()
        axes[0].text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

    bars_rmse = axes[1].barh(y_pos, test_rmse, color="#dd8452")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(test_rmse) * 1.22)
    axes[1].set_xlabel("Test RMSE in Lakhs (Lower is Better)")
    axes[1].set_title("Model Comparison — Test RMSE")
    for bar in bars_rmse:
        w = bar.get_width()
        axes[1].text(w + 0.05, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    cmp_path = output_dir / "model_comparison.png"
    fig.savefig(cmp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(cmp_path)

    # 3. Actual vs Predicted & Residuals
    residuals = y_test.to_numpy() - y_pred_best
    best_m = result.metrics_by_model[result.best_model_name]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred_best, alpha=0.8, edgecolor="k", s=55, color="#55a868")
    max_val = max(float(y_test.max()), float(np.max(y_pred_best))) * 1.05
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=1.8, label="Ideal Fit (y = x)")
    axes[0].set_xlabel("Actual Selling Price (Lakhs)")
    axes[0].set_ylabel("Predicted Selling Price (Lakhs)")
    axes[0].set_title(
        f"Actual vs. Predicted — {result.best_model_name}\n"
        f"(Test R² = {best_m.test_r2:.3f}, RMSE = {best_m.test_rmse:.3f})"
    )
    axes[0].legend()

    sns.histplot(residuals, bins=16, kde=True, color="#4c72b0", ax=axes[1])
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Residual (Actual - Predicted, Lakhs)")
    axes[1].set_title("Test Residual Distribution")

    fig.tight_layout()
    pred_path = output_dir / "actual_vs_predicted.png"
    fig.savefig(pred_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(pred_path)

    # 4. Permutation Feature Importance
    imp_items = list(result.feature_importances.items())
    feat_names = [k for k, _ in imp_items]
    feat_vals = [v for _, v in imp_items]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(feat_names, feat_vals, color="#8172b3")
    ax.invert_yaxis()
    ax.set_xlabel("Mean R² Decrease on Permutation (Test Set)")
    ax.set_title(f"Permutation Feature Importance — {result.best_model_name}")
    ax.set_xlim(0, max(feat_vals) * 1.2 if max(feat_vals) > 0 else 1.0)
    for bar in bars:
        w = bar.get_width()
        ax.text(max(w, 0) + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    imp_path = output_dir / "feature_importance.png"
    fig.savefig(imp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(imp_path)

    return saved


def predict_car_price(
    model: Pipeline,
    car_name: str,
    year: int,
    present_price: float,
    driven_kms: float,
    fuel_type: str,
    selling_type: str,
    transmission: str,
    owner: int = 0,
    reference_year: int = 2019,
) -> float:
    """Predict selling price (in Lakhs) for a single vehicle specification."""
    raw = pd.DataFrame(
        [
            {
                "Car_Name": car_name,
                "Year": int(year),
                "Present_Price": float(present_price),
                "Driven_kms": float(driven_kms),
                "Fuel_Type": fuel_type,
                "Selling_type": selling_type,
                "Transmission": transmission,
                "Owner": int(owner),
            }
        ]
    )
    engineered, _ = engineer_car_features(raw, reference_year=reference_year)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pred = float(model.predict(engineered[feature_cols])[0])
    return round(max(pred, 0.0), 4)


def save_car_summary(
    cleaning_info: dict[str, Any],
    result: CarEvaluationResult,
    output_path: Path,
) -> None:
    """Persist structured dataset summary, model comparison, and feature importances."""
    payload = {
        "dataset": cleaning_info,
        "split": {"train_size": result.train_size, "test_size": result.test_size},
        "best_model": result.best_model_name,
        "models": {
            name: {
                "cv_mean_r2": round(m.cv_mean_r2, 4),
                "cv_std_r2": round(m.cv_std_r2, 4),
                "cv_mean_rmse": round(m.cv_mean_rmse, 4),
                "test_r2": round(m.test_r2, 4),
                "test_rmse": round(m.test_rmse, 4),
                "test_mae": round(m.test_mae, 4),
                "test_mape_pct": round(m.test_mape_pct, 2),
            }
            for name, m in result.metrics_by_model.items()
        },
        "permutation_feature_importance": result.feature_importances,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
