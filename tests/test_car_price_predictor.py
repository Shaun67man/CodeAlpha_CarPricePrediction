"""Unit tests for the Used Car Price Prediction pipeline."""

from __future__ import annotations

from pathlib import Path

from src.car_price_predictor import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    load_car_dataset,
    predict_car_price,
    train_and_evaluate_cars,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_and_engineer_car_dataset() -> None:
    df, info = load_car_dataset(PROJECT_ROOT / "data" / "car data.csv")

    assert info["raw_rows"] == 301
    assert info["duplicates_removed"] == 2
    assert info["clean_rows"] == 299
    assert sum(info["missing_values"].values()) == 0
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["Selling_Price"]:
        assert col in df.columns


def test_train_evaluate_and_predict_car_price() -> None:
    df, info = load_car_dataset(PROJECT_ROOT / "data" / "car data.csv")
    result, _, _, _, _, _ = train_and_evaluate_cars(
        df=df, reference_year=info["reference_year"], test_size=0.2, random_state=42
    )

    assert len(result.metrics_by_model) == 7
    best_metrics = result.metrics_by_model[result.best_model_name]
    assert best_metrics.test_r2 >= 0.90

    pred = predict_car_price(
        result.best_model,
        car_name="city",
        year=2016,
        present_price=9.8,
        driven_kms=32000,
        fuel_type="Petrol",
        selling_type="Dealer",
        transmission="Manual",
        owner=0,
        reference_year=result.reference_year,
    )
    assert 2.0 <= pred <= 12.0
