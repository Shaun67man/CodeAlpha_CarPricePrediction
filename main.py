"""CLI runner for Used Car Price Prediction (CodeAlpha Task 3)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from src.car_price_predictor import (
    generate_car_plots,
    load_car_dataset,
    predict_car_price,
    save_car_summary,
    train_and_evaluate_cars,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and visualize Used Car Price Prediction models."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to car data.csv (defaults to data/car data.csv).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for testing (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    csv_path = args.csv if args.csv is not None else project_root / "data" / "car data.csv"
    output_dir = project_root / "outputs"

    df, cleaning_info = load_car_dataset(csv_path)
    print("=== Used Car Price Prediction (CodeAlpha Task 3) ===")
    print(
        f"Rows: {cleaning_info['raw_rows']} raw -> "
        f"{cleaning_info['duplicates_removed']} duplicates removed -> "
        f"{cleaning_info['clean_rows']} clean"
    )
    print(f"Segments: {cleaning_info['segment_distribution']}")
    print(f"Fuel types: {cleaning_info['fuel_distribution']}")

    result, _, _, _, y_test, y_pred_best = train_and_evaluate_cars(
        df=df,
        reference_year=cleaning_info["reference_year"],
        test_size=args.test_size,
        random_state=args.seed,
    )

    print(f"\nSplit -> Train: {result.train_size} | Test: {result.test_size}")
    print("\n--- Regression Model Comparison ---")
    header = f"{'Model':<32} | {'CV R2':<16} | {'Test R2':<8} | {'Test RMSE':<9} | {'Test MAE':<8}"
    print(header)
    print("-" * len(header))
    for name, m in result.metrics_by_model.items():
        cv_str = f"{m.cv_mean_r2:.4f} ± {m.cv_std_r2:.4f}"
        print(
            f"{name:<32} | {cv_str:<16} | {m.test_r2:<8.4f} | "
            f"{m.test_rmse:<9.4f} | {m.test_mae:<8.4f}"
        )

    print(f"\nSelected Best Model: {result.best_model_name}")
    print("Top Permutation Feature Importances:", result.feature_importances)

    plots = generate_car_plots(
        df=df,
        result=result,
        y_test=y_test,
        y_pred_best=y_pred_best,
        output_dir=output_dir,
    )
    save_car_summary(cleaning_info, result, output_dir / "metrics_summary.json")

    model_path = output_dir / "best_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(
            {"model": result.best_model, "reference_year": result.reference_year},
            f,
        )

    print("\nSaved artifacts:")
    for p in plots + [output_dir / "metrics_summary.json", model_path]:
        print(f"  - {p.relative_to(project_root)}")

    print("\n--- Sample Predictions (Selling Price in Lakhs) ---")
    examples = [
        ("city", 2016, 9.8, 32000, "Petrol", "Dealer", "Manual", 0),
        ("fortuner", 2015, 30.0, 45000, "Diesel", "Dealer", "Automatic", 0),
        ("Royal Enfield Classic 350", 2017, 1.5, 12000, "Petrol", "Individual", "Manual", 0),
    ]
    for spec in examples:
        price = predict_car_price(
            result.best_model, *spec, reference_year=result.reference_year
        )
        print(f"  {spec[0]} ({spec[1]}, {spec[4]}, Present={spec[2]}L, {spec[3]}km) -> {price:.2f} Lakhs")


if __name__ == "__main__":
    main()
