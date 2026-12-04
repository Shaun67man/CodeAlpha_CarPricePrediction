# CodeAlpha_CarPricePrediction

**CodeAlpha Data Science Internship — Task 3: Car Price Prediction with Machine Learning**

Predict used vehicle resale prices (`Selling_Price`, in Lakhs INR) from showroom price, vehicle age, mileage, fuel type, transmission, seller type, ownership history, and vehicle segment using Pandas, Scikit-learn, and Matplotlib/Seaborn.

---

## Project Structure

```text
CodeAlpha_CarPricePrediction/
├── data/
│   └── car data.csv                  # Kaggle Used Cars dataset (301 raw -> 299 clean rows)
├── outputs/
│   ├── eda_price_relationships.png   # Price drivers across segment, age, fuel, mileage
│   ├── model_comparison.png          # Test R² & RMSE across 7 regression models
│   ├── actual_vs_predicted.png       # Actual vs. Predicted selling price + residuals
│   ├── feature_importance.png        # Permutation R² importance across features
│   ├── metrics_summary.json          # Structured dataset, CV, test & importance stats
│   └── best_model.pkl                # Serialized best Scikit-learn pipeline
├── src/
│   ├── __init__.py
│   └── car_price_predictor.py        # Cleaning, feature engineering, pipelines, plotting
├── tests/
│   └── test_car_price_predictor.py   # Automated unit tests
├── car_price_prediction.ipynb        # Executed Jupyter notebook with inline visuals
├── main.py                           # CLI entry point
├── requirements.txt
└── README.md
```

---

## Dataset & Preprocessing

- **Source:** [Kaggle Car Price Prediction Dataset (`vijayaadithyanvg/car-price-predictionused-cars`)](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)
- **Cleaning:** Removed `2` exact duplicate rows (`301` raw $\to$ `299` unique records); verified `0` missing values.
- **Feature Engineering:**
  - `Car_Age`: Years since manufacture relative to dataset reference year (`2019`).
  - `Price_x_Age` (`Present_Price * Car_Age`) & `Present_Per_Year` (`Present_Price / Car_Age`): Models proportional depreciation across price tiers (`0.5L` two-wheelers through `36L+` SUVs).
  - `Log_Present_Price` & `Log_Driven_Kms`: Log transforms (`log1p`) reducing right-skewness.
  - `Kms_Per_Year`: Average annual usage intensity (`Driven_kms / Car_Age`).
  - `Vehicle_Segment`: Classified into `Standard Car` (`142`), `Two-Wheeler` (`101`), and `Premium/SUV` (`56`).
- **Pipeline Hygiene:** `StandardScaler` (numeric) and `OneHotEncoder(handle_unknown="ignore")` (categorical) run inside `ColumnTransformer` + `Pipeline`, preventing train/test leakage.

---

## Model Comparison (80/20 Split, 5-Fold CV on Train)

| Model | 5-Fold CV $R^2$ | Test $R^2$ | Test RMSE (Lakhs) | Test MAE (Lakhs) |
| --- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.9633 ± 0.0098** | **0.9447** | **1.1939** | **0.7264** |
| Ridge Regression (`alpha=1.0`) | 0.9621 ± 0.0108 | 0.9289 | 1.3536 | 0.7973 |
| Lasso Regression (`alpha=0.05`) | 0.9592 ± 0.0212 | 0.8952 | 1.6435 | 0.9349 |
| Gradient Boosting (200 trees) | 0.9301 ± 0.0277 | 0.8771 | 1.7794 | 0.8436 |
| Extra Trees (200 trees) | 0.9314 ± 0.0564 | 0.8563 | 1.9247 | 0.9149 |
| Decision Tree (`max_depth=6`) | 0.9133 ± 0.0331 | 0.8243 | 2.1281 | 1.0780 |
| Random Forest (200 trees) | 0.9219 ± 0.0394 | 0.7725 | 2.4214 | 1.1699 |

- **Key Takeaway:** Engineering the depreciation interaction features (`Price_x_Age` and `Present_Per_Year`) raised Ridge/Linear CV $R^2$ from `~0.89` to **`0.963`** and Test $R^2$ from `~0.65` to **`0.9447`**, while permutation importance confirms `Present_Price` (`1.4209`), `Price_x_Age` (`0.4703`), and `Present_Per_Year` (`0.2330`) dominate resale value.

---

## How to Run

```bash
.\.venv\Scripts\Activate.ps1
python main.py
pytest -v
```
