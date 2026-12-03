import pandas as pd
import joblib

from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.base import clone
import numpy as np


# Load dataset
df = pd.read_csv("data/processed/cleaned_car_data.csv")

X = df.drop(
    columns=["selling_price", "name", "torque", "year"],
    errors="ignore"
)

y = df["selling_price"]


# Load trained model
model = joblib.load("src/best_car_price_model.pkl")


# 5-fold cross-validation
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


scoring = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error"
}


print("Running 5-Fold Cross Validation...\n")

results = cross_validate(
    model,
    X,
    y,
    cv=kf,
    scoring=scoring,
    return_train_score=True,
    n_jobs=1
)


# Display results
print("========== CROSS VALIDATION RESULTS ==========\n")

for i in range(5):

    print(f"Fold {i + 1}")
    print(f"Train R2: {results['train_r2'][i]:.4f}")
    print(f"Test R2:  {results['test_r2'][i]:.4f}")
    print(f"Test MAE: ₹{-results['test_mae'][i]:,.2f}")
    print(f"Test RMSE: ₹{-results['test_rmse'][i]:,.2f}")
    print()


# Average results
print("========== AVERAGE RESULTS ==========\n")

print(
    f"Average Train R2: "
    f"{results['train_r2'].mean():.4f}"
)

print(
    f"Average Test R2: "
    f"{results['test_r2'].mean():.4f}"
)

print(
    f"Average Test MAE: "
    f"₹{-results['test_mae'].mean():,.2f}"
)

print(
    f"Average Test RMSE: "
    f"₹{-results['test_rmse'].mean():,.2f}"
)

print(
    f"Test R2 Standard Deviation: "
    f"{results['test_r2'].std():.4f}"
)