import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone


# Load dataset
df = pd.read_csv("data/processed/cleaned_car_data.csv")

X = df.drop(
    columns=["selling_price", "name", "torque", "year"],
    errors="ignore"
)

y = df["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Load existing model
original_model = joblib.load("src/best_car_price_model.pkl")


# Different model configurations
experiments = {
    "Current Random Forest": None,

    "Experiment 1": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1
    },

    "Experiment 2": {
        "n_estimators": 100,
        "max_depth": 25,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "random_state": 42,
        "n_jobs": -1
    },

    "Experiment 3": {
        "n_estimators": 100,
        "max_depth": 30,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": -1
    }
}


results = []

for name, params in experiments.items():

    print(f"\nRunning {name}...")

    if params is None:
        model = original_model

    else:
        model = clone(original_model)

        model.set_params(
            model=RandomForestRegressor(**params)
        )

        model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Train R2": r2_score(y_train, train_predictions),
        "Test R2": r2_score(y_test, test_predictions),
        "Train MAE": mean_absolute_error(y_train, train_predictions),
        "Test MAE": mean_absolute_error(y_test, test_predictions),
        "Test RMSE": np.sqrt(
            mean_squared_error(y_test, test_predictions)
        )
    })


# Display comparison
results_df = pd.DataFrame(results)

print("\n\n========== MODEL COMPARISON ==========\n")

print(results_df.round(4).to_string(index=False))