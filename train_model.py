import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

FEATURE_COLS = [
    "queue_len",
    "mean_bt",
    "median_bt",
    "std_bt",
    "min_bt",
    "max_bt",
    "avg_priority",
    "vm_util",
]


def main():
    # 1. Load labeled dataset
    df = pd.read_csv("training_data.csv")
    X = df[FEATURE_COLS]
    y = df["optimal_tq"]

    # 2. 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Define candidate regression models (Objective 3)
    models = {
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
        ),
    }

    print(f"Loaded {len(df)} samples | Train: {len(X_train)} | Test: {len(X_test)}\n")
    print(f"{'Model':<20} {'R2':>8} {'MAE':>8} {'RMSE':>8}")
    print("-" * 48)

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"{name:<20} {r2:>8.3f} {mae:>8.2f} {rmse:>8.2f}")
        trained_models[name] = model

    # 4. 5-fold cross-validation on Gradient Boosting
    gb_model = trained_models["Gradient Boosting"]
    cv_scores = cross_val_score(gb_model, X, y, cv=5, scoring="r2")
    print(f"\nGradient Boosting 5-Fold CV R2: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    # 5. Save the trained model for Step 5
    with open("ml_arr_model.pkl", "wb") as f:
        pickle.dump(gb_model, f)
    print("\nSaved trained model to ml_arr_model.pkl")

    # 6. Show feature importances so you know what the model relies on most
    print("\nFeature Importances (Gradient Boosting):")
    for col, imp in sorted(zip(FEATURE_COLS, gb_model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {col:<14}: {imp:.3f}")


if __name__ == "__main__":
    main()
