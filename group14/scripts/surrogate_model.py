from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("group14/data/master/runs_master_v3.csv")
OUTPUT = Path("surrogate_results")
OUTPUT.mkdir(exist_ok=True)
FEATURES = ["learning_rate", "batch_size", "cpu_model"]
TARGET = "eval_success_rate"
NUMERIC_COLUMNS = ["learning_rate", "batch_size", TARGET]


# Load the master CSV, clean padding, and print the total run count.
def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str).fillna("")
    frame.columns = [column.strip() for column in frame.columns]

    for column in frame.columns:
        frame[column] = frame[column].str.strip()

    print("Total training runs:", len(frame))
    return frame


# Keep only rows marked as usable for reward modelling.
def filter_reward_rows(frame: pd.DataFrame) -> pd.DataFrame:
    frame["use_for_reward"] = (
        frame["use_for_reward"].astype(str).str.lower() == "true"
    )
    return frame[frame["use_for_reward"]].copy()


# Convert numeric columns and build the inputs used by the models.
def prepare_data(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], pd.Series]:
    features = list(FEATURES)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=[TARGET, "learning_rate", "batch_size"])

    if "cpu_model" not in frame.columns:
        features.remove("cpu_model")

    X = frame[features]
    y = frame[TARGET]
    groups = (
        frame["learning_rate"].astype(str)
        + "_"
        + frame["batch_size"].astype(str)
    )
    print("Eligible runs:", len(frame))
    return X, y, features, groups


# Split rows with the original grouped hold-out.
def split_data(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if groups.nunique() < 2:
        raise ValueError("Not enough distinct configurations for a split.")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=42
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
    )


# Build the shared preprocessing steps.
def build_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric_features = [c for c in features if c != "cpu_model"]
    categorical_features = [c for c in features if c == "cpu_model"]
    return ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]),
            categorical_features
        )
    ])


# Define the formal Strategy interface for surrogate models.
class ModelStrategy(ABC):
    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None

    # Return the display name of the model.
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    # Create the sklearn estimator used by this strategy.
    @abstractmethod
    def create_estimator(self) -> BaseEstimator:
        raise NotImplementedError

    # Fit preprocessing and the estimator on the training rows.
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessor: ColumnTransformer,
    ) -> Pipeline:
        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", self.create_estimator()),
        ])
        self.pipeline.fit(X_train, y_train)
        return self.pipeline

    # Predict target values with the fitted pipeline.
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X_test)

    # Compute MAE, RMSE, and R2 for the predictions.
    def score(
        self, y_test: pd.Series, predicted: np.ndarray
    ) -> dict[str, float | str]:
        return {
            "model": self.name,
            "MAE": mean_absolute_error(y_test, predicted),
            "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
            "R2": r2_score(y_test, predicted),
        }


# Use the mean target value as a baseline strategy.
class DummyBaselineStrategy(ModelStrategy):
    # Return the display name of the dummy baseline.
    @property
    def name(self) -> str:
        return "Dummy baseline"

    # Create the dummy regressor.
    def create_estimator(self) -> BaseEstimator:
        return DummyRegressor(strategy="mean")


# Use regularized linear regression as a strategy.
class RidgeRegressionStrategy(ModelStrategy):
    # Return the display name of the ridge model.
    @property
    def name(self) -> str:
        return "Ridge Regression"

    # Create the ridge regressor.
    def create_estimator(self) -> BaseEstimator:
        return Ridge(alpha=1.0)


# Use an ensemble of regression trees as a strategy.
class RandomForestStrategy(ModelStrategy):
    # Return the display name of the random forest.
    @property
    def name(self) -> str:
        return "Random Forest"

    # Create the random forest regressor.
    def create_estimator(self) -> BaseEstimator:
        return RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42
        )


# Create the strategy list used by the experiment.
def build_strategies() -> list[ModelStrategy]:
    return [
        DummyBaselineStrategy(),
        RidgeRegressionStrategy(),
        RandomForestStrategy(),
    ]


# Fit and score every model strategy.
def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    strategies: list[ModelStrategy],
) -> tuple[
    dict[str, tuple[Pipeline, np.ndarray]],
    pd.DataFrame,
]:
    results = []
    predictions: dict[str, tuple[Pipeline, np.ndarray]] = {}

    for strategy in strategies:
        pipeline = strategy.fit(X_train, y_train, preprocessor)
        predicted = strategy.predict(X_test)
        predictions[strategy.name] = (pipeline, predicted)
        results.append(strategy.score(y_test, predicted))

    return predictions, pd.DataFrame(results).sort_values("MAE")


# Print the sorted model comparison table.
def print_results(results_df: pd.DataFrame) -> None:
    print("\nModel comparison:")
    print(results_df.to_string(index=False))


# Write the model comparison table to CSV.
def save_results(results_df: pd.DataFrame) -> None:
    results_df.to_csv(
        OUTPUT / "model_comparison.csv", index=False
    )


# Save the actual-versus-predicted scatter plot.
def save_prediction_plot(
    y_test: pd.Series,
    predictions: dict[str, tuple[Pipeline, np.ndarray]],
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, (_, predicted) in predictions.items():
        ax.scatter(
            y_test, predicted,
            alpha=0.65, label=name
        )

    lower = min(y_test.min(), min(
        p.min() for _, p in predictions.values()
    ))
    upper = max(y_test.max(), max(
        p.max() for _, p in predictions.values()
    ))

    ax.plot([lower, upper], [lower, upper], "--",
            label="Perfect prediction")

    ax.set_xlabel("Actual success rate")
    ax.set_ylabel("Predicted success rate")
    ax.set_title("Surrogate Model: Predicted vs Actual")
    ax.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "predicted_vs_actual.png",
        dpi=200
    )
    plt.close()


# Refit the random forest on all rows and save it.
def save_final_model(
    predictions: dict[str, tuple[Pipeline, np.ndarray]],
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    rf_pipeline = predictions["Random Forest"][0]
    rf_pipeline.fit(X, y)
    joblib.dump(
        rf_pipeline,
        OUTPUT / "pushblock_surrogate.joblib"
    )


# Run the surrogate modelling pipeline.
def main() -> None:
    frame = load_data(DATA_PATH)
    usable = filter_reward_rows(frame)
    X, y, features, groups = prepare_data(usable)
    X_train, X_test, y_train, y_test = split_data(X, y, groups)
    preprocessor = build_preprocessor(features)
    strategies = build_strategies()
    predictions, results_df = evaluate_models(
        X_train, X_test, y_train, y_test, preprocessor, strategies
    )

    print_results(results_df)
    save_results(results_df)
    save_prediction_plot(y_test, predictions)
    save_final_model(predictions, X, y)
    print("\nSaved model and results to:", OUTPUT)


if __name__ == "__main__":
    main()
