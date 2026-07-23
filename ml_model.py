"""
ml_model.py
Wraps a scikit-learn Linear Regression model for predicting a
student's final grade from attendance, quiz, assignment, and
midterm scores. Handles preprocessing, training, evaluation,
prediction, and persistence (save/load via joblib).
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

FEATURE_COLUMNS = ["Attendance", "Quiz_Average", "Assignment_Average", "Midterm_Marks"]
TARGET_COLUMN = "Final_Grade"


class GradePredictor:
    """Encapsulates training, evaluation, and inference for the grade model."""

    def __init__(self):
        self.model = LinearRegression()
        self.is_trained = False
        self.metrics = {}
        self.trained_on_rows = 0

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    @staticmethod
    def preprocess(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean a raw dataset: verify required columns exist, coerce to
        numeric, drop unusable rows, and clip feature/target ranges
        to a sane 0-100 scale.
        """
        missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
        if missing:
            raise ValueError(
                f"Dataset is missing required column(s): {', '.join(missing)}"
            )

        clean = df.copy()
        cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        for col in cols:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

        before = len(clean)
        clean = clean.dropna(subset=cols)
        dropped = before - len(clean)

        for col in cols:
            clean[col] = clean[col].clip(lower=0, upper=100)

        clean.attrs["dropped_rows"] = dropped
        return clean

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        """
        Train the Linear Regression model on the given dataframe.
        Returns a dict of evaluation metrics (R2, MAE, RMSE) plus
        train/test split sizes.
        """
        clean = self.preprocess(df)

        if len(clean) < 10:
            raise ValueError(
                "Not enough valid rows to train reliably (need at least 10)."
            )

        X = clean[FEATURE_COLUMNS]
        y = clean[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        self.metrics = {
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "dropped_rows": clean.attrs.get("dropped_rows", 0),
            "coefficients": dict(zip(FEATURE_COLUMNS, self.model.coef_.tolist())),
            "intercept": float(self.model.intercept_),
        }
        self.is_trained = True
        self.trained_on_rows = len(clean)
        return self.metrics

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, attendance, quiz_avg, assignment_avg, midterm_marks) -> float:
        """Predict a single student's final marks. Returns a float clipped to [0, 100]."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")

        features = pd.DataFrame(
            [[attendance, quiz_avg, assignment_avg, midterm_marks]],
            columns=FEATURE_COLUMNS,
        )
        prediction = self.model.predict(features)[0]
        return float(np.clip(prediction, 0, 100))

    def predict_batch(self, df: pd.DataFrame) -> pd.Series:
        """Predict final marks for every row of a dataframe containing feature columns."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")
        X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0, 100)
        preds = self.model.predict(X)
        return pd.Series(np.clip(preds, 0, 100), index=df.index)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_model(self, path: str):
        """Persist the trained model + metrics to disk with joblib."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")
        joblib.dump(
            {
                "model": self.model,
                "metrics": self.metrics,
                "trained_on_rows": self.trained_on_rows,
            },
            path,
        )

    def load_model(self, path: str):
        """Load a previously saved model + metrics from disk."""
        payload = joblib.load(path)
        self.model = payload["model"]
        self.metrics = payload.get("metrics", {})
        self.trained_on_rows = payload.get("trained_on_rows", 0)
        self.is_trained = True
