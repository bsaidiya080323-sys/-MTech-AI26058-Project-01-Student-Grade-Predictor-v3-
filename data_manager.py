"""
data_manager.py
Handles all file I/O for the application: loading student datasets,
appending/reading prediction history, searching records, and
exporting reports to CSV.
"""

import os
import pandas as pd
from datetime import datetime

REQUIRED_DATASET_COLUMNS = [
    "Student_ID",
    "Attendance",
    "Quiz_Average",
    "Assignment_Average",
    "Midterm_Marks",
    "Final_Grade",
]

HISTORY_COLUMNS = [
    "Timestamp",
    "Student_ID",
    "Student_Name",
    "Attendance",
    "Quiz_Average",
    "Assignment_Average",
    "Midterm_Marks",
    "Predicted_Marks",
    "Letter_Grade",
    "Risk_Category",
]


class DataManager:
    def __init__(self, history_path="reports/prediction_history.csv"):
        self.history_path = history_path
        self.dataset = None
        self.dataset_path = None

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------
    def load_dataset(self, path: str) -> pd.DataFrame:
        """Load a CSV dataset and validate its columns."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_DATASET_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                "Dataset is missing required column(s): " + ", ".join(missing) +
                f"\nExpected columns: {REQUIRED_DATASET_COLUMNS}"
            )

        self.dataset = df
        self.dataset_path = path
        return df

    # ------------------------------------------------------------------
    # Prediction history
    # ------------------------------------------------------------------
    def save_prediction(self, record: dict):
        """
        Append a single prediction record to the history CSV.
        `record` should contain keys matching HISTORY_COLUMNS
        (Timestamp is auto-filled if absent).
        """
        os.makedirs(os.path.dirname(self.history_path) or ".", exist_ok=True)
        record = dict(record)
        record.setdefault("Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        row = {col: record.get(col, "") for col in HISTORY_COLUMNS}
        row_df = pd.DataFrame([row], columns=HISTORY_COLUMNS)

        file_exists = os.path.exists(self.history_path)
        row_df.to_csv(
            self.history_path,
            mode="a",
            header=not file_exists,
            index=False,
        )

    def load_history(self) -> pd.DataFrame:
        """Return the full prediction history as a DataFrame (empty if none exists yet)."""
        if not os.path.exists(self.history_path):
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        return pd.read_csv(self.history_path)

    def clear_history(self):
        """Delete the prediction history file."""
        if os.path.exists(self.history_path):
            os.remove(self.history_path)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    @staticmethod
    def search(df: pd.DataFrame, query: str, columns=None) -> pd.DataFrame:
        """Case-insensitive substring search across given columns (or all string columns)."""
        if df is None or df.empty or not query:
            return df
        query = str(query).strip().lower()
        if columns is None:
            columns = df.columns

        mask = pd.Series(False, index=df.index)
        for col in columns:
            if col in df.columns:
                mask = mask | df[col].astype(str).str.lower().str.contains(query, na=False)
        return df[mask]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    @staticmethod
    def export_csv(df: pd.DataFrame, path: str):
        """Export a dataframe to CSV, creating parent directories if needed."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_csv(path, index=False)
