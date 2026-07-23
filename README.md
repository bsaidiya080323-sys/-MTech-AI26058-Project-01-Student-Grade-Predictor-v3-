# Student Grade Predictor (v3)

A Tkinter desktop application that uses a Scikit-learn **Linear Regression**
model to predict a student's final grade from attendance, quiz average,
assignment average, and midterm marks — flagging at-risk students as an
early-warning system for faculty.

## Features

- **Home Dashboard** — quick stats on dataset, model status, predictions logged, at-risk count
- **Dataset Loader** — import any CSV, or load the bundled synthetic sample dataset
- **Model Training** — trains a Linear Regression model, reports R², MAE, RMSE
- **Student Data Entry** — form to enter a new student's details
- **Grade Prediction** — predicts final marks, letter grade, risk status, and
  personalized recommendations for a single student
- **Risk Analysis** — runs predictions across an entire loaded dataset with
  color-coded, filterable results (green = safe, orange = needs improvement, red = high risk)
- **Prediction History** — every prediction is logged to CSV; searchable, clearable
- **Reports & Charts** — attendance-vs-grade scatter plot and risk distribution bar
  chart (Matplotlib embedded in Tkinter); export risk reports / history to CSV
- **Help / About** — in-app documentation

## Project Structure

```
grade_predictor/
├── app.py                    # Main Tkinter GUI application (entry point)
├── ml_model.py                # GradePredictor class (Linear Regression wrapper)
├── data_manager.py            # Dataset loading, prediction history, search, export
├── utils.py                   # Letter grades, risk categories, recommendations
├── generate_sample_data.py    # Creates a synthetic demo dataset
├── requirements.txt
├── data/
│   └── sample_students.csv    # Bundled synthetic dataset (150 students)
├── models/                    # Saved trained models (.joblib) land here
└── reports/                   # Prediction history & exported CSV reports land here
```

## Setup

1. Make sure you have Python 3.9+ installed (Tkinter ships with the standard
   Python installer on Windows/macOS; on Linux you may need `sudo apt install python3-tk`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Regenerate the sample dataset:
   ```bash
   python generate_sample_data.py
   ```

## Running the App

```bash
python app.py
```

## Using Your Own Dataset

Your CSV must contain these columns (column names are case-sensitive):

| Column               | Description                          |
|----------------------|---------------------------------------|
| `Student_ID`         | Unique identifier                     |
| `Student_Name`       | (optional but recommended)            |
| `Attendance`         | Attendance percentage (0-100)         |
| `Quiz_Average`       | Average quiz score (0-100)            |
| `Assignment_Average` | Average assignment score (0-100)      |
| `Midterm_Marks`      | Midterm exam score (0-100)            |
| `Final_Grade`        | Historical final grade (0-100), used only for training |

Load it via the **Dataset Loader** tab, then train the model on the
**Model Training** tab.

## Risk Categories

| Range     | Category                       |
|-----------|---------------------------------|
| 90–100    | Outstanding                     |
| 80–89     | Excellent                       |
| 70–79     | Good                            |
| 60–69     | Satisfactory                    |
| 50–59     | Needs Improvement                |
| Below 50  | High Risk (Possible Failure)    |

## Notes

- The model retrains from scratch each time you click **Train Model** — this
  is expected behavior for Linear Regression and lets you quickly compare
  accuracy across different datasets or test-split sizes.
- Trained models can be saved/loaded as `.joblib` files so you don't have to
  retrain every session.
- Prediction history accumulates in `reports/prediction_history.csv` across
  sessions until cleared from the **Prediction History** tab.
