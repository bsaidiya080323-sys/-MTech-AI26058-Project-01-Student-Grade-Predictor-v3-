"""
app.py
Student Grade Predictor (v3) - Main Application

A Tkinter desktop application that uses a Scikit-learn Linear
Regression model to predict students' final grades from attendance,
quiz, assignment, and midterm performance, flagging at-risk students
as an early-warning system for faculty.

Run: python app.py
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ml_model import GradePredictor, FEATURE_COLUMNS
from data_manager import DataManager, REQUIRED_DATASET_COLUMNS
from utils import (
    get_letter_grade,
    get_risk_category,
    get_recommendations,
    is_at_risk,
    risk_color,
    clamp,
)

APP_TITLE = "Student Grade Predictor (v3) — Early Warning System"
MODEL_PATH = "models/grade_model.joblib"
HISTORY_PATH = "reports/prediction_history.csv"

BG_COLOR = "#f4f6f8"
HEADER_COLOR = "#1f3b57"
ACCENT_COLOR = "#2e7d32"


class GradePredictorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x760")
        self.minsize(1000, 650)
        self.configure(bg=BG_COLOR)

        # Shared application state
        self.data_manager = DataManager(history_path=HISTORY_PATH)
        self.predictor = GradePredictor()
        self.dataset: pd.DataFrame | None = None
        self.dataset_path_var = tk.StringVar(value="No dataset loaded")
        self.model_status_var = tk.StringVar(value="Model not trained")

        self._build_style()
        self._build_layout()

        # Try to auto-load a previously trained model, if present
        if os.path.exists(MODEL_PATH):
            try:
                self.predictor.load_model(MODEL_PATH)
                self.model_status_var.set(
                    f"Model loaded from disk (trained on {self.predictor.trained_on_rows} rows)"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Layout / styling
    # ------------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook.Tab", padding=(14, 8), font=("Segoe UI", 10, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 18, "bold"), foreground=HEADER_COLOR)
        style.configure("SubHeader.TLabel", font=("Segoe UI", 11, "bold"), foreground=HEADER_COLOR)
        style.configure("Card.TFrame", background="white", relief="flat")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.configure("Treeview", rowheight=24, font=("Segoe UI", 9))

    def _build_layout(self):
        header = tk.Frame(self, bg=HEADER_COLOR, height=60)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        tk.Label(
            header, text="🎓 Student Grade Predictor (v3)", bg=HEADER_COLOR,
            fg="white", font=("Segoe UI", 16, "bold"), padx=16,
        ).pack(side="left", pady=10)
        tk.Label(
            header, text="Early Warning System for Academic Risk", bg=HEADER_COLOR,
            fg="#c9d6e3", font=("Segoe UI", 10, "italic"),
        ).pack(side="left")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # Build tabs (each method both creates the frame AND adds it to notebook)
        self._build_dashboard_tab()
        self._build_dataset_tab()
        self._build_training_tab()
        self._build_entry_tab()
        self._build_prediction_tab()
        self._build_risk_tab()
        self._build_history_tab()
        self._build_reports_tab()
        self._build_help_tab()

        status_bar = tk.Frame(self, bg="#e0e0e0", height=26)
        status_bar.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(status_bar, textvariable=self.status_var, bg="#e0e0e0",
                 anchor="w", font=("Segoe UI", 9)).pack(fill="x", padx=10)

    def set_status(self, msg):
        self.status_var.set(msg)

    # ==================================================================
    # TAB 1: Home Dashboard
    # ==================================================================
    def _build_dashboard_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🏠 Dashboard")

        ttk.Label(tab, text="Welcome to the Grade Predictor Dashboard", style="Header.TLabel").pack(
            anchor="w", padx=20, pady=(20, 10)
        )
        ttk.Label(
            tab,
            text="Use the tabs above to load data, train the model, enter students, "
                 "and review predictions & risk analysis.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=(0, 20))

        cards_frame = ttk.Frame(tab)
        cards_frame.pack(fill="x", padx=20)

        self.dash_dataset_card = self._make_stat_card(cards_frame, "Dataset", "No dataset loaded")
        self.dash_model_card = self._make_stat_card(cards_frame, "Model Status", "Not trained")
        self.dash_history_card = self._make_stat_card(cards_frame, "Predictions Logged", "0")
        self.dash_risk_card = self._make_stat_card(cards_frame, "At-Risk (last dataset)", "0")

        for i in range(4):
            cards_frame.columnconfigure(i, weight=1)

        ttk.Label(tab, text="Quick Start Guide", style="SubHeader.TLabel").pack(
            anchor="w", padx=20, pady=(30, 5)
        )
        guide = (
            "1. Go to 'Dataset Loader' and import a CSV of student records.\n"
            "2. Go to 'Model Training' and train the Linear Regression model.\n"
            "3. Use 'Student Data Entry' + 'Grade Prediction' to predict individual students.\n"
            "4. Check 'Risk Analysis' to see all at-risk students color-coded.\n"
            "5. Review 'Prediction History' and export 'Reports and Charts' as needed."
        )
        ttk.Label(tab, text=guide, font=("Segoe UI", 10), justify="left").pack(
            anchor="w", padx=20
        )

        refresh_btn = ttk.Button(tab, text="🔄 Refresh Dashboard", command=self.refresh_dashboard)
        refresh_btn.pack(anchor="w", padx=20, pady=20)

    def _make_stat_card(self, parent, title, value):
        frame = tk.Frame(parent, bg="white", bd=1, relief="solid")
        frame.grid(row=0, column=len(parent.grid_slaves(row=0)), sticky="nsew", padx=8, pady=8, ipadx=10, ipady=10)
        tk.Label(frame, text=title, bg="white", font=("Segoe UI", 9, "bold"), fg="#555").pack(anchor="w", padx=10, pady=(8, 0))
        value_label = tk.Label(frame, text=value, bg="white", font=("Segoe UI", 14, "bold"), fg=HEADER_COLOR)
        value_label.pack(anchor="w", padx=10, pady=(2, 8))
        frame.value_label = value_label
        return frame

    def refresh_dashboard(self):
        if self.dataset is not None:
            self.dash_dataset_card.value_label.config(
                text=f"{len(self.dataset)} students loaded"
            )
        else:
            self.dash_dataset_card.value_label.config(text="No dataset loaded")

        if self.predictor.is_trained:
            r2 = self.predictor.metrics.get("r2", 0)
            self.dash_model_card.value_label.config(text=f"Trained (R²={r2:.2f})")
        else:
            self.dash_model_card.value_label.config(text="Not trained")

        history = self.data_manager.load_history()
        self.dash_history_card.value_label.config(text=str(len(history)))

        if self.dataset is not None and self.predictor.is_trained:
            preds = self.predictor.predict_batch(self.dataset)
            at_risk_count = int((preds < 60).sum())
            self.dash_risk_card.value_label.config(text=str(at_risk_count))
        else:
            self.dash_risk_card.value_label.config(text="0")

        self.set_status("Dashboard refreshed.")

    # ==================================================================
    # TAB 2: Dataset Loader
    # ==================================================================
    def _build_dataset_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📂 Dataset Loader")

        top = ttk.Frame(tab)
        top.pack(fill="x", padx=20, pady=15)

        ttk.Button(top, text="📁 Browse & Load CSV", command=self.load_dataset_dialog).pack(side="left")
        ttk.Button(top, text="🧪 Load Bundled Sample Dataset", command=self.load_sample_dataset).pack(
            side="left", padx=10
        )
        ttk.Label(top, textvariable=self.dataset_path_var, font=("Segoe UI", 9, "italic")).pack(
            side="left", padx=15
        )

        info = (
            f"Required columns: {', '.join(REQUIRED_DATASET_COLUMNS)}\n"
            "(Student_Name is optional but recommended for readability.)"
        )
        ttk.Label(tab, text=info, font=("Segoe UI", 9), foreground="#666").pack(anchor="w", padx=20)

        # Preview table
        preview_frame = ttk.Frame(tab)
        preview_frame.pack(fill="both", expand=True, padx=20, pady=15)

        self.dataset_tree = ttk.Treeview(preview_frame, show="headings")
        vsb = ttk.Scrollbar(preview_frame, orient="vertical", command=self.dataset_tree.yview)
        hsb = ttk.Scrollbar(preview_frame, orient="horizontal", command=self.dataset_tree.xview)
        self.dataset_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.dataset_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)

    def load_dataset_dialog(self):
        path = filedialog.askopenfilename(
            title="Select student dataset CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self._load_dataset_from_path(path)

    def load_sample_dataset(self):
        sample_path = os.path.join("data", "sample_students.csv")
        if not os.path.exists(sample_path):
            messagebox.showerror("Not Found", f"Sample dataset not found at {sample_path}")
            return
        self._load_dataset_from_path(sample_path)

    def _load_dataset_from_path(self, path):
        try:
            df = self.data_manager.load_dataset(path)
        except Exception as e:
            messagebox.showerror("Error Loading Dataset", str(e))
            return

        self.dataset = df
        self.dataset_path_var.set(f"Loaded: {path} ({len(df)} rows)")
        self._populate_dataset_preview(df)
        self.refresh_dashboard()
        self.set_status(f"Dataset loaded: {path}")

    def _populate_dataset_preview(self, df: pd.DataFrame, limit=200):
        tree = self.dataset_tree
        tree.delete(*tree.get_children())
        tree["columns"] = list(df.columns)
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=110, anchor="center")
        for _, row in df.head(limit).iterrows():
            tree.insert("", "end", values=list(row))

    # ==================================================================
    # TAB 3: Model Training
    # ==================================================================
    def _build_training_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="⚙️ Model Training")

        ttk.Label(tab, text="Train the Linear Regression Model", style="Header.TLabel").pack(
            anchor="w", padx=20, pady=(20, 10)
        )
        ttk.Label(
            tab,
            text="Train (or retrain) the model on the currently loaded dataset. "
                 "A test split is held out automatically to evaluate accuracy.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=(0, 15))

        controls = ttk.Frame(tab)
        controls.pack(anchor="w", padx=20, pady=5)

        ttk.Label(controls, text="Test size:").grid(row=0, column=0, padx=(0, 6))
        self.test_size_var = tk.StringVar(value="0.2")
        ttk.Combobox(
            controls, textvariable=self.test_size_var, width=6, state="readonly",
            values=["0.1", "0.15", "0.2", "0.25", "0.3"],
        ).grid(row=0, column=1, padx=(0, 20))

        ttk.Button(controls, text="🚀 Train Model", style="Accent.TButton",
                   command=self.train_model).grid(row=0, column=2, padx=5)
        ttk.Button(controls, text="💾 Save Model", command=self.save_model).grid(row=0, column=3, padx=5)
        ttk.Button(controls, text="📂 Load Saved Model", command=self.load_model_dialog).grid(row=0, column=4, padx=5)

        ttk.Label(tab, textvariable=self.model_status_var, font=("Segoe UI", 10, "italic")).pack(
            anchor="w", padx=20, pady=(10, 0)
        )

        # Metrics display
        metrics_frame = tk.Frame(tab, bg="white", bd=1, relief="solid")
        metrics_frame.pack(fill="x", padx=20, pady=20, ipadx=10, ipady=10)
        ttk.Label(tab, text="", ).pack()  # spacer (harmless)

        self.metrics_text = tk.Text(metrics_frame, height=10, width=90, font=("Consolas", 10),
                                     bg="white", relief="flat")
        self.metrics_text.pack(fill="both", expand=True, padx=10, pady=10)
        self.metrics_text.insert("1.0", "No training run yet. Load a dataset, then click 'Train Model'.")
        self.metrics_text.configure(state="disabled")

    def train_model(self):
        if self.dataset is None:
            messagebox.showwarning("No Dataset", "Please load a dataset first (Dataset Loader tab).")
            return
        try:
            test_size = float(self.test_size_var.get())
            metrics = self.predictor.train(self.dataset, test_size=test_size)
        except Exception as e:
            messagebox.showerror("Training Failed", str(e))
            return

        report = (
            f"Training complete.\n"
            f"{'-'*60}\n"
            f"Rows used (after cleaning): {self.predictor.trained_on_rows}\n"
            f"Dropped invalid rows:       {metrics['dropped_rows']}\n"
            f"Train rows:                 {metrics['train_rows']}\n"
            f"Test rows:                  {metrics['test_rows']}\n"
            f"{'-'*60}\n"
            f"R-squared (R2):    {metrics['r2']:.4f}\n"
            f"Mean Abs Error:    {metrics['mae']:.4f}\n"
            f"RMSE:              {metrics['rmse']:.4f}\n"
            f"{'-'*60}\n"
            f"Model coefficients:\n"
        )
        for feat, coef in metrics["coefficients"].items():
            report += f"  {feat:22s}: {coef:.4f}\n"
        report += f"  {'Intercept':22s}: {metrics['intercept']:.4f}\n"

        self.metrics_text.configure(state="normal")
        self.metrics_text.delete("1.0", "end")
        self.metrics_text.insert("1.0", report)
        self.metrics_text.configure(state="disabled")

        self.model_status_var.set(
            f"Model trained on {self.predictor.trained_on_rows} rows | R²={metrics['r2']:.3f}"
        )
        self.refresh_dashboard()
        self.set_status("Model training complete.")

    def save_model(self):
        if not self.predictor.is_trained:
            messagebox.showwarning("Not Trained", "Train the model before saving it.")
            return
        os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save trained model", defaultextension=".joblib",
            initialfile=os.path.basename(MODEL_PATH),
            initialdir=os.path.dirname(MODEL_PATH) or ".",
            filetypes=[("Joblib model", "*.joblib")],
        )
        if not path:
            return
        try:
            self.predictor.save_model(path)
            messagebox.showinfo("Saved", f"Model saved to {path}")
            self.set_status(f"Model saved to {path}")
        except Exception as e:
            messagebox.showerror("Save Failed", str(e))

    def load_model_dialog(self):
        path = filedialog.askopenfilename(
            title="Load a saved model", filetypes=[("Joblib model", "*.joblib"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self.predictor.load_model(path)
            self.model_status_var.set(
                f"Model loaded from {path} (trained on {self.predictor.trained_on_rows} rows)"
            )
            self.refresh_dashboard()
            self.set_status(f"Model loaded from {path}")
        except Exception as e:
            messagebox.showerror("Load Failed", str(e))

    # ==================================================================
    # TAB 4: Student Data Entry
    # ==================================================================
    def _build_entry_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📝 Student Data Entry")

        ttk.Label(tab, text="Enter Student Information", style="Header.TLabel").pack(
            anchor="w", padx=20, pady=(20, 15)
        )

        form = ttk.Frame(tab)
        form.pack(anchor="w", padx=20)

        self.entry_vars = {
            "Student_ID": tk.StringVar(),
            "Student_Name": tk.StringVar(),
            "Attendance": tk.StringVar(),
            "Quiz_Average": tk.StringVar(),
            "Assignment_Average": tk.StringVar(),
            "Midterm_Marks": tk.StringVar(),
            "Participation": tk.StringVar(),
        }

        labels = [
            ("Student ID", "Student_ID"),
            ("Student Name", "Student_Name"),
            ("Attendance (%)", "Attendance"),
            ("Quiz Average (%)", "Quiz_Average"),
            ("Assignment Average (%)", "Assignment_Average"),
            ("Midterm Marks (%)", "Midterm_Marks"),
            ("Class Participation (optional, %)", "Participation"),
        ]

        for i, (label_text, key) in enumerate(labels):
            ttk.Label(form, text=label_text + ":", font=("Segoe UI", 10)).grid(
                row=i, column=0, sticky="w", pady=8, padx=(0, 12)
            )
            ttk.Entry(form, textvariable=self.entry_vars[key], width=30).grid(
                row=i, column=1, pady=8
            )

        btn_frame = ttk.Frame(tab)
        btn_frame.pack(anchor="w", padx=20, pady=20)
        ttk.Button(btn_frame, text="✅ Use This Student for Prediction",
                   style="Accent.TButton", command=self.goto_prediction_tab).pack(side="left")
        ttk.Button(btn_frame, text="🧹 Clear Fields", command=self.clear_entry_fields).pack(
            side="left", padx=10
        )

        self.entry_hint = ttk.Label(
            tab, text="Fill in the fields above, then click 'Use This Student for Prediction'.",
            font=("Segoe UI", 9, "italic"), foreground="#666",
        )
        self.entry_hint.pack(anchor="w", padx=20)

    def clear_entry_fields(self):
        for var in self.entry_vars.values():
            var.set("")
        self.entry_hint.config(text="Fields cleared.")

    def goto_prediction_tab(self):
        try:
            attendance = float(self.entry_vars["Attendance"].get())
            quiz = float(self.entry_vars["Quiz_Average"].get())
            assignment = float(self.entry_vars["Assignment_Average"].get())
            midterm = float(self.entry_vars["Midterm_Marks"].get())
        except ValueError:
            messagebox.showerror(
                "Invalid Input",
                "Attendance, Quiz Average, Assignment Average, and Midterm Marks "
                "must all be numeric.",
            )
            return

        self.pred_student_id_var.set(self.entry_vars["Student_ID"].get() or "N/A")
        self.pred_student_name_var.set(self.entry_vars["Student_Name"].get() or "N/A")
        self.pred_attendance_var.set(str(attendance))
        self.pred_quiz_var.set(str(quiz))
        self.pred_assignment_var.set(str(assignment))
        self.pred_midterm_var.set(str(midterm))

        # Jump to the Grade Prediction tab (index found by title lookup)
        for i in range(self.notebook.index("end")):
            if "Grade Prediction" in self.notebook.tab(i, "text"):
                self.notebook.select(i)
                break
        self.set_status("Student data carried over to Grade Prediction tab.")

    # ==================================================================
    # TAB 5: Grade Prediction
    # ==================================================================
    def _build_prediction_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🔮 Grade Prediction")

        ttk.Label(tab, text="Predict Final Grade", style="Header.TLabel").pack(
            anchor="w", padx=20, pady=(20, 15)
        )

        form = ttk.Frame(tab)
        form.pack(anchor="w", padx=20)

        self.pred_student_id_var = tk.StringVar()
        self.pred_student_name_var = tk.StringVar()
        self.pred_attendance_var = tk.StringVar()
        self.pred_quiz_var = tk.StringVar()
        self.pred_assignment_var = tk.StringVar()
        self.pred_midterm_var = tk.StringVar()

        fields = [
            ("Student ID", self.pred_student_id_var),
            ("Student Name", self.pred_student_name_var),
            ("Attendance (%)", self.pred_attendance_var),
            ("Quiz Average (%)", self.pred_quiz_var),
            ("Assignment Average (%)", self.pred_assignment_var),
            ("Midterm Marks (%)", self.pred_midterm_var),
        ]
        for i, (label_text, var) in enumerate(fields):
            ttk.Label(form, text=label_text + ":").grid(row=i, column=0, sticky="w", pady=6, padx=(0, 12))
            ttk.Entry(form, textvariable=var, width=30).grid(row=i, column=1, pady=6)

        ttk.Button(tab, text="🔮 Predict Final Grade", style="Accent.TButton",
                   command=self.run_prediction).pack(anchor="w", padx=20, pady=15)

        # Result card
        self.result_frame = tk.Frame(tab, bg="white", bd=1, relief="solid")
        self.result_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.result_title = tk.Label(self.result_frame, text="No prediction yet.",
                                      bg="white", font=("Segoe UI", 13, "bold"), fg=HEADER_COLOR)
        self.result_title.pack(anchor="w", padx=15, pady=(15, 5))

        self.result_detail = tk.Label(self.result_frame, text="", bg="white",
                                       font=("Segoe UI", 11), justify="left")
        self.result_detail.pack(anchor="w", padx=15, pady=5)

        self.result_recs_label = tk.Label(self.result_frame, text="", bg="white",
                                           font=("Segoe UI", 10), justify="left", wraplength=1000)
        self.result_recs_label.pack(anchor="w", padx=15, pady=(5, 15))

    def run_prediction(self):
        if not self.predictor.is_trained:
            messagebox.showwarning("Model Not Trained", "Please train the model first (Model Training tab).")
            return
        try:
            attendance = clamp(float(self.pred_attendance_var.get()))
            quiz = clamp(float(self.pred_quiz_var.get()))
            assignment = clamp(float(self.pred_assignment_var.get()))
            midterm = clamp(float(self.pred_midterm_var.get()))
        except ValueError:
            messagebox.showerror("Invalid Input", "Attendance, Quiz, Assignment, and Midterm must be numeric.")
            return

        student_id = self.pred_student_id_var.get() or "N/A"
        student_name = self.pred_student_name_var.get() or "N/A"

        predicted = self.predictor.predict(attendance, quiz, assignment, midterm)
        letter = get_letter_grade(predicted)
        risk_label, severity = get_risk_category(predicted)
        recs = get_recommendations(attendance, quiz, assignment, midterm, predicted)

        color = risk_color(severity)
        self.result_title.config(
            text=f"{student_name} ({student_id}) — Predicted Final Marks: {predicted:.2f}%  |  Grade: {letter}",
            fg=color,
        )
        self.result_detail.config(
            text=(
                f"Risk Status: {risk_label}\n"
                f"Attendance: {attendance:.1f}%   Quiz: {quiz:.1f}%   "
                f"Assignment: {assignment:.1f}%   Midterm: {midterm:.1f}%"
            )
        )
        rec_text = "Recommendations:\n" + "\n".join(f"• {r}" for r in recs)
        self.result_recs_label.config(text=rec_text)

        # Persist to prediction history
        self.data_manager.save_prediction({
            "Student_ID": student_id,
            "Student_Name": student_name,
            "Attendance": attendance,
            "Quiz_Average": quiz,
            "Assignment_Average": assignment,
            "Midterm_Marks": midterm,
            "Predicted_Marks": round(predicted, 2),
            "Letter_Grade": letter,
            "Risk_Category": risk_label,
        })

        self.refresh_dashboard()
        self.refresh_history_tab()
        self.set_status(f"Prediction saved for {student_name} ({student_id}).")

    # ==================================================================
    # TAB 6: Risk Analysis
    # ==================================================================
    def _build_risk_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="⚠️ Risk Analysis")

        top = ttk.Frame(tab)
        top.pack(fill="x", padx=20, pady=15)
        ttk.Label(top, text="Class-Wide Risk Analysis", style="Header.TLabel").pack(side="left")
        ttk.Button(top, text="🔄 Analyze Loaded Dataset", style="Accent.TButton",
                   command=self.run_risk_analysis).pack(side="left", padx=20)

        filter_frame = ttk.Frame(tab)
        filter_frame.pack(fill="x", padx=20)
        ttk.Label(filter_frame, text="Filter by risk:").pack(side="left", padx=(0, 8))
        self.risk_filter_var = tk.StringVar(value="All")
        ttk.Combobox(
            filter_frame, textvariable=self.risk_filter_var, state="readonly", width=25,
            values=["All", "Outstanding", "Excellent", "Good", "Satisfactory",
                    "Needs Improvement", "High Risk (Possible Failure)"],
        ).pack(side="left")
        ttk.Button(filter_frame, text="Apply Filter", command=self.apply_risk_filter).pack(side="left", padx=10)

        tree_frame = ttk.Frame(tab)
        tree_frame.pack(fill="both", expand=True, padx=20, pady=15)

        columns = ("Student_ID", "Student_Name", "Attendance", "Quiz_Average",
                   "Assignment_Average", "Midterm_Marks", "Predicted_Marks",
                   "Letter_Grade", "Risk_Category")
        self.risk_tree = ttk.Treeview(tree_frame, columns=columns, show="headings")
        for col in columns:
            self.risk_tree.heading(col, text=col.replace("_", " "))
            self.risk_tree.column(col, width=110, anchor="center")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.risk_tree.yview)
        self.risk_tree.configure(yscrollcommand=vsb.set)
        self.risk_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.risk_tree.tag_configure("safe", background="#e8f5e9")
        self.risk_tree.tag_configure("good", background="#e3f2fd")
        self.risk_tree.tag_configure("warning", background="#fff3e0")
        self.risk_tree.tag_configure("danger", background="#ffebee")

        self._risk_results_df = None

    def run_risk_analysis(self):
        if self.dataset is None:
            messagebox.showwarning("No Dataset", "Load a dataset first (Dataset Loader tab).")
            return
        if not self.predictor.is_trained:
            messagebox.showwarning("Model Not Trained", "Train the model first (Model Training tab).")
            return

        df = self.dataset.copy()
        preds = self.predictor.predict_batch(df)
        df["Predicted_Marks"] = preds.round(2)
        df["Letter_Grade"] = df["Predicted_Marks"].apply(get_letter_grade)
        risk_info = df["Predicted_Marks"].apply(get_risk_category)
        df["Risk_Category"] = risk_info.apply(lambda t: t[0])
        df["_severity"] = risk_info.apply(lambda t: t[1])

        self._risk_results_df = df
        self.risk_filter_var.set("All")
        self._populate_risk_tree(df)
        self.refresh_dashboard()
        self.set_status(f"Risk analysis complete for {len(df)} students.")

    def apply_risk_filter(self):
        if self._risk_results_df is None:
            messagebox.showinfo("No Results", "Run 'Analyze Loaded Dataset' first.")
            return
        choice = self.risk_filter_var.get()
        df = self._risk_results_df
        if choice != "All":
            df = df[df["Risk_Category"] == choice]
        self._populate_risk_tree(df)

    def _populate_risk_tree(self, df):
        self.risk_tree.delete(*self.risk_tree.get_children())
        cols = ("Student_ID", "Student_Name", "Attendance", "Quiz_Average",
                "Assignment_Average", "Midterm_Marks", "Predicted_Marks",
                "Letter_Grade", "Risk_Category")
        for _, row in df.iterrows():
            values = [row.get(c, "") for c in cols]
            severity = row.get("_severity", "good")
            self.risk_tree.insert("", "end", values=values, tags=(severity,))

    # ==================================================================
    # TAB 7: Prediction History
    # ==================================================================
    def _build_history_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="🕘 Prediction History")

        top = ttk.Frame(tab)
        top.pack(fill="x", padx=20, pady=15)
        ttk.Label(top, text="Prediction History", style="Header.TLabel").pack(side="left")
        ttk.Button(top, text="🔄 Refresh", command=self.refresh_history_tab).pack(side="left", padx=15)
        ttk.Button(top, text="🗑️ Clear History", command=self.clear_history).pack(side="left")

        search_frame = ttk.Frame(tab)
        search_frame.pack(fill="x", padx=20)
        ttk.Label(search_frame, text="Search (ID or Name):").pack(side="left", padx=(0, 8))
        self.history_search_var = tk.StringVar()
        ttk.Entry(search_frame, textvariable=self.history_search_var, width=30).pack(side="left")
        ttk.Button(search_frame, text="Search", command=self.search_history).pack(side="left", padx=10)
        ttk.Button(search_frame, text="Reset", command=self.refresh_history_tab).pack(side="left")

        tree_frame = ttk.Frame(tab)
        tree_frame.pack(fill="both", expand=True, padx=20, pady=15)

        from data_manager import HISTORY_COLUMNS
        self.history_tree = ttk.Treeview(tree_frame, columns=HISTORY_COLUMNS, show="headings")
        for col in HISTORY_COLUMNS:
            self.history_tree.heading(col, text=col.replace("_", " "))
            self.history_tree.column(col, width=110, anchor="center")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=vsb.set)
        self.history_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.refresh_history_tab()

    def refresh_history_tab(self):
        df = self.data_manager.load_history()
        self._populate_history_tree(df)

    def search_history(self):
        df = self.data_manager.load_history()
        query = self.history_search_var.get()
        result = self.data_manager.search(df, query, columns=["Student_ID", "Student_Name"])
        self._populate_history_tree(result)

    def _populate_history_tree(self, df):
        self.history_tree.delete(*self.history_tree.get_children())
        for _, row in df.iterrows():
            self.history_tree.insert("", "end", values=list(row))

    def clear_history(self):
        if messagebox.askyesno("Confirm", "Clear all prediction history? This cannot be undone."):
            self.data_manager.clear_history()
            self.refresh_history_tab()
            self.refresh_dashboard()
            self.set_status("Prediction history cleared.")

    # ==================================================================
    # TAB 8: Reports and Charts
    # ==================================================================
    def _build_reports_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="📊 Reports & Charts")

        top = ttk.Frame(tab)
        top.pack(fill="x", padx=20, pady=15)
        ttk.Label(top, text="Reports & Visualizations", style="Header.TLabel").pack(side="left")
        ttk.Button(top, text="📈 Generate Charts", style="Accent.TButton",
                   command=self.generate_charts).pack(side="left", padx=15)
        ttk.Button(top, text="⬇️ Export Risk Report (CSV)", command=self.export_risk_report).pack(side="left")
        ttk.Button(top, text="⬇️ Export History (CSV)", command=self.export_history_report).pack(side="left", padx=10)

        self.charts_container = ttk.Frame(tab)
        self.charts_container.pack(fill="both", expand=True, padx=20, pady=10)

        ttk.Label(
            self.charts_container,
            text="Click 'Generate Charts' after running Risk Analysis to visualize "
                 "attendance vs. predicted grade and the class risk distribution.",
            font=("Segoe UI", 10), foreground="#666",
        ).pack(anchor="w")

    def generate_charts(self):
        if self._risk_results_df is None:
            messagebox.showinfo(
                "No Analysis Yet",
                "Please run 'Analyze Loaded Dataset' on the Risk Analysis tab first.",
            )
            return

        df = self._risk_results_df

        for widget in self.charts_container.winfo_children():
            widget.destroy()

        fig = Figure(figsize=(10.5, 4.6), dpi=100)

        ax1 = fig.add_subplot(1, 2, 1)
        colors = df["_severity"].map({
            "safe": "#2e7d32", "good": "#1565c0", "warning": "#ef6c00", "danger": "#c62828"
        }).fillna("#616161")
        ax1.scatter(df["Attendance"], df["Predicted_Marks"], c=colors, alpha=0.75, edgecolors="white")
        ax1.set_xlabel("Attendance (%)")
        ax1.set_ylabel("Predicted Final Grade (%)")
        ax1.set_title("Attendance vs. Predicted Grade")
        ax1.grid(alpha=0.3)

        ax2 = fig.add_subplot(1, 2, 2)
        risk_order = ["Outstanding", "Excellent", "Good", "Satisfactory",
                      "Needs Improvement", "High Risk (Possible Failure)"]
        counts = df["Risk_Category"].value_counts().reindex(risk_order).fillna(0)
        bar_colors = ["#2e7d32", "#43a047", "#1565c0", "#0288d1", "#ef6c00", "#c62828"]
        ax2.bar(range(len(risk_order)), counts.values, color=bar_colors)
        ax2.set_xticks(range(len(risk_order)))
        ax2.set_xticklabels([c.split(" (")[0] for c in risk_order], rotation=35, ha="right", fontsize=8)
        ax2.set_ylabel("Number of Students")
        ax2.set_title("Class Risk Distribution")
        ax2.grid(alpha=0.3, axis="y")

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.charts_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        self.set_status("Charts generated.")

    def export_risk_report(self):
        if self._risk_results_df is None:
            messagebox.showinfo("No Analysis Yet", "Please run risk analysis first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export risk report", defaultextension=".csv",
            initialfile="risk_report.csv", initialdir="reports",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        export_df = self._risk_results_df.drop(columns=["_severity"], errors="ignore")
        self.data_manager.export_csv(export_df, path)
        messagebox.showinfo("Exported", f"Risk report saved to {path}")
        self.set_status(f"Risk report exported to {path}")

    def export_history_report(self):
        df = self.data_manager.load_history()
        if df.empty:
            messagebox.showinfo("No History", "There is no prediction history to export yet.")
            return
        path = filedialog.asksaveasfilename(
            title="Export prediction history", defaultextension=".csv",
            initialfile="prediction_history_export.csv", initialdir="reports",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        self.data_manager.export_csv(df, path)
        messagebox.showinfo("Exported", f"Prediction history saved to {path}")
        self.set_status(f"History exported to {path}")

    # ==================================================================
    # TAB 9: Help / About
    # ==================================================================
    def _build_help_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="ℹ️ Help / About")

        ttk.Label(tab, text="Help & About", style="Header.TLabel").pack(anchor="w", padx=20, pady=(20, 10))

        help_text = (
            "STUDENT GRADE PREDICTOR (v3) — EARLY WARNING SYSTEM\n\n"
            "This application uses a Linear Regression machine learning model to "
            "predict a student's final grade from four inputs: Attendance, Quiz "
            "Average, Assignment Average, and Midterm Marks.\n\n"
            "WORKFLOW\n"
            "1. Dataset Loader: Import a CSV with historical student records "
            "(or load the bundled sample dataset).\n"
            "2. Model Training: Train the Linear Regression model and review "
            "R², MAE, and RMSE accuracy metrics.\n"
            "3. Student Data Entry: Enter a new student's details.\n"
            "4. Grade Prediction: Predict the final grade, view the letter grade, "
            "risk status, and personalized recommendations.\n"
            "5. Risk Analysis: Run predictions across the whole loaded dataset "
            "and view color-coded, filterable results.\n"
            "6. Prediction History: Browse, search, and clear past predictions.\n"
            "7. Reports & Charts: Visualize attendance vs. grade and risk "
            "distribution, and export CSV reports.\n\n"
            "RISK CATEGORIES\n"
            "  90–100  Outstanding\n"
            "  80–89   Excellent\n"
            "  70–79   Good\n"
            "  60–69   Satisfactory\n"
            "  50–59   Needs Improvement\n"
            "  Below 50  High Risk (Possible Failure)\n\n"
            "REQUIRED DATASET COLUMNS\n"
            "  Student_ID, Attendance, Quiz_Average, Assignment_Average, "
            "Midterm_Marks, Final_Grade\n"
            "  (Student_Name is optional but recommended.)\n\n"
            "Built with Python, Tkinter, Scikit-learn, Pandas, NumPy, Matplotlib, and Joblib."
        )

        text_frame = tk.Frame(tab, bg="white", bd=1, relief="solid")
        text_frame.pack(fill="both", expand=True, padx=20, pady=10)
        text_widget = tk.Text(text_frame, wrap="word", font=("Segoe UI", 10), bg="white", relief="flat")
        text_widget.insert("1.0", help_text)
        text_widget.configure(state="disabled")
        text_widget.pack(fill="both", expand=True, padx=15, pady=15)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    app = GradePredictorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
