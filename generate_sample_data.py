"""
generate_sample_data.py
Creates a synthetic dataset of student records with realistic
correlations between attendance/quiz/assignment/midterm scores
and the final grade, plus some natural noise. Useful for demoing
and training the model out of the box.

Run directly: python generate_sample_data.py
"""

import numpy as np
import pandas as pd

FIRST_NAMES = [
    "Aiden", "Sofia", "Liam", "Emma", "Noah", "Olivia", "Ethan", "Ava",
    "Mason", "Isabella", "Lucas", "Mia", "Logan", "Amelia", "Jack",
    "Harper", "Ryan", "Ella", "Owen", "Grace", "Wyatt", "Chloe",
    "Carter", "Zoe", "Julian", "Layla", "Levi", "Nora", "Isaac", "Riley",
]
LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Wilson", "Anderson", "Taylor",
    "Thomas", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
]


def generate_dataset(n_students=150, seed=42):
    rng = np.random.default_rng(seed)

    attendance = np.clip(rng.normal(78, 15, n_students), 30, 100)
    quiz = np.clip(rng.normal(70, 16, n_students), 0, 100)
    assignment = np.clip(rng.normal(74, 14, n_students), 0, 100)
    midterm = np.clip(rng.normal(68, 18, n_students), 0, 100)

    # Final grade is a weighted combination of the four inputs plus noise,
    # loosely modeling how these components typically roll into a final score.
    noise = rng.normal(0, 5, n_students)
    final = (
        0.25 * attendance
        + 0.25 * quiz
        + 0.20 * assignment
        + 0.30 * midterm
        + noise
    )
    final = np.clip(final, 0, 100)

    names = [
        f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}" for _ in range(n_students)
    ]

    df = pd.DataFrame(
        {
            "Student_ID": [f"STU{1000 + i}" for i in range(n_students)],
            "Student_Name": names,
            "Attendance": np.round(attendance, 1),
            "Quiz_Average": np.round(quiz, 1),
            "Assignment_Average": np.round(assignment, 1),
            "Midterm_Marks": np.round(midterm, 1),
            "Final_Grade": np.round(final, 1),
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/sample_students.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} sample student records -> {out_path}")
    print(df.head())
