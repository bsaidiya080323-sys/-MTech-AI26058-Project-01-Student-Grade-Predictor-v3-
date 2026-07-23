"""
utils.py
Helper functions for the Student Grade Predictor application.
Handles letter grade assignment, risk categorization, and
personalized recommendation generation.
"""


def clamp(value, low=0, high=100):
    """Clamp a numeric value into a valid 0-100 range."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low
    return max(low, min(high, value))


def get_letter_grade(marks):
    """Convert a final percentage into a letter grade (A-F)."""
    marks = clamp(marks)
    if marks >= 90:
        return "A"
    elif marks >= 80:
        return "B"
    elif marks >= 70:
        return "C"
    elif marks >= 60:
        return "D"
    else:
        return "F"


def get_risk_category(marks):
    """
    Map a predicted final percentage to one of the six risk
    categories defined in the project spec.
    Returns a tuple: (category_label, severity_key)
    severity_key is used by the GUI for color coding:
        'safe'    -> green tones
        'good'    -> blue/teal tones
        'warning' -> orange
        'danger'  -> red
    """
    marks = clamp(marks)
    if marks >= 90:
        return "Outstanding", "safe"
    elif marks >= 80:
        return "Excellent", "safe"
    elif marks >= 70:
        return "Good", "good"
    elif marks >= 60:
        return "Satisfactory", "good"
    elif marks >= 50:
        return "Needs Improvement", "warning"
    else:
        return "High Risk (Possible Failure)", "danger"


def is_at_risk(marks):
    """A student is flagged 'at risk' below 60%."""
    return clamp(marks) < 60


def get_recommendations(attendance, quiz, assignment, midterm, predicted_marks):
    """
    Generate a short list of personalized, actionable recommendations
    based on which input areas are weakest and the overall predicted
    outcome. Returns a list of strings.
    """
    attendance = clamp(attendance)
    quiz = clamp(quiz)
    assignment = clamp(assignment)
    midterm = clamp(midterm)
    predicted_marks = clamp(predicted_marks)

    recs = []

    # Attendance-based advice
    if attendance < 60:
        recs.append("Attendance is critically low — regular class attendance "
                     "is strongly linked to final performance. Prioritize showing up.")
    elif attendance < 75:
        recs.append("Attendance could improve. Aim for at least 85% to stay "
                     "on track with in-class material.")

    # Quiz-based advice
    if quiz < 50:
        recs.append("Quiz scores indicate gaps in core concept understanding. "
                     "Recommend short daily review sessions and quick self-quizzes.")
    elif quiz < 70:
        recs.append("Quiz performance is inconsistent — review missed topics "
                     "soon after each quiz rather than waiting for exams.")

    # Assignment-based advice
    if assignment < 50:
        recs.append("Assignment scores are low. Consider visiting office hours "
                     "or a tutoring center for help before deadlines, not after.")
    elif assignment < 70:
        recs.append("Assignments show room for improvement — start earlier to "
                     "allow time for review before submission.")

    # Midterm-based advice
    if midterm < 50:
        recs.append("Midterm performance suggests a need for a structured study "
                     "plan well before the final exam.")
    elif midterm < 70:
        recs.append("Midterm results were moderate — targeted revision of weak "
                     "chapters could meaningfully raise the final score.")

    # Overall outlook
    if predicted_marks < 50:
        recs.append("Overall trajectory points to a high risk of failing. "
                     "Immediate faculty intervention and a personalized study "
                     "plan are strongly recommended.")
    elif predicted_marks < 60:
        recs.append("Overall trajectory is below the passing comfort zone — "
                     "close monitoring and extra support are advised.")
    elif predicted_marks >= 90:
        recs.append("Excellent trajectory — encourage the student to maintain "
                     "current habits and consider peer-mentoring opportunities.")

    if not recs:
        recs.append("Performance is on a healthy track. Keep up the consistent "
                     "effort across attendance, quizzes, and assignments.")

    return recs


def risk_color(severity_key):
    """Return a hex color for a given severity key, for GUI highlighting."""
    palette = {
        "safe": "#2e7d32",     # green
        "good": "#1565c0",     # blue
        "warning": "#ef6c00",  # orange
        "danger": "#c62828",   # red
    }
    return palette.get(severity_key, "#424242")
