"""Prediction and practical study suggestions for one student profile."""

from __future__ import annotations

import pandas as pd

from .preprocessing import risk_band


def predict_one(model, features: list[str], values: dict, scale: int) -> tuple[float, str]:
    row = {feature: values.get(feature) for feature in features}
    estimate = float(model.predict(pd.DataFrame([row]))[0])
    estimate = min(float(scale), max(0.0, estimate))
    return estimate, risk_band(estimate, scale)


def classify_one(model, features: list[str], values: dict) -> str:
    row = {feature: values.get(feature) for feature in features}
    return str(model.predict(pd.DataFrame([row]))[0])


def recommendations(values: dict, estimate: float, scale: int, risk: str | None = None) -> list[str]:
    advice = []
    if scale == 20:
        if values.get("studytime", 2) <= 1:
            advice.append("Build a regular weekly study routine; begin with several short, focused sessions.")
        if values.get("absences", 0) >= 10:
            advice.append("Review missed lessons and agree on an attendance plan with the student and teacher.")
        if values.get("previous_mark", 20) < 10 or values.get("second_period_mark", 20) < 10:
            advice.append("Revisit foundational topics from earlier periods and use guided practice questions.")
        if values.get("failures", 0) > 0:
            advice.append("Offer a check-in to identify specific barriers and connect the student with academic support.")
        if estimate < 10 or risk == "High risk":
            advice.insert(0, "Arrange a timely teacher or advisor check-in and create a supportive plan together.")
    else:
        if values.get("attendance_pct", 100) < 80:
            advice.append("Improve attendance; identify barriers and aim for a consistent weekly routine.")
        if values.get("study_hours", 10) < 8:
            advice.append("Add a few short, focused study sessions each week and track what works.")
        if values.get("assignments_pct", 100) < 70:
            advice.append("Complete assignments on time and use feedback to identify topics to review.")
        if values.get("previous_mark", 100) < 50:
            advice.append("Revisit foundational topics and ask a teacher or tutor for focused support.")
        if estimate < 40 or risk == "High risk":
            advice.insert(0, "Prioritize a supportive check-in with a teacher or academic advisor.")
    if not advice:
        advice.append("Maintain current habits and use practice questions to spot any remaining learning gaps.")
    return advice

