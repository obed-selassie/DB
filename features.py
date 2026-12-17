"""Row-wise feature engineering shared by the notebook and the Streamlit app (no dataset-wide statistics, so no leakage)."""
import pandas as pd

JUNK_ITEMS = ["fried_food_freq_ord", "fast_food_freq_ord", "chips_freq_ord", "processed_meat_freq_ord"]
SUGAR_ITEMS = ["sugary_drinks_yesterday", "fruit_juice_yesterday"]


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["waist_to_height"] = f["waist_cm"] / f["height_cm"]
    f["pulse_pressure"] = f["systolic_bp"] - f["diastolic_bp"]
    f["mean_arterial_pressure"] = (f["systolic_bp"] + 2 * f["diastolic_bp"]) / 3
    f["age_x_waist"] = f["age"] * f["waist_cm"]
    if all(c in f for c in JUNK_ITEMS):
        f["junk_food_score"] = f[JUNK_ITEMS].sum(axis=1, min_count=1)
    if all(c in f for c in SUGAR_ITEMS):
        f["sugar_drink_score"] = f[SUGAR_ITEMS].sum(axis=1, min_count=1)
    return f
