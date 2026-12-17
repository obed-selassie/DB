import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from features import engineer  # same feature code the notebook used

st.set_page_config(page_title="Diabetes Screening", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


saved = load_bundle()
model, limit, averages, features = saved["model"], saved["threshold"], saved["averages"], saved["features"]
st.session_state.setdefault("last_input", None)

st.sidebar.title("🩺 Diabetes Screening")
st.sidebar.info("This app uses a machine learning model trained on the 2016 South African Demographic and Health Survey to estimate diabetes risk. It is for screening purposes only, not diagnosis.")
page = st.sidebar.radio("Navigate", ["Dashboard", "Predict", "About"])

if page == "Dashboard":
    st.title("📊 Dashboard")

    row = st.session_state.last_input
    if row is None:
        st.info("Make a prediction first to see the comparison chart.")
    else:
        names = ["Age", "BMI", "Waist (cm)", "Systolic BP"]
        fig = go.Figure([
            go.Bar(x=names, y=averages.loc[0], name="Average without diabetes"),
            go.Bar(x=names, y=averages.loc[1], name="Average with diabetes"),
            go.Bar(x=names, y=[row[c] for c in averages.columns], name="Your input")])
        fig.update_layout(barmode="group", height=500)
        st.plotly_chart(fig)

elif page == "Predict":
    st.title("🧪 Check your diabetes risk")
    yes = lambda label: int(st.selectbox(label, ["No", "Yes"]) == "Yes")
    c1, c2 = st.columns(2)
    with c1:
        sex = st.selectbox("Sex", ["Female", "Male"])
        age = st.number_input("Age", 18, 95, 35)
        area = st.selectbox("Where do you live?", ["Urban", "Rural"])
        height = st.number_input("Height (cm)", 130.0, 210.0, 165.0)
        weight = st.number_input("Weight (kg)", 35.0, 170.0, 68.0)
    with c2:
        waist = st.number_input("Waist (cm)", 55.0, 175.0, 85.0)
        systolic = st.number_input("Systolic blood pressure (top number)", 75, 250, 120)
        diastolic = st.number_input("Diastolic blood pressure (bottom number)", 45, 150, 80)
        high_bp = yes("Ever told you have high blood pressure?")
        high_chol = yes("Ever told you have high cholesterol?")

    if st.button("Predict Now"):
        if diastolic >= systolic:
            st.error("The bottom blood pressure number must be lower than the top number.")
            st.stop()
        row = {"age": age, "male": int(sex == "Male"), "urban": int(area == "Urban"),
               "height_cm": height, "bmi": weight / (height / 100) ** 2, "waist_cm": waist,
               "systolic_bp": systolic, "diastolic_bp": diastolic,
               "told_high_blood_pressure": high_bp, "told_high_cholesterol": high_chol}
        frame = engineer(pd.DataFrame([row]))
        missing = [c for c in features if c not in frame]
        if missing:
            st.error(f"The saved model needs inputs this form does not collect yet: {missing}")
            st.stop()
        st.session_state.last_input = row
        p = float(model.predict_proba(frame[features])[0, 1])
        if p >= limit:
            st.error("⚠️ Consider getting a blood test for diabetes")
        else:
            st.success("✅ Below the alert threshold (this does not rule out diabetes)")
        st.info(f"Model estimate: {p:.0%}  |  BMI: {row['bmi']:.1f}")
        st.plotly_chart(go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, title={"text": "Diabetes risk %"},
            gauge={"axis": {"range": [0, 100]},
                   "steps": [{"range": [0, limit * 100], "color": "green"},
                             {"range": [limit * 100, 100], "color": "orange"}]})))

else:
    m = saved["test_metrics"]
    st.title("📘 About")
    st.write(f"""Model: {saved['name']}, chosen from five compared models.

Data: South Africa Demographic and Health Survey 2016, adults aged 18 and over who answered the adult questionnaire.
"Diabetes" means a high adjusted HbA1c, a diagnosis or treatment.

Held-out test results: AUC {m['AUC']:.2f}, recall {m['Recall']:.0%}, precision {m['Precision']:.0%} at the alert threshold.
About two in three alerts are false alarms, and the estimate is a screening signal, not a personal risk figure.

Lifestyle, diet, smoking, alcohol and wealth columns were tested and did not improve prediction, so the form does not ask for them.

""")
