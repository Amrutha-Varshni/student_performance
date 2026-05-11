import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from services.intervention_engine import generate_intervention
from services.shap_explainer import generate_shap_values

model = joblib.load("models/xgboost_model.pkl")

st.title("🎓 AI Student Risk Prediction System")

st.subheader("Enter Student Details")

studytime = st.slider("Study Time", 1, 4, 2)
G1 = st.slider("Grade 1", 0, 20, 10)
G2 = st.slider("Grade 2", 0, 20, 10)
absences = st.slider("Absences", 0, 30, 5)
Medu = st.slider("Mother Education", 0, 4, 2)
Fedu = st.slider("Father Education", 0, 4, 2)

internet = st.selectbox(
    "Internet Access",
    ["yes", "no"]
)

activities = st.selectbox(
    "Extra Activities",
    ["yes", "no"]
)

internet_val = 1 if internet == "yes" else 0
activities_val = 1 if activities == "yes" else 0

input_data = pd.DataFrame([{
    'studytime': studytime,
    'G1': G1,
    'G2': G2,
    'absences': absences,
    'Medu': Medu,
    'Fedu': Fedu,
    'internet': internet_val,
    'activities': activities_val
}])

prediction = model.predict(input_data)[0]

probability = model.predict_proba(input_data)[0][1]

risk = "At Risk" if prediction == 1 else "Not At Risk"

st.subheader("Prediction Result")

st.write("### Risk Status:", risk)

st.write(
    "### Risk Probability:",
    round(probability * 100, 2),
    "%"
)

st.subheader("Why this Prediction?")

shap_values = generate_shap_values(input_data)

fig, ax = plt.subplots()

shap.plots.waterfall(
    shap_values[0],
    show=False
)

st.pyplot(fig)

st.subheader("Personalized Intervention")

recommendations = generate_intervention(
    input_data.iloc[0]
)

for rec in recommendations:
    st.write("✅", rec)