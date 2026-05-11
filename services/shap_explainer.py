import shap
import joblib

model = joblib.load("models/xgboost_model.pkl")

explainer = shap.Explainer(model)

def generate_shap_values(input_df):

    shap_values = explainer(input_df)

    return shap_values