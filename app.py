
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model_training import train_model, evaluate_model
from recommendation import generate_recommendation

st.set_page_config(page_title="Personalized Healthcare Recommendations", layout="wide")
st.title("Personalized Healthcare Recommendation System")

uploaded_file = st.file_uploader("Upload Healthcare CSV File", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Basic Statistics")
    st.write(data.describe())

    numeric_cols = data.select_dtypes(include='number').columns
    if len(numeric_cols) > 0:
        st.subheader("Feature Distribution")
        col = st.selectbox("Select feature", numeric_cols)
        fig, ax = plt.subplots()
        data[col].hist(ax=ax)
        st.pyplot(fig)

    if st.button("Train Model & Generate Results"):
        model, features, X_test, y_test, y_pred = train_model(data)

        st.subheader("Model Evaluation")
        metrics = evaluate_model(y_test, y_pred)
        st.json(metrics)

        st.subheader("Personalized Recommendation (Sample Patient)")
        sample = data[features].iloc[[0]]
        rec = generate_recommendation(model, sample)
        st.success(rec)

        results = data.copy()
        results["Prediction"] = model.predict(data[features])
        st.download_button(
            "Download Prediction Results",
            results.to_csv(index=False),
            file_name="healthcare_predictions.csv"
        )
