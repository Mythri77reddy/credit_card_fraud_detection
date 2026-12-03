
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="FraudGuard | AI Detection",
    page_icon="💳",
    layout="wide"
)

MODEL_PATH = Path("random_forest_model.pkl")

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #f1f5f9;
}
[data-testid="stMetric"] {
    background-color: #17243a;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263750;
}
[data-testid="stMetricLabel"] {
    color: #aabbd0;
}
[data-testid="stMetricValue"] {
    color: #ffffff;
}
h1, h2, h3 {
    color: #e2e8f0;
}
.stButton button, .stDownloadButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("💳 FraudGuard")
st.markdown("### AI-Powered Credit Card Fraud Detection")
st.caption("Intelligent transaction analysis using Machine Learning")

st.divider()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model not found. Run model.py first.")
    st.stop()

model = load_model()

features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Sidebar
with st.sidebar:
    st.title("⚙️ Dashboard")
    st.write("**Model:** Random Forest")
    st.write("**Task:** Fraud Classification")
    st.write("**Input:** CSV transactions")
    st.divider()
    st.info("Upload a CSV containing Time, V1–V28 and Amount.")

# Upload section
st.subheader("📂 Transaction Data")
uploaded_file = st.file_uploader(
    "Upload your transaction CSV",
    type=["csv"]
)

if uploaded_file:
    try:
        data = pd.read_csv(uploaded_file)

        missing = [col for col in features if col not in data.columns]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()

        X = data[features].copy()

        if X.isnull().any().any():
            st.error("Please remove missing values from your CSV.")
            st.stop()

        if not all(pd.api.types.is_numeric_dtype(X[c]) for c in features):
            st.error("All required feature columns must be numeric.")
            st.stop()

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        results = data.copy()
        results["Fraud_Probability"] = probabilities
        results["Prediction"] = [
            "Fraud" if p == 1 else "Genuine"
            for p in predictions
        ]

        total = len(results)
        fraud = int((predictions == 1).sum())
        genuine = total - fraud
        fraud_rate = (fraud / total * 100) if total else 0

        st.success("Transaction analysis completed successfully!")

        # Metrics
        st.subheader("📊 Prediction Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Transactions", f"{total:,}")
        c2.metric("Potential Fraud", f"{fraud:,}")
        c3.metric("Genuine", f"{genuine:,}")
        c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

        st.divider()

        # Charts
        left, right = st.columns(2)

        with left:
            st.subheader("Transaction Distribution")
            chart = pd.DataFrame({
                "Type": ["Genuine", "Fraud"],
                "Transactions": [genuine, fraud]
            }).set_index("Type")
            st.bar_chart(chart)

        with right:
            st.subheader("Fraud Percentage")
            st.write(f"**{fraud_rate:.2f}%** of uploaded transactions were classified as potential fraud.")
            st.progress(min(fraud_rate / 100, 1.0))

        st.divider()

        # Results
        st.subheader("🔍 Transaction Results")

        filter_type = st.selectbox(
            "Filter transactions",
            ["All", "Fraud", "Genuine"]
        )

        if filter_type != "All":
            display_data = results[results["Prediction"] == filter_type]
        else:
            display_data = results

        st.dataframe(display_data, use_container_width=True)

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Results CSV",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Error processing file: {e}")

else:
    st.info("Upload a CSV file to begin transaction analysis.")

st.divider()
st.caption("FraudGuard | Machine Learning Project | Random Forest Classifier")
st.caption("Predictions are model estimates and should not be treated as confirmed fraud.")
