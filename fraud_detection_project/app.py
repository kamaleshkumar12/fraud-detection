"""
app.py
======
Interactive Streamlit dashboard for fraud detection.

Usage:
    streamlit run app.py

Features:
- Model performance visualization
- Real-time fraud prediction
- Batch prediction upload
- Feature importance analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from predict import FraudPredictor

# Page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .fraud-alert {
        background-color: #ffcccc;
        border-left: 5px solid #ff0000;
        padding: 15px;
        border-radius: 5px;
    }
    .safe-alert {
        background-color: #ccffcc;
        border-left: 5px solid #00ff00;
        padding: 15px;
        border-radius: 5px;
    }
    .warning-alert {
        background-color: #ffffcc;
        border-left: 5px solid #ffaa00;
        padding: 15px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load trained model and scaler."""
    model_path = "models/best_model.pkl"
    scaler_path = "models/scaler.pkl"

    if not os.path.exists(model_path):
        st.error("Model not found! Please train the model first using: python src/train_model.py")
        return None

    return FraudPredictor(model_path, scaler_path if os.path.exists(scaler_path) else None)


def show_home():
    """Home page with overview."""
    st.markdown('<div class="main-header"> Credit Card Fraud Detection</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Transactions", "50,000")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Fraud Cases", "1,000 (2%)")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Models Trained", "3")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("About This Project")
    st.write("""
    This is a **Machine Learning-based Fraud Detection System** that identifies fraudulent 
    credit card transactions using advanced algorithms.

    **Key Features:**
    - **3 ML Models**: Logistic Regression, Random Forest, Gradient Boosting
    - **16 Engineered Features**: Amount, time, velocity, distance, merchant risk, etc.
    - **Real-time Prediction**: Analyze individual transactions instantly
    - **Batch Processing**: Upload CSV files for bulk analysis
    - **Interactive Visualizations**: Model comparison, feature importance, ROC curves

    **How It Works:**
    1. Transaction data is collected (amount, time, location, etc.)
    2. Features are engineered (ratios, velocity, deviations)
    3. ML model predicts fraud probability (0-100%)
    4. Risk level is assigned (Safe / Low / Medium / High)
    """)

    st.info(" Navigate using the sidebar to explore different features!")


def show_model_performance():
    """Show model performance metrics and visualizations."""
    st.header(" Model Performance")

    # Load results
    results_path = "models/results.json"
    if not os.path.exists(results_path):
        st.warning("No training results found. Please train the model first.")
        return

    with open(results_path, "r") as f:
        results = json.load(f)

    best_model = results.pop("best_model", "Unknown")

    # Model comparison table
    st.subheader("Model Comparison")

    comparison_data = []
    for name, metrics in results.items():
        comparison_data.append({
            "Model": name,
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "F1-Score": f"{metrics['f1_score']:.4f}",
            "ROC-AUC": f"{metrics['roc_auc']:.4f}",
            "Avg Precision": f"{metrics['avg_precision']:.4f}"
        })

    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True)

    st.success(f"Best Model: **{best_model}**")

    # Display plots
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Comparison Charts")
        if os.path.exists("reports/model_comparison.png"):
            st.image("reports/model_comparison.png", use_container_width=True)
        else:
            st.info("Charts not generated yet.")

    with col2:
        st.subheader("Confusion Matrix")
        if os.path.exists("reports/confusion_matrix.png"):
            st.image("reports/confusion_matrix.png", use_container_width=True)
        else:
            st.info("Confusion matrix not generated yet.")

    st.subheader("Feature Importance")
    if os.path.exists("reports/feature_importance.png"):
        st.image("reports/feature_importance.png", use_container_width=True)
    else:
        st.info("Feature importance not available for this model.")


def show_single_prediction(predictor):
    """Single transaction prediction page."""
    st.header(" Real-Time Fraud Prediction")
    st.write("Enter transaction details to get instant fraud prediction.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Transaction Details")
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=10.0)
        time_of_day = st.slider("Time of Day", 0.0, 24.0, 12.0, 0.5)
        merchant_risk = st.slider("Merchant Risk Score", 0.0, 1.0, 0.3, 0.01)
        customer_age = st.number_input("Customer Age", 18, 100, 35)
        account_age = st.number_input("Account Age (days)", 1, 3650, 365)
        avg_amount = st.number_input("Avg Transaction Amount ($)", min_value=0.0, value=80.0, step=5.0)

    with col2:
        st.subheader("Behavioral Patterns")
        tx_24h = st.number_input("Transactions in 24h", 0, 50, 2)
        tx_7d = st.number_input("Transactions in 7 days", 0, 200, 10)
        distance = st.number_input("Distance from Home (km)", 0.0, 2000.0, 15.0, 5.0)
        is_international = st.selectbox("International Transaction?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        card_present = st.selectbox("Card Present?", [0, 1], format_func=lambda x: "No (Online)" if x == 0 else "Yes (In-person)")
        day_of_week = st.selectbox("Day of Week", list(range(7)), format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])

    if st.button(" Predict Fraud", type="primary", use_container_width=True):
        transaction = {
            'amount': amount,
            'time_of_day': time_of_day,
            'merchant_risk_score': merchant_risk,
            'customer_age': customer_age,
            'account_age_days': account_age,
            'avg_transaction_amount': avg_amount,
            'transaction_count_24h': tx_24h,
            'transaction_count_7d': tx_7d,
            'distance_from_home': distance,
            'is_international': is_international,
            'card_present': card_present,
            'day_of_week': day_of_week
        }

        result = predictor.predict_single(transaction)

        # Display result
        st.markdown("---")
        st.subheader("Prediction Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            if result['prediction'] == 'FRAUD':
                st.error(f"### {result['prediction']}")
            else:
                st.success(f"### {result['prediction']}")

        with result_col2:
            st.metric("Fraud Probability", f"{result['fraud_probability']:.1%}")

        with result_col3:
            st.metric("Confidence", f"{result['confidence']:.1%}")

        # Risk level alert
        if result['risk_level'] == 'HIGH RISK':
            st.markdown(f'<div class="fraud-alert"><h3> HIGH RISK</h3><p>This transaction shows strong fraud indicators. Immediate review required!</p></div>', unsafe_allow_html=True)
        elif result['risk_level'] == 'MEDIUM RISK':
            st.markdown(f'<div class="warning-alert"><h3> MEDIUM RISK</h3><p>Some suspicious patterns detected. Recommend manual review.</p></div>', unsafe_allow_html=True)
        elif result['risk_level'] == 'LOW RISK':
            st.markdown(f'<div class="warning-alert"><h3> LOW RISK</h3><p>Few minor anomalies detected. Monitor if pattern continues.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="safe-alert"><h3> SAFE</h3><p>No fraud indicators detected. Transaction appears legitimate.</p></div>', unsafe_allow_html=True)

        # Probability gauge
        st.progress(result['fraud_probability'])
        st.caption(f"Fraud Probability: {result['fraud_probability']:.1%}")


def show_batch_prediction(predictor):
    """Batch prediction page."""
    st.header(" Batch Prediction")
    st.write("Upload a CSV file with transaction data for bulk fraud detection.")

    # Template download
    template_data = {
        'amount': [100.0, 500.0, 50.0],
        'time_of_day': [14.5, 3.0, 10.0],
        'merchant_risk_score': [0.2, 0.8, 0.3],
        'customer_age': [35, 28, 45],
        'account_age_days': [365, 30, 1000],
        'avg_transaction_amount': [80.0, 60.0, 100.0],
        'transaction_count_24h': [2, 10, 1],
        'transaction_count_7d': [10, 50, 8],
        'distance_from_home': [5.0, 500.0, 2.0],
        'is_international': [0, 1, 0],
        'card_present': [1, 0, 1],
        'day_of_week': [1, 5, 3]
    }
    template_df = pd.DataFrame(template_data)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.download_button(
            label=" Download CSV Template",
            data=template_df.to_csv(index=False),
            file_name="transaction_template.csv",
            mime="text/csv"
        )

    with col2:
        uploaded_file = st.file_uploader("Upload your transaction CSV", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Uploaded {len(df)} transactions")
        st.dataframe(df.head(), use_container_width=True)

        if st.button(" Analyze Transactions", type="primary"):
            with st.spinner("Analyzing transactions..."):
                # Save temporarily
                temp_path = "temp_upload.csv"
                df.to_csv(temp_path, index=False)

                # Predict
                results_df = predictor.predict_batch(temp_path)

                # Display results
                st.subheader("Prediction Results")

                # Summary metrics
                fraud_count = (results_df['prediction'] == 'FRAUD').sum()
                legit_count = (results_df['prediction'] == 'LEGITIMATE').sum()

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("Total", len(results_df))
                metric_col2.metric("Fraud Detected", fraud_count, f"{fraud_count/len(results_df)*100:.1f}%")
                metric_col3.metric("Legitimate", legit_count)

                # Risk distribution
                st.subheader("Risk Distribution")
                risk_chart = results_df['risk_level'].value_counts()
                st.bar_chart(risk_chart)

                # Full results table
                st.subheader("Detailed Results")
                st.dataframe(results_df, use_container_width=True)

                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label=" Download Results CSV",
                    data=csv,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )

                # Clean up
                os.remove(temp_path)


def main():
    """Main app function."""
    # Sidebar navigation
    st.sidebar.title(" Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["Home", "Model Performance", "Single Prediction", "Batch Prediction"]
    )

    # Load model
    predictor = None
    if page in ["Single Prediction", "Batch Prediction"]:
        predictor = load_model()
        if predictor is None:
            return

    # Route to page
    if page == "Home":
        show_home()
    elif page == "Model Performance":
        show_model_performance()
    elif page == "Single Prediction":
        show_single_prediction(predictor)
    elif page == "Batch Prediction":
        show_batch_prediction(predictor)

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Fraud Detection ML Project**

    Built with:
    - Python 3.8+
    - scikit-learn
    - Streamlit
    - Pandas & NumPy
    """)


if __name__ == "__main__":
    main()
