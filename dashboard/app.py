import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_traffic
from src.anomaly_detection import detect_anomalies
from src.validate_dataset import validate_dataset

# -------------------- FILE PATHS --------------------
PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS = PROJECT_ROOT / "models"

SHAP_CSV = PROCESSED / "shap_feature_importance.csv"
SHAP_IMAGE = PROCESSED / "shap_feature_importance.png"
PERFORMANCE_CSV = PROCESSED / "model_performance.csv"
CLASSIFICATION_REPORT_CSV = PROCESSED / "classification_report.csv"
CONFUSION_MATRIX_IMAGE = MODELS / "confusion_matrix.png"

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="CyberSense AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ CyberSense AI")
st.subheader("Explainable AI-Based Network Threat Detection")
st.write(
    "Upload a compatible network traffic CSV to explore the dataset, "
    "detect potential threats, identify anomalies, and inspect model explanations."
)

# -------------------- UPLOAD --------------------
uploaded_file = st.file_uploader(
    "Upload Network Traffic Dataset",
    type=["csv"],
    help="Upload a CSV containing the network traffic features used by the trained model."
)

if uploaded_file is None:
    st.info("Upload a compatible network traffic CSV file to start analysis.")
    st.markdown("### CyberSense AI Modules")
    c1, c2, c3 = st.columns(3)
    c1.info("📊 **Data Analysis**\n\nDataset overview and EDA.")
    c2.info("🤖 **Threat Detection**\n\nRandom Forest classification.")
    c3.info("🔍 **Explainable AI**\n\nSHAP feature importance.")
    st.stop()

# Identify upload and clear stale results when the uploaded file changes.
file_id = (uploaded_file.name, uploaded_file.size)
if st.session_state.get("current_file_id") != file_id:
    st.session_state["current_file_id"] = file_id
    for key in ("prediction_results", "anomaly_results"):
        st.session_state.pop(key, None)

# -------------------- VALIDATION --------------------
st.header("0. Dataset Validation")

uploaded_file.seek(0)
is_valid, validation_errors, validation_warnings = validate_dataset(uploaded_file)

if validation_errors:
    st.error("Dataset validation failed. Please correct the following issues:")
    for message in validation_errors:
        st.markdown(f"- {message}")

if validation_warnings:
    with st.expander("Validation warnings", expanded=True):
        for message in validation_warnings:
            st.warning(message)

if not is_valid:
    st.stop()

st.success("Dataset validation passed. The file contains the required model features.")

# Read the CSV only after validation.
uploaded_file.seek(0)
try:
    df = pd.read_csv(uploaded_file, low_memory=False)
except Exception as exc:
    st.error(f"Unable to read the uploaded CSV: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV contains no data rows.")
    st.stop()

# -------------------- 1. DATASET OVERVIEW --------------------
st.header("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total Records", f"{len(df):,}")
c2.metric("Total Features", len(df.columns))
c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

# -------------------- 2. DATASET PREVIEW --------------------
st.header("2. Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)

# -------------------- 3. COLUMN INFORMATION --------------------
st.header("3. Column Information")
column_info = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isna().sum().values,
    "Unique Values": df.nunique(dropna=True).values
})
st.dataframe(column_info, use_container_width=True)

# -------------------- 4. MISSING VALUES --------------------
st.header("4. Missing Values Analysis")
missing = df.isna().sum()
missing = missing[missing > 0]
if missing.empty:
    st.success("No missing values found.")
else:
    missing_df = missing.rename_axis("Column").reset_index(name="Missing Count")
    fig = px.bar(missing_df, x="Column", y="Missing Count",
                 title="Missing Values by Column")
    st.plotly_chart(fig, use_container_width=True)

# -------------------- 5. NUMERICAL ANALYSIS --------------------
st.header("5. Numerical Data Analysis")
numeric_df = df.select_dtypes(include="number")
if numeric_df.empty:
    st.warning("No numerical columns found.")
else:
    st.dataframe(numeric_df.describe().T, use_container_width=True)
    selected_column = st.selectbox(
        "Select a numerical feature for distribution analysis",
        numeric_df.columns.tolist()
    )
    fig = px.histogram(df, x=selected_column,
                       title=f"Distribution of {selected_column}")
    st.plotly_chart(fig, use_container_width=True)

# -------------------- 6. RANDOM FOREST THREAT DETECTION --------------------
st.header("6. AI-Based Threat Detection")
st.write(
    "The trained Random Forest model classifies each traffic record. "
    "Predicted labels and confidence scores are model outputs, not proof of an incident."
)

if st.button("🔍 Analyze Network Traffic", type="primary"):
    try:
        with st.spinner("Analyzing network traffic using Random Forest..."):
            uploaded_file.seek(0)
            predictions = predict_traffic(uploaded_file)
            if len(predictions) != len(df):
                raise ValueError(
                    f"Prediction row count ({len(predictions)}) does not match "
                    f"uploaded dataset row count ({len(df)})."
                )
            results = pd.concat(
                [df.reset_index(drop=True), predictions.reset_index(drop=True)],
                axis=1
            )
            st.session_state["prediction_results"] = results
        st.success("Threat detection completed.")
    except Exception as exc:
        st.error(f"Threat detection failed: {exc}")

# -------------------- 7. PREDICTION DASHBOARD --------------------
if "prediction_results" in st.session_state:
    results = st.session_state["prediction_results"]
    st.header("7. Prediction Dashboard")

    required_output_cols = {"Predicted Attack", "Confidence (%)", "Risk Level", "Severity"}
    if not required_output_cols.issubset(results.columns):
        st.error("Prediction output is missing one or more expected columns.")
    else:
        total = len(results)
        normal = int((results["Risk Level"] == "Normal").sum())
        suspicious = int((results["Risk Level"] == "Suspicious").sum())
        critical = int((results["Severity"] == "Critical").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Analyzed", f"{total:,}")
        c2.metric("Normal Traffic", f"{normal:,}")
        c3.metric("Suspicious Traffic", f"{suspicious:,}")
        c4.metric("Critical Severity", f"{critical:,}")

        st.subheader("Risk Level Distribution")
        risk_counts = results["Risk Level"].value_counts().rename_axis(
            "Risk Level"
        ).reset_index(name="Count")
        fig = px.pie(risk_counts, names="Risk Level", values="Count",
                     title="Normal vs Suspicious Traffic", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detected Attack Categories")
        attack_counts = results["Predicted Attack"].value_counts().rename_axis(
            "Attack Type"
        ).reset_index(name="Count")
        fig = px.bar(attack_counts, x="Attack Type", y="Count",
                     title="Predicted Network Traffic Categories")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Attack Severity Distribution")
        severity_counts = results["Severity"].value_counts().rename_axis(
            "Severity"
        ).reset_index(name="Count")
        fig = px.bar(severity_counts, x="Severity", y="Count",
                     title="Traffic Severity Analysis")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Filter Prediction Results")
        selected_risk = st.multiselect(
            "Select Risk Level",
            options=sorted(results["Risk Level"].dropna().unique().tolist()),
            default=sorted(results["Risk Level"].dropna().unique().tolist()),
            key="prediction_risk_filter"
        )
        selected_severity = st.multiselect(
            "Select Severity",
            options=sorted(results["Severity"].dropna().unique().tolist()),
            default=sorted(results["Severity"].dropna().unique().tolist()),
            key="prediction_severity_filter"
        )
        filtered = results[
            results["Risk Level"].isin(selected_risk)
            & results["Severity"].isin(selected_severity)
        ]
        st.dataframe(filtered, use_container_width=True)

        st.download_button(
            "⬇️ Download Full Prediction Report",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="CyberSense_AI_Prediction_Report.csv",
            mime="text/csv"
        )

# -------------------- 8. ISOLATION FOREST ANOMALY DETECTION --------------------
st.header("8. Anomaly Detection")
st.write(
    "Isolation Forest identifies unusual traffic patterns relative to its "
    "learned normal-traffic baseline. An anomaly is not necessarily a confirmed attack."
)

if st.button("🚨 Detect Network Anomalies"):
    try:
        with st.spinner("Detecting anomalies using Isolation Forest..."):
            uploaded_file.seek(0)
            anomaly_results = detect_anomalies(uploaded_file)
            if len(anomaly_results) != len(df):
                raise ValueError(
                    f"Anomaly output row count ({len(anomaly_results)}) does not "
                    f"match uploaded dataset row count ({len(df)})."
                )
            st.session_state["anomaly_results"] = anomaly_results
        st.success("Anomaly detection completed.")
    except Exception as exc:
        st.error(f"Anomaly detection failed: {exc}")

if "anomaly_results" in st.session_state:
    anomaly_results = st.session_state["anomaly_results"]
    st.subheader("Anomaly Detection Summary")

    if {"Anomaly Status", "Anomaly Score"}.issubset(anomaly_results.columns):
        total_records = len(anomaly_results)
        anomaly_count = int((anomaly_results["Anomaly Status"] == "Anomaly").sum())
        normal_count = int((anomaly_results["Anomaly Status"] == "Normal").sum())
        anomaly_percentage = anomaly_count / total_records * 100 if total_records else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{total_records:,}")
        c2.metric("Normal Records", f"{normal_count:,}")
        c3.metric("Anomalies Detected", f"{anomaly_count:,}")
        c4.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

        anomaly_counts = anomaly_results["Anomaly Status"].value_counts().rename_axis(
            "Status"
        ).reset_index(name="Count")
        fig = px.pie(anomaly_counts, names="Status", values="Count",
                     title="Normal vs Anomalous Traffic", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

        fig = px.histogram(
            anomaly_results, x="Anomaly Score", color="Anomaly Status",
            title="Distribution of Anomaly Scores", nbins=50
        )
        st.plotly_chart(fig, use_container_width=True)

        selected_status = st.multiselect(
            "Select Anomaly Status",
            options=["Normal", "Anomaly"],
            default=["Normal", "Anomaly"],
            key="anomaly_status_filter"
        )
        filtered_anomalies = anomaly_results[
            anomaly_results["Anomaly Status"].isin(selected_status)
        ]
        st.dataframe(filtered_anomalies.head(1000), use_container_width=True)

        st.download_button(
            "⬇️ Download Anomaly Detection Report",
            data=anomaly_results.to_csv(index=False).encode("utf-8"),
            file_name="CyberSense_AI_Anomaly_Report.csv",
            mime="text/csv"
        )
        st.caption(
            "Isolation Forest anomaly labels indicate unusual patterns, not confirmed "
            "cyberattacks. Results depend on the normal-traffic baseline and settings."
        )
    else:
        st.error("Anomaly output is missing the expected result columns.")

# -------------------- 9. EXPLAINABLE AI (SHAP) --------------------
st.header("9. Explainable AI (SHAP)")
st.write(
    "SHAP feature importance summarizes which network features influenced "
    "the trained classifier across the sampled dataset."
)
if SHAP_CSV.exists() and SHAP_IMAGE.exists():
    try:
        shap_df = pd.read_csv(SHAP_CSV)
        st.subheader("SHAP Feature Importance")
        st.image(
            str(SHAP_IMAGE),
            caption="Top Network Features by Mean Absolute SHAP Value",
            use_container_width=True
        )
        st.subheader("Top 10 Important Network Features")
        st.dataframe(shap_df.head(10), use_container_width=True)
        st.download_button(
            "⬇️ Download SHAP Feature Importance",
            data=SHAP_CSV.read_bytes(),
            file_name="CyberSense_AI_SHAP_Importance.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Unable to display SHAP results: {exc}")
else:
    st.warning("SHAP results not found. Run `python src/explain_model.py` first.")

# -------------------- 10. MODEL PERFORMANCE EVALUATION --------------------
st.header("10. Model Performance Evaluation")
st.write(
    "These metrics describe the held-out test split used during model training. "
    "They do not guarantee the same performance on unseen networks."
)

if PERFORMANCE_CSV.exists():
    try:
        performance_df = pd.read_csv(PERFORMANCE_CSV)
        st.subheader("Overall Model Metrics")

        metric_col = next(
            (c for c in performance_df.columns
             if str(c).strip().lower() in {"metric", "metrics", "measure"}),
            None
        )
        value_col = next(
            (c for c in performance_df.columns
             if str(c).strip().lower() in {"value", "score", "result"}),
            None
        )

        if metric_col is not None and value_col is not None:
            metric_lookup = {
                str(row[metric_col]).strip().lower(): row[value_col]
                for _, row in performance_df.iterrows()
            }

            def find_metric(target):
                for key, value in metric_lookup.items():
                    if target in key:
                        try:
                            return float(value)
                        except (TypeError, ValueError):
                            return None
                return None

            specs = [
                ("Accuracy", "accuracy"),
                ("Macro Precision", "macro precision"),
                ("Macro Recall", "macro recall"),
                ("Macro F1-Score", "macro f1")
            ]
            metric_cols = st.columns(4)
            for ui_col, (label, key) in zip(metric_cols, specs):
                value = find_metric(key)
                ui_col.metric(label, f"{value:.4f}" if value is not None else "N/A")

        st.subheader("Performance Summary")
        st.dataframe(performance_df, use_container_width=True)
        st.download_button(
            "⬇️ Download Model Performance Report",
            data=PERFORMANCE_CSV.read_bytes(),
            file_name="CyberSense_AI_Model_Performance.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Unable to read model performance report: {exc}")
else:
    st.warning("Model performance file not found. Run `python src/train_model.py` first.")

if CLASSIFICATION_REPORT_CSV.exists():
    try:
        st.subheader("Class-wise Classification Report")
        classification_df = pd.read_csv(CLASSIFICATION_REPORT_CSV)
        st.dataframe(classification_df, use_container_width=True)
        st.download_button(
            "⬇️ Download Classification Report",
            data=CLASSIFICATION_REPORT_CSV.read_bytes(),
            file_name="CyberSense_AI_Classification_Report.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Unable to read classification report: {exc}")
else:
    st.warning("Classification report not found. Run `python src/train_model.py` first.")

if CONFUSION_MATRIX_IMAGE.exists():
    st.subheader("Confusion Matrix")
    st.image(
        str(CONFUSION_MATRIX_IMAGE),
        caption="Random Forest test-set confusion matrix",
        use_container_width=True
    )
else:
    st.warning("Confusion matrix image not found. Retrain the model first.")

st.caption(
    "The dataset contains highly imbalanced classes and very few examples for "
    "some attack types. Interpret class-wise metrics alongside support values. "
    "Predicted severity and anomaly labels are not proof of a confirmed incident."
)
