## Project Overview

CyberSense AI is an intelligent network security analytics system developed using Python and Machine Learning. It analyzes network traffic, identifies potential cyber threats, detects unusual traffic patterns, and provides explainable insights through an interactive dashboard.

## Key Features

- **Dataset Validation:** Validates uploaded network traffic CSV files and checks required features.
- **Exploratory Data Analysis:** Analyzes network traffic data using statistical summaries and visualizations.
- **Machine Learning-Based Detection:** Uses Random Forest to classify network traffic into different attack categories.
- **Risk Classification:** Assigns risk levels to predicted network traffic.
- **Anomaly Detection:** Uses Isolation Forest to identify unusual network traffic patterns.
- **Explainable AI:** Integrates SHAP to identify important features influencing model behavior.
- **Model Evaluation:** Evaluates the model using accuracy, precision, recall, F1-score, classification reports, and confusion matrix.
- **Interactive Dashboard:** Provides visual analytics, prediction summaries, filtering, and downloadable reports.

## System Workflow

1. Upload a network traffic CSV dataset.
2. Validate the dataset and required features.
3. Perform data preprocessing and exploratory analysis.
4. Apply the trained Random Forest model for traffic classification.
5. Calculate prediction confidence and assign risk levels.
6. Apply Isolation Forest for anomaly detection.
7. Use SHAP for model explainability.
8. Display analytical results through the Streamlit dashboard.
9. Download prediction and analytical reports.

## Machine Learning Models

| Model | Purpose |
|---|---|
| Random Forest | Network traffic classification |
| Isolation Forest | Anomaly detection |
| SHAP | Model explainability |

## Model Evaluation Results

The initial Random Forest evaluation on the held-out test split achieved:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.37% |
| Macro Precision | 94.52% |
| Macro Recall | 90.19% |
| Macro F1-Score | 91.71% |
| Weighted F1-Score | 98.33% |

*Note: These results are based on the evaluated CIC-IDS2017 dataset split. They do not guarantee equivalent performance on unseen real-world network traffic.*

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Isolation Forest
- SHAP
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib

## Testing

The project passed 12 automated unit and integration test cases during development. Dataset validation was also checked using empty and unsupported file uploads.

## Future Enhancements

- Real-time network traffic monitoring.
- Detection of previously unseen cyber threats.
- Advanced machine learning model comparison.
- Automated security alerts and notifications.
- Integration with network intrusion detection systems.
- Improved scalability and support for additional datasets.

## Project Limitations

- The current implementation primarily supports compatible offline CSV network traffic datasets.
- Different datasets may require separate feature mapping.
- Anomaly detection identifies unusual patterns, not confirmed cyberattacks.
- Independent real-world network evaluation is still required.

## Project Status

**Core implementation completed.** Further improvements in independent model evaluation, real-time monitoring, and deployment are planned.

## Author

Developed as a Data Science with Python Major Project.

**Project Name:** CyberSense AI

**GitHub Repository:** [CyberSense AI](https://github.com/riteshp9905-prog/CyberSense-AI)
