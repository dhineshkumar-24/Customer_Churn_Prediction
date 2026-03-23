# Customer Churn Prediction

A machine learning project that predicts whether a bank customer is likely to churn, with both:
- an experimentation notebook for training and evaluation, and
- a Streamlit web app for interactive predictions.

## Project Summary

This repository uses bank customer data to classify churn (Exited = 1) vs non-churn (Exited = 0).

Current implementation includes:
- Trained model artifacts in the pickle folder.
- A Streamlit app that loads preprocessing objects and runs predictions.
- A notebook that documents EDA, preprocessing, model training, and evaluation.

## Folder Analysis

- app.py
  - Streamlit interface for user input and churn prediction.
  - Loads xgb_model.pkl, label_encoder.pkl, and scaler.pkl.
  - Also trains Logistic Regression and Decision Tree models at app startup using churn_data.csv.
- Bank_customer_churn_prediction.ipynb
  - End-to-end workflow: preprocessing, class balancing with SMOTE, scaling, model training, evaluation, and model export.
- churn_data.csv
  - Main dataset used for training and app-side retraining.
- requirements.txt
  - Python dependencies for notebook and app usage.
- pickle/
  - Serialized artifacts:
    - xgb_model.pkl
    - log_reg_model.pkl
    - decision_tree_model.pkl
    - scaler.pkl
    - label_encoder.pkl

## Data and Features

Target column:
- Exited

Features used by the app for prediction:
- CreditScore
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

## Modeling Workflow (Notebook)

The notebook includes:
- Data loading and preprocessing.
- Label encoding for Gender.
- Class imbalance handling with SMOTE.
- Train/test split.
- Standard scaling for numeric columns.
- Model training and comparison:
  - XGBoost
  - Logistic Regression
  - Decision Tree
- Evaluation artifacts:
  - Accuracy
  - Classification report
  - Confusion matrix
  - ROC-AUC and ROC curve
- Exporting trained models and preprocessors to pickle files.

## Quick Start

## 1) Create and activate a virtual environment

Windows PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

## 2) Install dependencies

pip install -r requirements.txt

## 3) Run the Streamlit app

streamlit run app.py

Then open the local URL shown in the terminal (typically http://localhost:8501).

## How Prediction Works in app.py

1. Loads:
   - XGBoost model from pickle/xgb_model.pkl
   - Label encoder from pickle/label_encoder.pkl
   - Scaler from pickle/scaler.pkl
2. Reads churn_data.csv and prepares the same feature set.
3. Encodes Gender and scales numeric features.
4. Trains Logistic Regression and Decision Tree at runtime.
5. Accepts user inputs in Streamlit and predicts churn using selected model:
   - XGBoost
   - Logistic Regression
   - Decision Tree

## Notes and Limitations

- App startup retrains two models every run. For faster startup and reproducibility, consider loading all models from pickle files instead of retraining in app.py.
- requirements.txt contains matplotlib twice; this does not usually break installation but can be cleaned.
- The app currently uses only Gender among categorical fields; Geography is not used.

## Suggested Improvements

- Add a model performance table in README with final metrics from notebook.
- Add input validation constraints in the app (for example realistic age and salary ranges).
- Add unit tests for preprocessing and prediction pipeline consistency.
- Add a single training script (train.py) to regenerate all pickle artifacts.

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- xgboost
- imbalanced-learn
- streamlit
- matplotlib, seaborn
