import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import pickle

# Load the model, encoders and scaler
with open('pickle/xgb_model.pkl', 'rb') as file:
    rf_model = pickle.load(file)

with open('pickle/label_encoder.pkl', 'rb') as file:
    label_encoder = pickle.load(file)

with open('pickle/scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Train additional models using the same feature pipeline.
train_df = pd.read_csv('churn_data.csv')
train_df = train_df[['CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited']].copy()
train_df['Gender'] = label_encoder.transform(train_df['Gender'])

columns_to_standardize = ['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary']
X_train = train_df.drop(columns=['Exited'])
X_train[columns_to_standardize] = scaler.transform(X_train[columns_to_standardize])
y_train = train_df['Exited']

log_reg_model = LogisticRegression(max_iter=1000, random_state=42)
decision_tree_model = DecisionTreeClassifier(random_state=42)

log_reg_model.fit(X_train, y_train)
decision_tree_model.fit(X_train, y_train)

# create streamlit app
st.title('Customer Churn Prediction')

# create user input
Gender = st.selectbox('Gender', ["Male","Female"])

Age = st.number_input('Age', value=0)

Balance = st.number_input('Balance', min_value=0, step=1000)

Credit_Score = st.number_input('Credit Score', 300, 900)

Salary = st.number_input('Salary', min_value=0, step=2000)

Tenure = st.number_input('Tenure', 0, 10)

Number_of_products = st.number_input('Number of Products', 1, 4)

Has_credit_card = st.selectbox('Credit Card', ['Yes', 'No'])

Is_active_member = st.selectbox('Active Member', ['Yes', 'No'])

model_name = st.selectbox('Choose Model', ['XGBoost', 'Logistic Regression', 'Decision Tree'])

# map numeric numbers to categorical variables
credit_card = 1 if Has_credit_card == 'Yes' else 0

Active_member = 1 if Is_active_member == 'Yes' else 0

# Predict button
if st.button('Predict'):
    # Prepare the input data
    input_data = pd.DataFrame({
        'CreditScore': [Credit_Score],
        'Gender': [label_encoder.transform([Gender])[0]],
        'Age': [Age],
        'Tenure': [Tenure],
        'Balance': [Balance],
        'NumOfProducts': [Number_of_products],
        'HasCrCard': [credit_card],
        'IsActiveMember': [Active_member],
        'EstimatedSalary': [Salary]
    })


    # Scale the input data
    columns_to_standardize = ['CreditScore','Age','Tenure','Balance','EstimatedSalary']
    input_data[columns_to_standardize] = scaler.transform(input_data[columns_to_standardize])

    # Predict churn
    if model_name == 'XGBoost':
        pred = rf_model.predict(input_data)
    elif model_name == 'Logistic Regression':
        pred = log_reg_model.predict(input_data)
    else:
        pred = decision_tree_model.predict(input_data)

    if pred[0] == 1:
        st.success("Customer is likely to Churn.")
    else:
        st.error("Customer will not Churn.")
