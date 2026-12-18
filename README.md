
[🚀 Live Demo](https://saascustomerchurnprediction-start.streamlit.app/)

# SaaS Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a SaaS customer is likely to leave a subscription-based service. The project focuses on understanding customer behaviour, identifying possible churn patterns, and explaining model predictions rather than simply generating a churn label.

The system uses customer activity, subscription information, payment behaviour, and satisfaction scores to estimate churn risk. An interactive Streamlit dashboard allows users to enter customer details and view predictions.

## Project Overview

Customer churn is an important problem for SaaS businesses. Losing existing customers affects recurring revenue and increases the effort required to acquire new ones.

The objective of this project was to build a machine learning system that can analyse customer information and identify patterns associated with churn.

The project covers the complete workflow, from dataset creation and exploratory data analysis to model training, explainability, and dashboard development.

## Key Features

- Customer churn prediction using machine learning.
- Dataset containing 20,000 synthetic SaaS customer records.
- Exploratory Data Analysis (EDA) to understand customer behaviour and churn patterns.
- Comparison of Logistic Regression and Random Forest classifiers.
- SHAP-based explainability to understand feature contributions.
- Interactive Streamlit dashboard for entering customer information and generating predictions.
- Model persistence using Joblib.

## Tech Stack

| Category                | Technologies          |
| ----------------------- | --------------------- |
| Programming Language    | Python                |
| Data Manipulation       | Pandas, NumPy         |
| Data Visualization      | Matplotlib            |
| Machine Learning        | Scikit-learn          |
| Model Explainability    | SHAP                  |
| Web Dashboard           | Streamlit             |
| Model Storage           | Joblib                |
| Development Environment | Google Colab, VS Code |
| Version Control         | Git, GitHub           |

## Dataset Description

A synthetic dataset of 20,000 SaaS customer records was created for this project.

Each record represents a customer and contains information about their subscription, product usage, payment history, and satisfaction.

The dataset contains 17 columns, including the customer identifier and target variable.

### Dataset Features

| Feature                      | Description                                             |
| ---------------------------- | ------------------------------------------------------- |
| customer_id                  | Unique customer identifier                              |
| plan_tier                    | Customer's subscription plan                            |
| months_active                | Number of months the customer has been active           |
| monthly_spend                | Monthly subscription expenditure                        |
| seats_purchased              | Number of seats purchased                               |
| license_utilization_pct      | Percentage of purchased licenses being used             |
| login_frequency_past_30d     | Number of logins in the last 30 days                    |
| feature_adoption_pct         | Percentage of product features adopted                  |
| avg_session_duration_min     | Average session duration                                |
| api_error_rate_pct           | API error rate                                          |
| support_tickets_past_30d     | Support tickets raised in the last 30 days              |
| avg_support_resolution_hours | Average time taken to resolve support tickets           |
| payment_delay_days           | Number of days of payment delay                         |
| failed_payments_past_30d     | Failed payments in the last 30 days                     |
| satisfaction_score           | Customer satisfaction score                             |
| nps_score                    | Net Promoter Score                                      |
| churned                      | Target variable indicating whether the customer churned |

**Note:** The dataset is synthetic and was created for learning and experimentation. Results should not be interpreted as validated performance on real SaaS customer data.

## Project Workflow

### 1. Dataset Creation and Preparation

- Generated 20,000 synthetic customer records.
- Included subscription, engagement, payment, and satisfaction-related attributes.
- Identified the target variable, `churned`.
- Removed the customer identifier from the model input because it does not provide meaningful predictive information.

### 2. Exploratory Data Analysis (EDA)

Performed EDA to understand the dataset before training the models.

The analysis included:

- Dataset dimensions and data types.
- Churn and non-churn distribution.
- Numerical feature summaries.
- Churn distribution across subscription plans.
- Boxplots to compare customer behaviour.
- Correlation heatmap to examine relationships between numerical variables.

This stage helped explore how customer engagement, payment behaviour, and satisfaction relate to churn.

### 3. Data Preprocessing

Prepared the dataset for machine learning:

- Separated independent variables (X) and target variable (y).
- Removed the customer identifier.
- Converted categorical subscription-plan data into numerical format using One-Hot Encoding.
- Split the dataset into training and testing sets.
- Used stratified splitting to preserve the target-class distribution.

The dataset was divided into:

- 80% training data
- 20% testing data

### 4. Model Training and Comparison

Two classification algorithms were implemented and evaluated.

**Logistic Regression**

Used as the initial classification model to estimate the likelihood of customer churn.

**Random Forest Classifier**

Implemented as an ensemble learning approach using multiple decision trees to identify patterns in customer behaviour.

#### Model Performance

| Model               | Accuracy |
| ------------------- | -------: |
| Logistic Regression |   72.45% |
| Random Forest       |   71.08% |

Logistic Regression was selected as the current model because it achieved slightly higher accuracy and better recall for the churn class in the experiments.

The Logistic Regression classification report showed:

| Metric    | Retained Customers | Churned Customers |
| --------- | -----------------: | ----------------: |
| Precision |               0.75 |              0.61 |
| Recall    |               0.91 |              0.32 |
| F1-score  |               0.82 |              0.42 |

These results also highlight an area for improvement: the model currently misses a considerable proportion of actual churn cases.

### 5. Model Explainability Using SHAP

A prediction alone does not explain why a customer may churn. To address this, SHAP (SHapley Additive exPlanations) was used.

SHAP helps interpret the contribution of individual input features to a model's prediction.

The project includes two levels of explanation:

- **Global Feature Importance:** Helps identify which features have greater influence across the evaluated customer records.
- **Individual Prediction Explanation:** Uses a SHAP waterfall plot to show how different customer attributes contribute to an individual prediction.

This makes the model more interpretable and helps connect predictions with customer behaviour.

### 6. Interactive Streamlit Dashboard

A Streamlit dashboard was developed to provide an interface for using the trained model.

The dashboard allows users to:

- Enter customer subscription information.
- Provide usage and engagement details.
- Enter payment and satisfaction-related information.
- Generate a churn prediction.
- View the model's prediction output.
- Examine SHAP-based explanations, where enabled.

The trained model and feature list are stored using Joblib and loaded by the application.

## Project Structure

```text
saas-churn-prediction/
│
├── app.py
├── churn_model.pkl
├── model_features.pkl
├── shap_background.pkl
├── saas_customer_churn.csv
├── shap_feature_importance.png
├── shap_customer_explanation.png
├── requirements.txt
└── README.md
```

## Current Limitations and Future Improvements

The current version establishes the complete machine learning workflow, but there are areas that can be improved.

| Area                 | Possible Improvement                                            |
| -------------------- | --------------------------------------------------------------- |
| Dataset              | Train and validate using real-world SaaS customer data          |
| Model Performance    | Improve churn recall and reduce missed churn cases              |
| Feature Engineering  | Create additional customer engagement and payment-risk features |
| Model Comparison     | Experiment with XGBoost and other classification algorithms     |
| Prediction Threshold | Explore threshold tuning based on business requirements         |
| Explainability       | Improve individual and global SHAP visualizations               |
| Deployment           | Deploy the Streamlit application for public access              |
| Monitoring           | Track prediction performance and data drift over time           |

## What I Learned

Through this project, I worked on:

- Creating and preparing a structured machine learning dataset.
- Performing exploratory data analysis and interpreting visualizations.
- Handling categorical variables and preparing training/testing datasets.
- Training and evaluating classification models.
- Understanding precision, recall, F1-score, and class imbalance.
- Comparing Logistic Regression and Random Forest.
- Applying SHAP for model explainability.
- Saving and loading trained models using Joblib.
- Building an interactive machine learning application using Streamlit.
- Connecting a trained machine learning model with a user-facing dashboard.

## Disclaimer

This project is developed for educational and portfolio purposes. The dataset is synthetic, and the model's performance has not been validated on real customer records. Predictions should not be used directly for actual business decisions without further testing and validation.
