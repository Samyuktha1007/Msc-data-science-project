## Overview
This project implements an end-to-end machine learning pipeline to predict **customer churn** using the Telco Customer Churn dataset. Customer churn refers to customers who stop using a company’s services. The objective is to identify churn-prone customers by analysing demographic, service usage, and billing information.

The notebook demonstrates best practices in preprocessing, handling class imbalance, model evaluation, and fair model comparison using pipelines.

---

## Dataset
- **Name:** Telco Customer Churn
- **Target Variable:** `Churn` (Yes / No → Binary)
- **Problem Type:** Binary classification with class imbalance

### Feature Groups
- **Demographics:** Gender, SeniorCitizen, Partner, Dependents  
- **Services:** PhoneService, InternetService, OnlineSecurity, StreamingTV, etc.  
- **Account Information:** Tenure, Contract, PaperlessBilling  
- **Billing:** MonthlyCharges, TotalCharges  

---

## Project Structure

---

## Data Preprocessing
- Converted `TotalCharges` from object to numeric
- Removed invalid or missing entries
- Dropped customer identifiers not useful for prediction
- Separated numerical and categorical features
- Applied:
  - `StandardScaler` for numerical features
  - `OneHotEncoder` for categorical features
- Used `ColumnTransformer` and `Pipeline` to avoid data leakage

---

## Train–Validation–Test Split
- **60% Training**
- **20% Validation**
- **20% Testing**
- Stratified split applied to preserve churn class distribution
- Validation set used exclusively for model selection

---

## Class Imbalance Handling
- Dataset is imbalanced (non-churn customers dominate)
- Accuracy is not relied upon
- Primary evaluation metric: **Precision–Recall AUC (PR-AUC)**

---

## Models Implemented
All models are trained using the same preprocessing pipeline for fair comparison.

- **Dummy Classifier** (baseline)
- **Logistic Regression**
- **Random Forest Classifier**
- **XGBoost Classifier**
- **LightGBM Classifier**
- **Keras-based multilayer perceptron**

---

## Model Evaluation
### Metrics Used
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- **PR-AUC (primary metric)**

### Evaluation Strategy
- Models evaluated on the validation set
- Results stored in comparison tables
- Precision–Recall curves plotted to visualise performance

---

## Results Summary
- Dummy classifier highlights class imbalance
- Logistic Regression improves recall but has limited precision
- Tree-based ensemble models significantly outperform linear models
- **Gradient Boosting models (LightGBM / XGBoost) achieve the highest PR-AUC**
- Final model selection is based on validation performance, not test accuracy

---

## Tools & Libraries
- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- xgboost
- lightgbm

---

## How to Run
1. Open `Customer_Churn.ipynb` in Jupyter Notebook or Google Colab
2. Ensure all required libraries are installed
3. Update dataset path if necessary
4. Run all cells sequentially

