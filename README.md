# Customer Churn Prediction for E-Commerce

An end-to-end machine learning project designed to identify customers at risk of leaving an e-commerce platform and support data-driven customer retention strategies.

## Project Objectives

- Predict customer churn using supervised machine learning.
- Compare Random Forest and XGBoost classifiers.
- Evaluate different class imbalance strategies.
- Identify high-risk customers and provide actionable retention recommendations.

## Dataset

- Source: Kaggle — E-Commerce Customer Churn Analysis and Prediction
- Original dataset: 5,630 customers and 20 columns
- Data cleaning: removal of 556 duplicate records
- Final test set: 1,015 customers

## Methodology

1. Exploratory data analysis and data cleaning
2. Missing value analysis and feature engineering
3. Class imbalance handling using class weights and SMOTENC
4. Stratified 5-fold cross-validation
5. Model comparison and hyperparameter tuning
6. Customer risk segmentation and retention analysis

## Results

The best-performing final model was XGBoost with class weights.

| Evaluation metric | Test result |
|---|---:|
| PR-AUC | 0.962 |
| Precision | 90.5% |
| Recall | 90.5% |
| Correctly identified churners | 152 / 168 |

The simulated targeted retention campaign estimated a net benefit of approximately $4,800 under the project's assumptions.

## Technologies

- Python
- pandas
- scikit-learn
- XGBoost
- imbalanced-learn
- Matplotlib
- Visual Studio Code

## Project Files

- [Python source code](churn_project.py)
- [Full project report (PDF)](Customer_Churn_Report_Public.pdf)

## Author

**Hassna STIN**

Computer Science and Technology

Machine Learning — Academic Final Project, 2026
