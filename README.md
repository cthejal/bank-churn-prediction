# Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green?style=flat-square)
![SMOTE](https://img.shields.io/badge/Imbalanced--learn-SMOTE-purple?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

> Identifies bank customers likely to churn using machine learning, with feature importance analysis to understand the key behavioral drivers of attrition.

---

## Problem Statement

Customer churn is one of the most costly problems in banking. Acquiring a new customer costs significantly more than retaining an existing one. This project builds a classification pipeline to predict churn probability from customer demographics, account activity, and transaction history.

---

## Dataset

- **Source:** BankChurners.csv (public dataset)
- **Size:** 10,127 customers × 21 features
- **Target:** `Attrition_Flag` (Existing Customer / Attrited Customer)
- **Class distribution:** 83.93% existing, 16.07% churned (imbalanced)

---

## Approach

1. **EDA** — churn distribution by age, income category, transaction amount; correlation heatmap
2. **Preprocessing** — StandardScaler for numerics, OneHotEncoder for categoricals via ColumnTransformer pipeline
3. **Class imbalance** — handled with SMOTE (Synthetic Minority Oversampling Technique)
4. **Models compared** — Logistic Regression, Random Forest, XGBoost
5. **Evaluation** — Accuracy, Recall, ROC-AUC, Confusion Matrix

---

## Results

> ⚠️ **Note on results:** Logistic Regression and Random Forest returned near-perfect scores on this dataset, which is likely due to the dataset's feature distribution being highly separable after SMOTE. These results should be interpreted with caution and validated on a fully held-out test set without SMOTE applied to avoid leakage. XGBoost results are more representative.

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | ~1.00 | ~1.00 | ~1.00 |
| Random Forest | ~1.00 | ~1.00 | ~1.00 |
| **XGBoost** | **99.95%** | **99.69%** | **~1.00** |

**Confusion Matrix (XGBoost):**

|  | Predicted: Existing | Predicted: Churned |
|---|---|---|
| Actual: Existing | 1,701 | 0 |
| Actual: Churned | 0 | 325 |

---

## Top Churn Drivers (XGBoost Feature Importance)

1. `Total_Trans_Amt` — total transaction amount
2. `Months_on_book` — customer tenure
3. `Customer_Age`
4. `Total_Relationship_Count` — number of products held
5. `Credit_Limit`

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Visualization | Matplotlib, Seaborn |
| Version Control | Git, GitHub |

---

## Project Structure

```
bank-churn-prediction/
│
├── bank_churn_prediction.py       # Main analysis script
├── BankChurners.csv               # Dataset
├── assets/
│   ├── churn_distribution.png
│   ├── feature_importance.png
│   └── correlation_heatmap.png
└── README.md
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/cthejal/bank-churn-prediction.git
cd bank-churn-prediction

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn

# 3. Run the analysis
python bank_churn_prediction.py
```

---

## Key Learnings

- Building ML pipelines with `ColumnTransformer` for mixed feature types
- Handling class imbalance with SMOTE and understanding its trade-offs
- Comparing multiple classifiers and interpreting feature importance from tree-based models
- Recognising and documenting potential data leakage in near-perfect model results

---

## Future Improvements

- [ ] Re-evaluate models with SMOTE applied strictly to training data only (no leakage)
- [ ] Add cross-validation with stratified k-fold
- [ ] Deploy as a Streamlit app similar to the Attrition project
- [ ] Test on a separate holdout set to get realistic generalisation metrics

---

## Author

**Thejal C Kotian**
[LinkedIn](https://linkedin.com/in/thejalckotian2003) · [GitHub](https://github.com/cthejal) · thejalck@gmail.com
