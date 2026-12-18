# Customer Churn Prediction

An end-to-end machine learning pipeline that predicts which telecom customers are likely to leave, using the public **Telco Customer Churn** dataset (Kaggle). It covers exploratory analysis, feature engineering, class rebalancing with SMOTE, and a comparison of five classifiers.

> Built by **Hanae Alami** for the Artificial Intelligence course, Computer Engineering, Bilecik Şeyh Edebali University (2025). Code comments are in Turkish; the full report (Turkish) is in [`report/`](report/musteri_kayip_tahmini_rapor.pdf).

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.10 | 78.51 | 83.60 | 80.98 | 87.24 |
| Decision Tree | 79.03 | 79.83 | 78.46 | 79.13 | 79.08 |
| Random Forest | 86.09 | 85.66 | 87.13 | 86.39 | 92.67 |
| KNN | 79.95 | 75.36 | 89.80 | 81.95 | 86.86 |
| **XGBoost** | **86.23** | **85.90** | **87.13** | **86.51** | **93.70** |

All values in %, on a 20% hold-out split (`model_results.csv`).

| ROC curves | Confusion matrices |
|---|---|
| ![ROC curves](figures/grafik_7_roc_curves.png) | ![Confusion matrices](figures/grafik_6_confusion_matrices.png) |

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/1_veri_yukleme_EDA_1.py` | Loads the dataset, fixes missing values, explores distributions and correlations, saves `data/churn_temiz.csv` |
| 2 | `src/2_feature_engineering_smote.py` | Adds 4 engineered features (average monthly spend, total services, contract loyalty score, senior-and-alone flag), encodes categoricals, scales, and rebalances the classes with SMOTE |
| 3 | `src/3_model_egitimi.py` | Trains and compares Logistic Regression, Decision Tree, Random Forest, KNN and XGBoost; saves metrics and plots |

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
cd src
# Step 1 expects the Kaggle zip (yapayzekaodevi.zip) next to it; or start from step 2 with data/churn_temiz.csv
cp ../data/churn_temiz.csv .
python 2_feature_engineering_smote.py
python 3_model_egitimi.py
```

## Limitations and next steps

- SMOTE is applied to the whole dataset before the train/test split, so synthetic samples can leak into the test set and the scores above are likely optimistic. The next version applies SMOTE only inside the training folds (an `imblearn` pipeline with cross-validation) and reports results on untouched test data.
- Add SHAP values to explain individual predictions.
