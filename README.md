# Customer Churn Prediction

An end-to-end machine learning pipeline that predicts which telecom customers are likely to leave, using the public **Telco Customer Churn** dataset (Kaggle). It covers exploratory analysis, feature engineering, class rebalancing with SMOTE, and a comparison of five classifiers.

> Built by **Hanae Alami** for the Artificial Intelligence course, Computer Engineering, Bilecik Şeyh Edebali University (2025). Code comments are in Turkish; the full report (Turkish) is in [`report/`](report/musteri_kayip_tahmini_rapor.pdf).

## Results

Evaluated on a **stratified 20% test set that never sees SMOTE**, so it has the real churn rate (~27%). SMOTE, scaling and missing-value filling run inside an `imblearn` pipeline that learns from the training data only.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | 5-fold CV ROC AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 74.31 | 51.04 | **78.88** | **61.97** | **84.62** | 84.72 ± 1.32 |
| Decision Tree | 71.26 | 46.47 | 54.55 | 50.18 | 65.90 | 67.38 ± 1.12 |
| Random Forest | 77.08 | 56.56 | 58.82 | 57.67 | 82.18 | 82.50 ± 0.91 |
| KNN | 66.93 | 42.20 | 66.58 | 51.66 | 74.59 | 75.34 ± 0.48 |
| XGBoost | 77.71 | 57.98 | 58.29 | 58.13 | 82.44 | 82.01 ± 0.60 |

All values in % (`model_results.csv`). F1, precision and recall are for the churn class.

**Takeaway:** Logistic Regression catches about 79% of customers who churn, with the best ROC AUC (0.85). The cross-validated scores match the test scores closely, so the result is stable. For a retention campaign, high recall matters more than accuracy: missing a churner costs more than contacting a customer who would have stayed.

| ROC curves | Confusion matrices |
|---|---|
| ![ROC curves](figures/grafik_7_roc_curves.png) | ![Confusion matrices](figures/grafik_6_confusion_matrices.png) |

### Fixing a data leak

The first version applied SMOTE to the whole dataset before splitting, so synthetic samples ended up in both the training and the test set and the test no longer looked like real customers. That version reported 86% accuracy and 0.94 ROC AUC. After splitting first and resampling only the training data, the honest numbers above are lower but are what the model would do on new customers.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/1_veri_yukleme_EDA_1.py` | Loads the dataset, fixes missing values, explores distributions and correlations, saves `data/churn_temiz.csv` |
| 2 | `src/2_feature_engineering_smote.py` | Adds 4 engineered features (average monthly spend, total services, contract loyalty score, senior-and-alone flag) and encodes categoricals |
| 3 | `src/3_model_egitimi.py` | Stratified train/test split, then for each of Logistic Regression, Decision Tree, Random Forest, KNN and XGBoost: a pipeline of median imputer → scaler → SMOTE → model, 5-fold CV on the training set, and evaluation on the test set; saves metrics and plots |

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
cd src
# Step 1 expects the Kaggle zip (yapayzekaodevi.zip) next to it; or start from step 2 with data/churn_temiz.csv
cp ../data/churn_temiz.csv .
python 2_feature_engineering_smote.py
python 3_model_egitimi.py
```

## Next steps

- Tune the decision threshold and hyperparameters (the trees overfit at default settings).
- Add SHAP values to explain individual predictions.
- Note: the PDF report in `report/` was written for the first version and shows the older, leaked scores.
