# ============================================================
# PROJE: Müşteri Kayıp (Churn) Tahmini
# ADIM 3: Model Eğitimi ve Karşılaştırma
# ============================================================

# We import all the tools we need
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# We import all 5 models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# Preprocessing steps that must only learn from the TRAINING data
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# We import tools to split data and measure performance
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, roc_auc_score,
                             roc_curve)

RANDOM_STATE = 42

# ============================================================
# STEP 1: LOAD THE READY DATA
# After Step 2, we saved X_hazir.csv and y_hazir.csv
# They are cleaned and encoded, but NOT scaled and NOT balanced:
# scaling, missing-value filling and SMOTE happen below, after the split.
# ============================================================
X = pd.read_csv("X_hazir.csv")
y = pd.read_csv("y_hazir.csv").squeeze()

print("=" * 55)
print("DATA LOADED SUCCESSFULLY")
print("=" * 55)
print(f"X shape (features) : {X.shape}")
print(f"y shape (target)   : {y.shape}")
print(f"Churn=0 (No)  : {sum(y==0)}")
print(f"Churn=1 (Yes) : {sum(y==1)}")
print()

# ============================================================
# STEP 2: SPLIT DATA INTO TRAIN AND TEST — BEFORE ANY RESAMPLING
# 80% to TRAIN, 20% to TEST.
# stratify=y keeps the real churn ratio (~27%) in both parts.
# The test set is never touched by SMOTE, so it looks like real customers.
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print("=" * 55)
print("TRAIN / TEST SPLIT (stratified)")
print("=" * 55)
print(f"Training samples : {X_train.shape[0]}  (churn rate {y_train.mean():.1%})")
print(f"Testing samples  : {X_test.shape[0]}  (churn rate {y_test.mean():.1%})")
print()

# SMOTE illustration on the TRAINING set only
X_tr_imp = SimpleImputer(strategy="median").fit_transform(X_train)
X_tr_sc = StandardScaler().fit_transform(X_tr_imp)
_, y_tr_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr_sc, y_train)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['No (0)', 'Yes (1)'], [sum(y_train==0), sum(y_train==1)], color=['steelblue', 'salmon'], edgecolor='black')
axes[0].set_title('Training set before SMOTE')
axes[0].set_ylabel('Customers')
axes[1].bar(['No (0)', 'Yes (1)'], [sum(y_tr_res==0), sum(y_tr_res==1)], color=['steelblue', 'salmon'], edgecolor='black')
axes[1].set_title('Training set after SMOTE')
axes[1].set_ylabel('Customers')
plt.suptitle('SMOTE is applied to the training data only', fontsize=14)
plt.tight_layout()
plt.savefig('grafik_5_smote.png', dpi=150)
plt.close()
print("→ grafik_5_smote.png saved.")
print()

# ============================================================
# STEP 3: DEFINE THE 5 MODELS
# 1. Logistic Regression  → draws a line to separate Yes/No
# 2. Decision Tree        → asks yes/no questions like a flowchart
# 3. Random Forest        → builds many trees and votes
# 4. KNN                  → looks at nearest neighbors to decide
# 5. XGBoost              → builds trees one by one, fixes mistakes
#
# Each model sits at the end of a pipeline:
#   median imputer → StandardScaler → SMOTE → model
# imblearn's Pipeline only runs SMOTE during fit(), so when we predict
# on test data (or a validation fold) no synthetic samples are created.
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    "Decision Tree"      : DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest"      : RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100),
    "KNN"                : KNeighborsClassifier(n_neighbors=5),
    "XGBoost"            : XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss')
}

def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])

# ============================================================
# STEP 4: TRAIN AND EVALUATE EACH MODEL
#   Accuracy  → out of all predictions, how many were correct?
#   Precision → of all predicted "Yes", how many were actually "Yes"?
#   Recall    → of all actual "Yes", how many did we catch?
#   F1 Score  → balance between Precision and Recall
#   ROC AUC   → ability to separate Yes from No (0.5=random, 1.0=perfect)
# We also report a 5-fold cross-validated ROC AUC on the training set,
# with SMOTE re-fitted inside each fold.
# ============================================================
print("=" * 55)
print("TRAINING AND EVALUATING MODELS...")
print("=" * 55)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
roc_data = {}
fitted = {}

for name, model in models.items():
    pipe = make_pipeline(model)

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

    pipe.fit(X_train, y_train)
    fitted[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    results.append({
        "Model"     : name,
        "Accuracy"  : round(acc * 100, 2),
        "Precision" : round(prec * 100, 2),
        "Recall"    : round(rec * 100, 2),
        "F1 Score"  : round(f1 * 100, 2),
        "ROC AUC"   : round(auc * 100, 2),
        "CV ROC AUC": f"{cv_auc.mean()*100:.2f} ± {cv_auc.std()*100:.2f}",
    })

    roc_data[name] = (roc_curve(y_test, y_prob), auc)

    print(f"✅ {name} done — Accuracy: {acc*100:.2f}%  Recall: {rec*100:.2f}%  "
          f"F1: {f1*100:.2f}%  AUC: {auc*100:.2f}%  (CV AUC {cv_auc.mean()*100:.2f}%)")

print()

# ============================================================
# STEP 5: RESULTS TABLE
# ============================================================
print("=" * 55)
print("RESULTS TABLE (all metrics in %, untouched test set)")
print("=" * 55)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
print()

results_df.to_csv("model_results.csv", index=False)
print("→ model_results.csv saved.")
print()

# ============================================================
# STEP 6: CONFUSION MATRIX FOR EACH MODEL
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, (name, pipe) in enumerate(fitted.items()):
    cm = confusion_matrix(y_test, pipe.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    axes[i].set_title(f'{name}')
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')

axes[5].axis('off')
plt.suptitle('Confusion Matrices - All Models (test set)', fontsize=16)
plt.tight_layout()
plt.savefig('grafik_6_confusion_matrices.png', dpi=150)
plt.close()
print("→ grafik_6_confusion_matrices.png saved.")

# ============================================================
# STEP 7: ROC CURVES
# ============================================================
plt.figure(figsize=(10, 7))
colors = ['blue', 'green', 'red', 'orange', 'purple']

for (name, ((fpr, tpr, _), auc_val)), color in zip(roc_data.items(), colors):
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {auc_val:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.50)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curves - All 5 Models (test set)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('grafik_7_roc_curves.png', dpi=150)
plt.close()
print("→ grafik_7_roc_curves.png saved.")

# ============================================================
# STEP 8: MODEL COMPARISON BAR CHART (F1 on the churn class)
# ============================================================
plt.figure(figsize=(10, 5))
colors_bar = ['steelblue', 'green', 'red', 'orange', 'purple']
bars = plt.bar(results_df['Model'], results_df['F1 Score'], color=colors_bar, edgecolor='black')
plt.ylim(0, 100)
plt.ylabel('F1 Score (%)')
plt.title('F1 Score Comparison - All Models (test set)')
for bar, val in zip(bars, results_df['F1 Score']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('grafik_8_f1_comparison.png', dpi=150)
plt.close()
print("→ grafik_8_f1_comparison.png saved.")
print()

# ============================================================
# FINAL SUMMARY
# ============================================================
best = results_df.loc[results_df['ROC AUC'].idxmax()]
print("=" * 55)
print("BEST MODEL (by test ROC AUC):")
print(f"  → {best['Model']}")
print(f"     Accuracy : {best['Accuracy']}%")
print(f"     Recall   : {best['Recall']}%")
print(f"     F1 Score : {best['F1 Score']}%")
print(f"     ROC AUC  : {best['ROC AUC']}%")
print("=" * 55)
