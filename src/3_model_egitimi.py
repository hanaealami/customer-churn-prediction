# ============================================================
# PROJE: Müşteri Kayıp (Churn) Tahmini
# ADIM 3: Model Eğitimi ve Karşılaştırma
# ============================================================

# We import all the tools we need
import pandas as pd
import numpy as np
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

# We import tools to split data and measure performance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, roc_auc_score,
                             roc_curve)

# ============================================================
# STEP 1: LOAD THE READY DATA
# After Step 2, we saved X_hazir.csv and y_hazir.csv
# These are already cleaned, encoded, scaled and SMOTE applied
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
# STEP 2: SPLIT DATA INTO TRAIN AND TEST
# We use 80% of data to TRAIN the models
# We use 20% of data to TEST how well they learned
# random_state=42 means we always get the same split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=" * 55)
print("TRAIN / TEST SPLIT")
print("=" * 55)
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")
print()

# ============================================================
# STEP 3: DEFINE THE 5 MODELS
# Each model learns differently:
#
# 1. Logistic Regression  → draws a line to separate Yes/No
# 2. Decision Tree        → asks yes/no questions like a flowchart
# 3. Random Forest        → builds many trees and votes
# 4. KNN                  → looks at nearest neighbors to decide
# 5. XGBoost              → builds trees one by one, fixes mistakes
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Decision Tree"      : DecisionTreeClassifier(random_state=42),
    "Random Forest"      : RandomForestClassifier(random_state=42, n_estimators=100),
    "KNN"                : KNeighborsClassifier(n_neighbors=5),
    "XGBoost"            : XGBClassifier(random_state=42, eval_metric='logloss')
}

# ============================================================
# STEP 4: TRAIN AND EVALUATE EACH MODEL
# For each model we measure:
#   Accuracy  → out of all predictions, how many were correct?
#   Precision → of all predicted "Yes", how many were actually "Yes"?
#   Recall    → of all actual "Yes", how many did we catch?
#   F1 Score  → balance between Precision and Recall
#   ROC AUC   → overall ability to separate Yes from No (0.5=random, 1.0=perfect)
# ============================================================
print("=" * 55)
print("TRAINING AND EVALUATING MODELS...")
print("=" * 55)

results = []
roc_data = {}

for name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on test data
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    results.append({
        "Model"    : name,
        "Accuracy" : round(acc),
        "F1 Score" : round(f1),
        "ROC AUC"  : round(auc),
        "Precision": round(pred),
        "Recall"   : round(rec)
    })

    roc_data[name] = roc_curve(y_test, y_prob)

    print(f"✅ {name} done — Accuracy: {acc*100:.2f}%  F1: {f1*100:.2f}%  AUC: {auc*100:.2f}%")

print()

# ============================================================
# STEP 5: RESULTS TABLE
# Print a clean comparison table of all 5 models
# ============================================================
print("=" * 55)
print("RESULTS TABLE (all metrics in %)")
print("=" * 55)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
print()

# Save results to CSV (useful for the report)
results_df.to_csv("model_results.csv", index=False)
print("→ model_results.csv saved.")
print()

# ============================================================
# STEP 6: CONFUSION MATRIX FOR EACH MODEL
# A confusion matrix shows:
#   True Negative  (TN) → predicted No,  actually No   ✅
#   False Positive (FP) → predicted Yes, actually No   ❌
#   False Negative (FN) → predicted No,  actually Yes  ❌
#   True Positive  (TP) → predicted Yes, actually Yes  ✅
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    axes[i].set_title(f'{name}')
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')

axes[5].axis('off')  # hide the empty 6th subplot
plt.suptitle('Confusion Matrices - All Models', fontsize=16)
plt.tight_layout()
plt.savefig('grafik_6_confusion_matrices.png', dpi=150)
plt.show()
print("→ grafik_6_confusion_matrices.png saved.")
print()

# ============================================================
# STEP 7: ROC CURVES
# ROC curve shows the tradeoff between catching churners (Recall)
# and avoiding false alarms (Precision).
# The closer the curve is to the top-left corner, the better!
# AUC = Area Under Curve — higher is better.
# ============================================================
plt.figure(figsize=(10, 7))
colors = ['blue', 'green', 'red', 'orange', 'purple']

for (name, (fpr, tpr, _)), color in zip(roc_data.items(), colors):
    auc_val = roc_auc_score(y_test, models[name].predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {auc_val:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.50)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curves - All 5 Models')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('grafik_7_roc_curves.png', dpi=150)
plt.show()
print("→ grafik_7_roc_curves.png saved.")
print()

# ============================================================
# STEP 8: MODEL COMPARISON BAR CHART
# Visual comparison of F1 Score across all models
# F1 Score is the best single metric for imbalanced data
# ============================================================
plt.figure(figsize=(10, 5))
colors_bar = ['steelblue', 'green', 'red', 'orange', 'purple']
bars = plt.bar(results_df['Model'], results_df['F1 Score'], color=colors_bar, edgecolor='black')
plt.ylim(0, 100)
plt.ylabel('F1 Score (%)')
plt.title('F1 Score Comparison - All Models')
for bar, val in zip(bars, results_df['F1 Score']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('grafik_8_f1_comparison.png', dpi=150)
plt.show()
print("→ grafik_8_f1_comparison.png saved.")
print()

# ============================================================
# FINAL SUMMARY
# ============================================================
best = results_df.loc[results_df['F1 Score'].idxmax()]
print("=" * 55)
print("BEST MODEL:")
print(f"  → {best['Model']}")
print(f"     Accuracy : {best['Accuracy']}%")
print(f"     F1 Score : {best['F1 Score']}%")
print(f"     ROC AUC  : {best['ROC AUC']}%")
print("=" * 55)
print()
print("All done! Files saved:")
print("  - model_results.csv")
print("  - grafik_6_confusion_matrices.png")
print("  - grafik_7_roc_curves.png")
print("  - grafik_8_f1_comparison.png")