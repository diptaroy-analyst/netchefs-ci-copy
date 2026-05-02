import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------
folder_path = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(folder_path, "train.csv")

data = pd.read_csv(csv_path)
data.columns = data.columns.str.strip()

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

data["Title"] = data["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)
data["Title"] = data["Title"].replace(
    ['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'],
    'Rare'
)
data["Title"] = data["Title"].replace(['Mlle','Ms'], 'Miss')
data["Title"] = data["Title"].replace('Mme', 'Mrs')

# ------------------------------------------------------------
# 3. CLEANING
# ------------------------------------------------------------
data["Age"] = data["Age"].fillna(data["Age"].median())
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

data["Sex"] = data["Sex"].map({"male": 0, "female": 1})

data = pd.get_dummies(data, columns=["Embarked", "Title"], drop_first=True)

data = data.drop(columns=["Name", "Ticket", "Cabin"])

# ------------------------------------------------------------
# 4. SPLIT DATA (CONSISTENT)
# ------------------------------------------------------------
X = data.drop("Survived", axis=1)
y = data["Survived"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# ------------------------------------------------------------
# 5. SCALING
# ------------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ============================================================
# 6. LOGISTIC REGRESSION (BASELINE)
# ============================================================
lr = LogisticRegression(max_iter=1000)

param_grid_lr = {"C": [0.01, 0.1, 1, 10, 100]}

lr_grid = GridSearchCV(lr, param_grid_lr, cv=5, scoring="accuracy")
lr_grid.fit(X_train, y_train)

best_lr = lr_grid.best_estimator_
lr_pred = best_lr.predict(X_test)

lr_proba = best_lr.predict_proba(X_test)[:, 1]

# ============================================================
# 7. SVM (OPTIMISED)
# ============================================================
svm = SVC(probability=True)

param_grid_svm = {
    "C": [0.01, 0.1, 1, 10, 50, 100],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto", 0.01, 0.1],
    "class_weight": [None, "balanced"]
}

svm_grid = GridSearchCV(svm, param_grid_svm, cv=5, scoring="accuracy", n_jobs=-1)
svm_grid.fit(X_train, y_train)

best_svm = svm_grid.best_estimator_
svm_pred = best_svm.predict(X_test)
svm_proba = best_svm.predict_proba(X_test)[:, 1]

# ============================================================
# 8. METRICS FUNCTION
# ============================================================
def evaluate_model(name, y_true, y_pred):
    print(f"\n{name}")
    print("-" * 40)
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1-score :", f1_score(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

# ============================================================
# 9. EVALUATION
# ============================================================
evaluate_model("Logistic Regression", y_test, lr_pred)
evaluate_model("Optimised SVM", y_test, svm_pred)

# ============================================================
# 10. CONFUSION MATRICES
# ============================================================
def plot_cm(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix - {title}")
    print(cm)

plot_cm(y_test, lr_pred, "Logistic Regression")
plot_cm(y_test, svm_pred, "SVM")

# ============================================================
# 11. ROC CURVE
# ============================================================
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_proba)
svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_proba)

lr_auc = auc(lr_fpr, lr_tpr)
svm_auc = auc(svm_fpr, svm_tpr)

plt.figure()
plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {lr_auc:.2f})")
plt.plot(svm_fpr, svm_tpr, label=f"SVM (AUC = {svm_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# ============================================================
# 12. MODEL COMPARISON TABLE
# ============================================================
print("\nMODEL COMPARISON")
print("=" * 60)

results = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM (Optimised)"],
    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, svm_pred)
    ],
    "Precision": [
        precision_score(y_test, lr_pred),
        precision_score(y_test, svm_pred)
    ],
    "Recall": [
        recall_score(y_test, lr_pred),
        recall_score(y_test, svm_pred)
    ],
    "F1-score": [
        f1_score(y_test, lr_pred),
        f1_score(y_test, svm_pred)
    ]
})

print(results)