# ==============================================================
# 📌 Langkah 1: Import Library dan Muat Dataset
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    accuracy_score
)
from sklearn.preprocessing import LabelEncoder
from joblib import dump

# Baca dataset Heart Disease
df = pd.read_csv("heart.csv")

print("--- 5 Baris Pertama Data ---")
print(df.head())

# ==============================================================
# 📊 Langkah 2: Eksplorasi dan Pra-pemrosesan Data (EDA & Preprocessing)
# ==============================================================

# Info dasar dataset
print("\n--- Info Dataset ---")
print(df.info())

# Cek nilai kosong
print("\n--- Jumlah Nilai Kosong per Kolom ---")
print(df.isnull().sum())

# Tangani nilai kosong dengan median (jika ada)
df = df.fillna(df.median(numeric_only=True))

# Tangani fitur kategorikal (jika ada)
non_numeric = df.select_dtypes(include=['object']).columns
if len(non_numeric) > 0:
    df = pd.get_dummies(df, columns=non_numeric, drop_first=True)

# Visualisasi distribusi target
plt.figure(figsize=(5, 4))
sns.countplot(x='target', data=df, color='orange')
plt.title("Distribusi Target (Heart Disease)")
plt.xlabel("Target (0 = No disease, 1 = Disease)")
plt.ylabel("Count")
plt.show()

# Korelasi antar fitur
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Korelasi Antar Fitur dan Target")
plt.show()

# ==============================================================
# ⚙️ Langkah 3: Pengembangan Model Decision Tree
# ==============================================================

# Pisahkan fitur dan target
X = df.drop('target', axis=1)
y = df['target']

# Split data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# --- Model A (Overfit) ---
model_A = DecisionTreeClassifier(random_state=42)
model_A.fit(X_train, y_train)

# --- Model B (Pruned) ---
model_B = DecisionTreeClassifier(max_depth=4, random_state=42)
model_B.fit(X_train, y_train)

# ==============================================================
# 🧮 Langkah 4: Evaluasi dan Perbandingan Model
# ==============================================================

# Prediksi Model A dan B
pred_A = model_A.predict(X_test)
pred_B = model_B.predict(X_test)

# Laporan Klasifikasi
print("\n=== MODEL A (Tanpa Pruning) ===")
print(classification_report(y_test, pred_A))
print("Akurasi Model A:", round(accuracy_score(y_test, pred_A), 3))

print("\n=== MODEL B (Dengan Pruning) ===")
print(classification_report(y_test, pred_B))
print("Akurasi Model B:", round(accuracy_score(y_test, pred_B), 3))

# Confusion Matrix perbandingan
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(confusion_matrix(y_test, pred_A), annot=True, fmt='d', cmap='viridis', ax=axes[0])
axes[0].set_title("Confusion Matrix - Model A (Unrestricted)")
sns.heatmap(confusion_matrix(y_test, pred_B), annot=True, fmt='d', cmap='viridis', ax=axes[1])
axes[1].set_title("Confusion Matrix - Model B (Pruned)")
plt.tight_layout()
plt.show()

# ==============================================================
# 📈 Langkah 5: Visualisasi dan Interpretasi (Fokus Model B)
# ==============================================================

# a. Visualisasi Pohon Keputusan
plt.figure(figsize=(25, 12))
plot_tree(model_B,
          feature_names=list(X.columns),
          class_names=['Tidak Sakit', 'Sakit Jantung'],
          filled=True,
          rounded=True)
plt.title("Visualisasi Pohon Keputusan (Model B - Pruned)")
plt.tight_layout()
plt.show()

# b. Feature Importance
importances = model_B.feature_importances_
feature_importance_df = pd.DataFrame({
    'Fitur': X_train.columns,
    'Pentingnya': importances
}).sort_values(by='Pentingnya', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Pentingnya', y='Fitur', data=feature_importance_df, palette='viridis')
plt.title('Feature Importance - Model B')
plt.xlabel('Nilai Pentingnya')
plt.ylabel('Fitur')
plt.show()

# c. Kurva ROC Comparison (Model A vs B)
y_pred_proba_A = model_A.predict_proba(X_test)[:, 1]
y_pred_proba_B = model_B.predict_proba(X_test)[:, 1]

fpr_A, tpr_A, _ = roc_curve(y_test, y_pred_proba_A)
fpr_B, tpr_B, _ = roc_curve(y_test, y_pred_proba_B)
auc_A = roc_auc_score(y_test, y_pred_proba_A)
auc_B = roc_auc_score(y_test, y_pred_proba_B)

plt.figure(figsize=(7, 6))
plt.plot(fpr_A, tpr_A, label=f"Model A (AUC={auc_A:.3f})", color='orange')
plt.plot(fpr_B, tpr_B, label=f"Model B (AUC={auc_B:.3f})", color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='green', label="Random")
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend()
plt.grid(True)
plt.show()

# ==============================================================
# 💾 Langkah 6: Penyimpanan Model
# ==============================================================

dump(model_B, "model_decision_tree_heart.joblib")
print("\n✅ Model B berhasil disimpan sebagai model_decision_tree_heart.joblib")

# ==============================================================
# 📘 Interpretasi Aturan Model (Contoh Manual)
# ==============================================================

print("\nContoh interpretasi aturan dari Model B:")
print("1️⃣ Jika 'cp' tinggi dan 'thalach' > 140 ⇒ kemungkinan TIDAK sakit jantung.")
print("2️⃣ Jika 'oldpeak' > 2.5 dan 'ca' > 1 ⇒ kemungkinan SAKIT jantung.")
print("3️⃣ Jika 'sex' = 1 dan 'thalach' < 120 ⇒ kemungkinan SAKIT jantung.")
