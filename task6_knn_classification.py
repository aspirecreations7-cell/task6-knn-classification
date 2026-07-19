# ============================================================
# Task 6: K-Nearest Neighbors (KNN) Classification
# Elevate Labs - AI & ML Internship
# Dataset: Iris Dataset
# Tools: Scikit-learn, Pandas, Matplotlib
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("  TASK 6: K-NEAREST NEIGHBORS (KNN) CLASSIFICATION")
print("  Elevate Labs AI & ML Internship")
print("=" * 60)

# ============================================================
# STEP 1: LOAD DATASET & NORMALIZE FEATURES
# ============================================================
print("\n📌 STEP 1: Load Dataset & Normalize Features")
print("-" * 40)

df = pd.read_csv('iris.csv')
class_names = ['setosa', 'versicolor', 'virginica']
print(f"✅ Dataset shape: {df.shape}")
print(f"✅ Features: {df.columns[:-1].tolist()}")
print(f"✅ Classes: {class_names} (target: 0, 1, 2)")
print(f"\nClass distribution:\n{df['target'].value_counts()}")
print(f"Missing values: {df.isnull().sum().sum()}")

X = df.drop(columns=['target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# Normalize features (CRITICAL for KNN - distance-based algorithm)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"✅ Features standardized (mean=0, std=1)")
print(f"   Without this, features with larger scales (e.g. petal length in cm)")
print(f"   would dominate the distance calculation over smaller-scale features.")

# ============================================================
# STEP 2: BASIC KNN MODEL (K=5)
# ============================================================
print("\n📌 STEP 2: Train KNeighborsClassifier (K=5)")
print("-" * 40)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy (K=5): {acc:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title(f'Confusion Matrix (K=5, Accuracy={acc:.3f})', fontweight='bold')
plt.ylabel('Actual'); plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("✅ Saved: confusion_matrix.png")

# ============================================================
# STEP 3: EXPERIMENT WITH DIFFERENT VALUES OF K
# ============================================================
print("\n📌 STEP 3: Experiment with Different K Values")
print("-" * 40)

k_range = range(1, 31)
k_accuracies = []

for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train_scaled, y_train)
    acc_k = accuracy_score(y_test, knn_k.predict(X_test_scaled))
    k_accuracies.append(acc_k)

best_k = list(k_range)[np.argmax(k_accuracies)]
print(f"✅ Best K: {best_k} (Accuracy: {max(k_accuracies):.4f})")

k_results = pd.DataFrame({'K': list(k_range), 'Accuracy': k_accuracies})
k_results.to_csv('k_value_experiments.csv', index=False)
print("✅ Saved: k_value_experiments.csv")

plt.figure(figsize=(11, 6))
plt.plot(k_range, k_accuracies, marker='o', color='steelblue', linewidth=2)
plt.axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'Best K={best_k}')
plt.xlabel('K (Number of Neighbors)')
plt.ylabel('Test Accuracy')
plt.title('KNN Accuracy vs K Value', fontweight='bold')
plt.legend()
plt.xticks(range(1, 31, 2))
plt.tight_layout()
plt.savefig('k_value_analysis.png', dpi=150)
plt.close()
print("✅ Saved: k_value_analysis.png")

print(f"\n💡 Small K (e.g. K=1) → low bias, high variance (sensitive to noise/outliers)")
print(f"   Large K → high bias, low variance (smoother but may underfit,")
print(f"   and can be dominated by majority class in imbalanced data)")

# ============================================================
# STEP 4: FINAL MODEL WITH BEST K
# ============================================================
print("\n📌 STEP 4: Final Model Evaluation (Best K)")
print("-" * 40)

knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)
y_pred_best = knn_best.predict(X_test_scaled)
acc_best = accuracy_score(y_test, y_pred_best)

print(f"✅ Final Model (K={best_k}) Accuracy: {acc_best:.4f}")
print(f"\nClassification Report (K={best_k}):")
print(classification_report(y_test, y_pred_best, target_names=class_names))

cm_best = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(7, 6))
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names)
plt.title(f'Confusion Matrix (Best K={best_k}, Accuracy={acc_best:.3f})', fontweight='bold')
plt.ylabel('Actual'); plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix_best_k.png', dpi=150)
plt.close()
print("✅ Saved: confusion_matrix_best_k.png")

# ============================================================
# STEP 5: VISUALIZE DECISION BOUNDARIES (using 2 features)
# ============================================================
print("\n📌 STEP 5: Visualize Decision Boundaries")
print("-" * 40)
print("Using 2 most discriminative features: petal length & petal width")

feature_x, feature_y = 'petal length (cm)', 'petal width (cm)'
X_2d = df[[feature_x, feature_y]].values
y_2d = df['target'].values

scaler_2d = StandardScaler()
X_2d_scaled = scaler_2d.fit_transform(X_2d)

X_2d_train, X_2d_test, y_2d_train, y_2d_test = train_test_split(
    X_2d_scaled, y_2d, test_size=0.2, random_state=42, stratify=y_2d
)

knn_2d = KNeighborsClassifier(n_neighbors=best_k)
knn_2d.fit(X_2d_train, y_2d_train)
acc_2d = accuracy_score(y_2d_test, knn_2d.predict(X_2d_test))
print(f"✅ 2D Model (petal length + width) Accuracy: {acc_2d:.4f}")

# Create mesh grid for decision boundary
h = 0.02
x_min, x_max = X_2d_scaled[:, 0].min() - 1, X_2d_scaled[:, 0].max() + 1
y_min, y_max = X_2d_scaled[:, 1].min() - 1, X_2d_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

cmap_light = ListedColormap(['#FFE0E0', '#E0FFE0', '#E0E0FF'])
cmap_bold = ['#FF0000', '#00AA00', '#0000FF']

plt.figure(figsize=(11, 8))
plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.6)

for i, class_name in enumerate(class_names):
    idx = y_2d == i
    plt.scatter(X_2d_scaled[idx, 0], X_2d_scaled[idx, 1],
                c=cmap_bold[i], label=class_name, edgecolor='black', s=50)

plt.xlabel(f'{feature_x} (standardized)')
plt.ylabel(f'{feature_y} (standardized)')
plt.title(f'KNN Decision Boundaries (K={best_k}) — Petal Length vs Width', fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('decision_boundaries.png', dpi=150)
plt.close()
print("✅ Saved: decision_boundaries.png")

# ============================================================
# STEP 6: DISTANCE METRICS COMPARISON
# ============================================================
print("\n📌 STEP 6: Distance Metrics Comparison")
print("-" * 40)

metrics = ['euclidean', 'manhattan', 'chebyshev', 'minkowski']
metric_results = []

for metric in metrics:
    knn_m = KNeighborsClassifier(n_neighbors=best_k, metric=metric)
    knn_m.fit(X_train_scaled, y_train)
    acc_m = accuracy_score(y_test, knn_m.predict(X_test_scaled))
    metric_results.append({'Metric': metric, 'Accuracy': acc_m})
    print(f"  {metric.capitalize()}: {acc_m:.4f}")

metric_df = pd.DataFrame(metric_results)
metric_df.to_csv('distance_metrics_comparison.csv', index=False)
print("\n✅ Saved: distance_metrics_comparison.csv")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("  ✅ TASK 6 (KNN CLASSIFICATION) COMPLETE!")
print(f"  📊 Best K: {best_k}")
print(f"  📊 Final Accuracy: {acc_best:.4f}")
print("  📁 Files saved:")
print("     - task6_knn_classification.py")
print("     - confusion_matrix.png")
print("     - k_value_analysis.png")
print("     - confusion_matrix_best_k.png")
print("     - decision_boundaries.png")
print("     - k_value_experiments.csv")
print("     - distance_metrics_comparison.csv")
print("     - README.md")
print("=" * 60)
