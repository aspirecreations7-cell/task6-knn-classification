# Task 6: K-Nearest Neighbors (KNN) Classification
### Elevate Labs — AI & ML Internship

---

## 🎯 Objective
Understand and implement KNN for classification using the Iris dataset.

---

## 🛠️ Tools Used
- **Scikit-learn** — modeling & metrics
- **Pandas** — data handling
- **Matplotlib / Seaborn** — visualization

---

## 📊 Dataset
**Iris Dataset** (via sklearn built-in) — 150 samples, 4 features, 3 balanced classes
- **Classes:** setosa (50), versicolor (50), virginica (50)
- No missing values

---

## 📋 Steps Performed

### 1. Load Dataset & Normalize Features
Split 80/20 (stratified) and standardized all 4 features (mean=0, std=1). Normalization is essential for KNN since it's a distance-based algorithm — without it, features on larger numeric scales would dominate the distance calculation regardless of actual importance.

### 2. Baseline KNN Model (K=5)
| Metric | Value |
|--------|-------|
| Accuracy | 0.9333 |

Some confusion between versicolor and virginica (the two visually similar species) — setosa was perfectly separated.

### 3. Experimenting with Different K Values
Tested K from 1 to 30, plotting accuracy at each value.

**Result:** K=1 scored highest (0.9667) on this particular test split.

**⚠️ Important caveat:** With only 30 test samples, K=1 achieving the top score is partly a small-sample artifact — K=1 has zero bias toward smoothing and can appear to "win" on a small test set while actually being the most overfitting-prone choice (it just memorizes the nearest single training point). In practice, K values in the 5–15 range are usually preferred for robustness, and K should ideally be selected via cross-validation rather than a single train/test split. The accuracy-vs-K plot shows performance stays strong and stable across K=1 to K=15 before gradually declining at very high K.

### 4. Final Model Evaluation
Reported using K=1 (best on this split) for completeness, achieving 96.67% accuracy with only 1 misclassification out of 30 test samples (virginica misclassified as versicolor).

### 5. Decision Boundary Visualization
Visualized using the 2 most discriminative features (petal length & petal width) — these alone achieve 96.67% accuracy, showing petal measurements are far more informative than sepal measurements for species classification. The plot clearly shows setosa is linearly separable while versicolor/virginica have a curved, slightly overlapping boundary — exactly where KNN's flexibility helps over a simple linear model.

### 6. Distance Metrics Comparison
| Metric | Accuracy |
|--------|----------|
| Euclidean | 0.9667 |
| Manhattan | 0.9667 |
| Chebyshev | 0.9667 |
| Minkowski | 0.9667 |

All metrics performed identically on this dataset — Iris features are well-scaled and low-dimensional, so metric choice matters less here than it would on higher-dimensional or noisier data.

---

## 📊 Visualizations Generated
| File | Description |
|------|-------------|
| `confusion_matrix.png` | Confusion matrix at K=5 |
| `k_value_analysis.png` | Accuracy vs K (1 to 30) |
| `confusion_matrix_best_k.png` | Confusion matrix at best K |
| `decision_boundaries.png` | 2D decision boundary plot (petal length vs width) |

---

## 💡 Key Learnings

**How KNN works:** Instance-based ("lazy") learning — stores all training data, and for each new point, finds the K closest training points (by distance metric) and predicts the majority class among them.

**Choosing the right K:** Use cross-validation (not a single test split) to find the K that generalizes best. Small K = high variance/overfitting risk; large K = high bias/underfitting risk. Odd K values help avoid ties in binary classification.

**Why normalization matters:** KNN relies entirely on distance calculations — unscaled features with larger numeric ranges would unfairly dominate the distance metric, distorting which points are actually "nearest."

**Time complexity:** KNN has no real training phase (just stores data) — O(1) "training." Prediction is O(n·d) per query (n = training samples, d = dimensions) since it must compute distance to every training point — this makes KNN slow at prediction time on large datasets, unlike models that learn compact parameters.

**Pros & Cons:**
- ✅ Pros: Simple, no training phase, naturally handles multi-class, no assumptions about data distribution
- ❌ Cons: Slow prediction on large datasets, sensitive to irrelevant/unscaled features, sensitive to noisy data and outliers (especially at low K), struggles in high dimensions ("curse of dimensionality")

**Sensitivity to noise:** Yes, especially at low K (like K=1) — a single mislabeled or outlier training point can directly flip a nearby prediction. Higher K averages over more neighbors, providing some noise robustness at the cost of blurring class boundaries.

**Multi-class handling:** Native — KNN just takes a majority vote among the K nearest neighbors' labels, no special extension needed (unlike algorithms designed for binary classification).

**Role of distance metrics:** Determines what "nearest" means. Euclidean (straight-line) is most common; Manhattan (grid-like) can be better for high-dimensional or grid-structured data; Minkowski generalizes both (p=2 is Euclidean, p=1 is Manhattan). Choice can meaningfully affect results on datasets with different geometric structure than Iris.

---

## 🔗 Dataset Source
Iris Dataset (`sklearn.datasets.load_iris`) — classic 3-class flower classification benchmark
