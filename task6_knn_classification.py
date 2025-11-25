# ---------------------------------------------------------
# Task 6: K-Nearest Neighbors (KNN) Classification
# Objective: Understand and implement KNN for classification
# Tools: Scikit-learn, Pandas, Matplotlib
# ---------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Load dataset (Iris dataset)
# ---------------------------------------------------------

iris = load_iris()
X = iris.data
y = iris.target

# Convert to DataFrame (optional for better view)
df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

print("Dataset Sample:")
print(df.head())

# ---------------------------------------------------------
# 2. Train-Test Split
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ---------------------------------------------------------
# 3. Feature Scaling (Important for KNN)
# ---------------------------------------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Train KNN Model for k=5
# ---------------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("\n=== KNN Classifier (k=5) ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------
# 5. Find best value of K
# ---------------------------------------------------------

k_values = range(1, 20)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred_k = model.predict(X_test)
    accuracies.append(accuracy_score(y_test, y_pred_k))

# ---------------------------------------------------------
# 6. Plot Accuracy vs K
# ---------------------------------------------------------

plt.figure(figsize=(8,5))
plt.plot(k_values, accuracies, marker='o')
plt.title("KNN Accuracy vs K")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()

print("\nBest K =", k_values[np.argmax(accuracies)])
print("Best Accuracy =", max(accuracies))
