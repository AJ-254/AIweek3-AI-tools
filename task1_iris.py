# task1_iris.py
# Classical ML with Scikit-learn: Decision Tree on the Iris dataset.

"""
This script:
- Loads the Iris dataset (from sklearn)
- Handles missing values (demonstration)
- Encodes labels (if needed)
- Splits data into train/test
- Trains a Decision Tree classifier
- Evaluates with accuracy, precision, recall and shows a classification report
- Prints a few sample predictions
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix

# ---------------------------
# 1. Load data
# ---------------------------
iris = load_iris(as_frame=True)   # returns a Bunch with .data (DataFrame) and .target
X = iris.data                    # features (pandas DataFrame)
y = iris.target                  # numeric labels (0,1,2)
target_names = iris.target_names # species names

# For readability, convert to a single DataFrame
df = X.copy()
df['species'] = y
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# ---------------------------
# 2. Handle missing values (if any)
# ---------------------------
missing_counts = df.isnull().sum()
print("Missing values per column:")
print(missing_counts, "\n")

# ---------------------------
# 3. Features (X) and Labels (y)
# ---------------------------
X = df.drop(columns=['species']).values   # convert to numpy array for sklearn
y = df['species'].values                  # numeric labels already (0,1,2)

# ---------------------------
# 4. Train / Test split
# ---------------------------
# Keep 80% training, 20% testing. Use stratify=y to keep class proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}\n")

# ---------------------------
# 5. Train Decision Tree Classifier
# ---------------------------
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# ---------------------------
# 6. Evaluate model
# ---------------------------
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
# For multi-class, use average='macro' for precision/recall across classes
prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec = recall_score(y_test, y_pred, average='macro', zero_division=0)

print("Evaluation Metrics:")
print(f"- Accuracy : {acc:.4f}")
print(f"- Precision: {prec:.4f} (macro average)")
print(f"- Recall   : {rec:.4f} (macro average)\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred), "\n")

# ---------------------------
# 7. Show a few sample predictions
# ---------------------------
print("Sample predictions (first 5 test rows):")
for i in range(min(5, X_test.shape[0])):
    sample = X_test[i].reshape(1, -1)
    pred = clf.predict(sample)[0]
    true_label = y_test[i]
    print(f"Input features: {sample.flatten().tolist()}")
    print(f"Predicted: {target_names[pred]}  |  Actual: {target_names[true_label]}\n")

