# =====================================================
# Disease Prediction System using Machine Learning
# =====================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# Step 1: Load Dataset
# =====================================================

df = pd.read_csv("dataset/diabetes.csv")

print("========== First 5 Rows ==========")
print(df.head())

print("\n========== Dataset Information ==========")
print(df.info())

print("\n========== Missing Values ==========")
print(df.isnull().sum())

# =====================================================
# Step 2: Data Preprocessing
# =====================================================

# Replace 0 values with NaN in important columns
columns_to_replace = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

for col in columns_to_replace:
    df[col] = df[col].replace(0, np.nan)

# Fill missing values with mean
for col in columns_to_replace:
    df[col] = df[col].fillna(df[col].mean())

print("\n========== Missing Values After Cleaning ==========")
print(df.isnull().sum())

# =====================================================
# Step 3: Exploratory Data Analysis (EDA)
# =====================================================

# Diabetes count
plt.figure(figsize=(6, 4))
sns.countplot(x='Outcome', data=df)
plt.title("Diabetes Count")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.show()

# Glucose Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Glucose'], bins=30, kde=True)
plt.title("Glucose Distribution")
plt.show()

# BMI Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['BMI'], bins=30, kde=True)
plt.title("BMI Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# =====================================================
# Step 4: Feature Engineering / Selection
# =====================================================

# Feature importance analysis
print("\n========== Feature Correlation with Outcome ==========")
print(df.corr()['Outcome'].sort_values(ascending=False))

# Separate features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# =====================================================
# Step 5: Feature Scaling (Normalization)
# =====================================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =====================================================
# Step 6: Train-Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# Step 7: Logistic Regression Model
# =====================================================

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\n========== Logistic Regression ==========")
print("Accuracy:", lr_accuracy * 100)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# =====================================================
# Step 8: Decision Tree Model
# =====================================================

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\n========== Decision Tree ==========")
print("Accuracy:", dt_accuracy * 100)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

# =====================================================
# Step 9: Random Forest Model
# =====================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\n========== Random Forest ==========")
print("Accuracy:", rf_accuracy * 100)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

# =====================================================
# Step 10: Model Comparison
# =====================================================

print("\n========== Model Comparison ==========")

print(f"Logistic Regression Accuracy : {lr_accuracy * 100:.2f}%")
print(f"Decision Tree Accuracy       : {dt_accuracy * 100:.2f}%")
print(f"Random Forest Accuracy       : {rf_accuracy * 100:.2f}%")

# =====================================================
# Step 11: Disease Prediction System
# =====================================================

print("\n========== Disease Prediction ==========")

# Sample Patient Data
# Features:
# Pregnancies
# Glucose
# BloodPressure
# SkinThickness
# Insulin
# BMI
# DiabetesPedigreeFunction
# Age

sample_data = np.array([
    [2, 120, 70, 20, 79, 25.0, 0.5, 30]
])

# Apply scaling
sample_data = scaler.transform(sample_data)

# Predict using Random Forest
prediction = rf_model.predict(sample_data)

if prediction[0] == 1:
    print("Patient has Diabetes")
else:
    print("Patient does NOT have Diabetes")

# =====================================================
# Project Completed
# =====================================================

print("\n========== Project Execution Completed ==========")