# 1. Import Required Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# 2. Load Dataset
df = pd.read_csv('Iris.csv')

# 3. Display Basic Information
print("=== Dataset Head ===")
print(df.head())

print("\n=== Shape of Dataset ===")
print(df.shape)

print("\n=== Dataset Info ===")
print(df.info())

# 4. Data Preprocessing

# (A) Check Missing Values
print("\n=== Missing Values ===")
print(df.isnull().sum())

# (B) Statistical Summary
print("\n=== Statistical Summary ===")
print(df.describe())

# (C) Data Types
print("\n=== Data Types ===")
print(df.dtypes)

# 5. Data Cleaning

# Drop ID column if present
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)

# 6. Data Normalization (Min-Max Scaling)

scaler = MinMaxScaler()
numeric_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']

df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\n=== Normalized Data (First 5 Rows) ===")
print(df.head())

# 7. Convert Categorical to Numerical

le = LabelEncoder()
df['Species'] = le.fit_transform(df['Species'])

print("\n=== After Label Encoding ===")
print(df.head())

print("\nEncoded Classes:")
for i, class_name in enumerate(le.classes_):
    print(f"{class_name} -> {i}")

# 8. Final Check

print("\n=== Final Missing Values ===")
print(df.isnull().sum())

print("\n=== Final Data Types ===")
print(df.dtypes)