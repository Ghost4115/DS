# Import Libraries
import pandas as pd
import numpy as np

# Create Dataset
data = {
    'StudentID': [1,2,3,4,5,6,7,8,9,10],
    'Math': [85, np.nan, 78, 92, 200, 55, 88, np.nan, 76, 95],
    'Science': [90, 72, np.nan, 88, 79, 60, 91, 85, np.nan, 98],
    'English': [75, 68, 80, np.nan, 77, 200, 82, 79, 70, np.nan]
}

df = pd.DataFrame(data)

print("=== Original Dataset ===")
print(df)

# Missing values
print("\n=== Missing Values ===")
print(df.isnull().sum())

# Fill missing values (FIXED)
for col in ['Math','Science','English']:
    df[col] = df[col].fillna(df[col].median())

# Handle inconsistencies (>100)
for col in ['Math','Science','English']:
    df[col] = df[col].apply(lambda x: np.nan if x > 100 else x)
    df[col] = df[col].fillna(df[col].median())

print("\n=== After Cleaning ===")
print(df)

# Outlier Detection
print("\n=== Outlier Detection (IQR) ===")
for col in ['Math','Science','English']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    print(f"{col}: Bounds=[{lower:.1f}, {upper:.1f}]")

# Log Transformation
df['Math_log'] = np.log1p(df['Math'])
df['Science_log'] = np.log1p(df['Science'])

print("\n=== After Log Transformation ===")
print(df[['StudentID','Math','Math_log','Science','Science_log']])