# Import Libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Dataset
try:
    df = pd.read_csv('BostonHousing.csv')
except FileNotFoundError:
    print("Error: BostonHousing.csv not found. Place it in the same folder.")
    exit()

print("=== Dataset Head ===")
print(df.head())

print("\nShape:", df.shape)

print("\n=== Dataset Info ===")
print(df.info())

print("\n=== Statistical Summary ===")
print(df.describe())

print("\n=== Missing Values ===")
print(df.isnull().sum())

# 2. Handle Missing Values (if any)
df = df.fillna(df.mean(numeric_only=True))

# 3. Features and Target
X = df.drop('medv', axis=1)
y = df['medv']

# 4. Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size :", X_test.shape)

# 5. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predictions
y_pred = model.predict(X_test)

# 7. Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2_test = r2_score(y_test, y_pred)

# Train R2 (important insight)
y_train_pred = model.predict(X_train)
r2_train = r2_score(y_train, y_train_pred)

print("\n=== Model Evaluation ===")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R^2 (Test)  : {r2_test:.4f}")
print(f"R^2 (Train) : {r2_train:.4f}")

# 8. Coefficients
print("\n=== Feature Coefficients ===")
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})
print(coef_df.to_string(index=False))

print(f"\nIntercept: {model.intercept_:.4f}")

# 9. Predictions vs Actual
print("\n=== Sample Predictions vs Actual ===")
results = pd.DataFrame({
    'Actual': y_test.iloc[:10].values,
    'Predicted': np.round(y_pred[:10], 2)
})
print(results.to_string(index=False))