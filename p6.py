# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Load Dataset
try:
    df = pd.read_csv('Iris.csv')
except FileNotFoundError:
    print("Error: Iris.csv not found. Place it in the same folder.")
    exit()

# Drop Id column if present
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)

print("=== Dataset Head ===")
print(df.head())

print("\n=== Dataset Info ===")
print(df.info())

print("\n=== Missing Values ===")
print(df.isnull().sum())

# Handle missing values (if any)
df = df.fillna(df.mean(numeric_only=True))

# Features and Target
X = df.drop('Species', axis=1)
y = df['Species']

# Encode target (optional but exam-friendly)
le = LabelEncoder()
y = le.fit_transform(y)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train Naive Bayes Model
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# Predict
y_pred = gnb.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n=== Confusion Matrix ===")
print(cm)

# Evaluation Metrics
acc = accuracy_score(y_test, y_pred)
err = 1 - acc

print("\n=== Evaluation Metrics ===")
print(f"Accuracy   : {acc:.4f} ({acc*100:.2f}%)")
print(f"Error Rate : {err:.4f} ({err*100:.2f}%)")

# Classification Report
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# Show class mapping
print("\n=== Class Labels ===")
for i, cls in enumerate(le.classes_):
    print(f"{cls} -> {i}")