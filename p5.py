# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Load dataset
try:
    df = pd.read_csv('Social_Network_Ads.csv')
except FileNotFoundError:
    print("Error: Dataset not found. Place Social_Network_Ads.csv in same folder.")
    exit()

print('=== Dataset Head ===')
print(df.head())

print('\nShape:', df.shape)

# Features and Target
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train Model
classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, y_train)

# Predict
y_pred = classifier.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print('\n=== Confusion Matrix ===')
print(cm)

TP = cm[1][1]
TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]

# Safe Calculations
accuracy = (TP + TN) / (TP + TN + FP + FN)
error_rate = (FP + FN) / (TP + TN + FP + FN)
precision = TP / (TP + FP) if (TP + FP) != 0 else 0
recall = TP / (TP + FN) if (TP + FN) != 0 else 0
f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0

print('\n=== Evaluation Metrics ===')
print(f'TP={TP}, TN={TN}, FP={FP}, FN={FN}')
print(f'Accuracy   : {accuracy:.4f} ({accuracy*100:.2f}%)')
print(f'Error Rate : {error_rate:.4f} ({error_rate*100:.2f}%)')
print(f'Precision  : {precision:.4f}')
print(f'Recall     : {recall:.4f}')
print(f'F1 Score   : {f1:.4f}')

# Sklearn Accuracy (verification)
print(f'\nSklearn Accuracy: {accuracy_score(y_test, y_pred):.4f}')

# Classification Report
print('\n=== Classification Report ===')
print(classification_report(y_test, y_pred))