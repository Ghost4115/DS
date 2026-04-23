import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
# Load Titanic dataset from Seaborn
titanic = sns.load_dataset('titanic')
print('=== Dataset Info ===')
print(titanic.head())
print('\nShape:', titanic.shape)
print('\nColumns:', list(titanic.columns))
print('\n=== Survival by Gender ===')
print(titanic.groupby('sex')['survived'].value_counts())
print('\n=== Survival by Class ===')
print(titanic.groupby('pclass')['survived'].value_counts())
# Plot histogram for fare
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sns.histplot(titanic['fare'], bins=40, kde=True, color='steelblue')
plt.title('Distribution of Ticket Fare')
plt.xlabel('Fare'); plt.ylabel('Frequency')
plt.subplot(1, 2, 2)
sns.countplot(x='survived', hue='sex', data=titanic, palette='Set2')
plt.title('Survival Count by Gender')
plt.xlabel('Survived (0=No, 1=Yes)')
plt.tight_layout()
plt.savefig('titanic_analysis.png', dpi=100)
plt.show()
print('\nPlots saved.')
