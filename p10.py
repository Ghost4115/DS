import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv('Iris.csv')

# Drop Id if exists
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)

# Basic Info
print("=== Dataset Info ===")
print(df.info())

print("\nShape:", df.shape)

print("\nFeature Types:")
for col in df.columns:
    typ = 'Numeric' if df[col].dtype != 'object' else 'Categorical'
    print(f"{col}: {df[col].dtype} -> {typ}")

features = ['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm']

# -------------------------------
# 1. Histograms
# -------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for i, feat in enumerate(features):
    ax = axes[i//2][i%2]
    ax.hist(df[feat], bins=20, edgecolor='black')  # no color specified
    ax.set_title(f'Histogram of {feat}')
    ax.set_xlabel(feat)
    ax.set_ylabel('Frequency')

plt.suptitle('Feature Distributions - Iris Dataset', fontsize=14)
plt.tight_layout()
plt.savefig('iris_histograms.png', dpi=100)
plt.show()

# -------------------------------
# 2. Boxplots
# -------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for i, feat in enumerate(features):
    ax = axes[i//2][i%2]
    sns.boxplot(x='Species', y=feat, data=df, ax=ax)  # removed palette
    ax.set_title(f'Boxplot of {feat} by Species')
    ax.tick_params(axis='x', rotation=15)

plt.suptitle('Feature Boxplots by Species - Iris Dataset', fontsize=14)
plt.tight_layout()
plt.savefig('iris_boxplots.png', dpi=100)
plt.show()

print("\nHistograms and Boxplots saved successfully.")