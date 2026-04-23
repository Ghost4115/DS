# Import Libraries
import pandas as pd
import numpy as np

# Load Dataset
try:
    df = pd.read_csv('Iris.csv')
except FileNotFoundError:
    print("Error: Iris.csv not found. Place file in same folder.")
    exit()

# Basic Info
print("=== Dataset Info ===")
print(df.info())

# Descriptive Statistics (Entire Dataset)
print("\n=== Descriptive Statistics (Entire Dataset) ===")
print(df.describe())

# Group by Species and compute statistics
print("\n=== Statistics Grouped by Species ===")

species_stats = df.groupby('Species').agg({
    'SepalLengthCm': ['mean','median','std','min','max'],
    'PetalLengthCm': ['mean','std']
})

print(species_stats)

# Percentiles
print("\n=== Percentiles of SepalLengthCm ===")
print(df['SepalLengthCm'].quantile([0.25, 0.50, 0.75]))

# Per-Species Detailed Statistics

for species in df['Species'].unique():
    print(f"\n=== {species} Statistics ===")
    print(df[df['Species'] == species].describe())