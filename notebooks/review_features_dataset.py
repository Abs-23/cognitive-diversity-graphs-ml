import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/processed/features.csv")

# Check head of dataset
print(df.head())

# Check class balance
print("\nClass distribution:")
print(df["persona"].value_counts())

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Quick stats summary
print("\nStatistical Summary:")
print(df.describe())

print("\nAverage Feature Values by Persona:")
grouped_means = df.groupby("persona").mean(numeric_only=True)
print(grouped_means)

# Pairplot to visualize feature distribution per persona
sns.pairplot(df, hue="persona", diag_kind="kde")
plt.suptitle("Pairwise Feature Distributions by Persona", y=1.02)
plt.show()

