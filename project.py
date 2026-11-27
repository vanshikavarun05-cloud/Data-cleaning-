import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('data/dataset.csv')

# Show first 5 rows
print(df.head())

# Check missing values
print(df.isnull().sum())

# Dataset information
print(df.info())

# -----------------------------
# Visualization 1: Correlation Heatmap
# -----------------------------

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')
plt.show()

# -----------------------------
# Visualization 2: Score Distribution
# -----------------------------

df[['math score', 'reading score', 'writing score']].hist(
    figsize=(10,6)
)

plt.suptitle('Score Distributions')
plt.show()

# -----------------------------
# Visualization 3: Gender Count
# -----------------------------

plt.figure(figsize=(6,4))

sns.countplot(x='gender', data=df)

plt.title('Gender Distribution')
plt.show()

# -----------------------------
# Visualization 4: Math vs Reading
# -----------------------------

plt.figure(figsize=(7,5))

sns.scatterplot(
    x='math score',
    y='reading score',
    hue='gender',
    data=df
)

plt.title('Math Score vs Reading Score')
plt.show()