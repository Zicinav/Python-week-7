# =========================
# Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib
# =========================

# 📌 Task 0: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # optional but makes plots nicer
from sklearn.datasets import load_iris

# =========================
# Task 1: Load and Explore the Dataset
# =========================

# Load Iris dataset from sklearn and convert to Pandas DataFrame
iris = load_iris(as_frame=True)
df = iris.frame  # dataframe with features + target
df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # add species column

print("First 5 rows of dataset:")
print(df.head(), "\n")

print("Dataset info:")
print(df.info(), "\n")

print("Checking for missing values:")
print(df.isnull().sum(), "\n")

# Clean data (Iris dataset has no missing values, but if it did we could do:)
# df = df.dropna() OR df = df.fillna(value)

# =========================
# Task 2: Basic Data Analysis
# =========================

# Summary statistics
print("Statistical Summary:")
print(df.describe(), "\n")

# Group by species and calculate mean
species_means = df.groupby("species").mean(numeric_only=True)
print("Mean values by species:")
print(species_means, "\n")

# =========================
# Task 3: Data Visualization
# =========================

# 1. Line Chart (just for demo, using cumulative mean of sepal length)
df['sepal length (cm)'].expanding().mean().plot(title="Trend of Sepal Length Mean Over Records")
plt.xlabel("Record Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# 2. Bar Chart (average petal length per species)
species_means['petal length (cm)'].plot(kind="bar", title="Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
df['sepal width (cm)'].plot(kind="hist", bins=15, alpha=0.7, title="Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.show()

# 4. Scatter Plot (relationship between sepal length and petal length)
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], c=df['target'], cmap='viridis')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species")
plt.show()

# =========================
# Findings / Observations
# =========================
# 1. The dataset has no missing values.
# 2. Different species show distinct averages in petal and sepal sizes.
# 3. Histograms suggest some features (like petal length) are strongly species-dependent.
# 4. Scatter plot shows clear clustering of species, useful for classification tasks.
