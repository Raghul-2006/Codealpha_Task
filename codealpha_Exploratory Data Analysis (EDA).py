
# TASK 2 : EXPLORATORY DATA ANALYSIS (EDA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
file_path = "/content/imdb_top_1000.csv"
df = pd.read_csv(file_path)

print("\nDataset loaded successfully")
print("Dataset shape:", df.shape)


# Understanding the data

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nFirst five records:")
print(df.head())


# Basic information and statistics

print("\nDataset information:")
df.info()

print("\nStatistical summary of numerical columns:")
print(df.describe())


# Missing values analysis

print("\nChecking missing values:")
missing_values = df.isnull().sum()
print(missing_values)

missing_percentage = (missing_values / len(df)) * 100
print("\nMissing values percentage:")
print(missing_percentage)


# Duplicate records

duplicate_rows = df.duplicated().sum()
print("\nNumber of duplicate rows:", duplicate_rows)


# Univariate analysis (distribution of numerical data)

numerical_columns = df.select_dtypes(include=np.number).columns

for column in numerical_columns:
    plt.figure()
    sns.histplot(df[column], kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.show()


# Bivariate analysis (correlation)

if len(numerical_columns) > 1:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numerical_columns].corr(), annot=True)
    plt.title("Correlation Matrix")
    plt.show()


# Outlier detection using boxplots

for column in numerical_columns:
    plt.figure()
    sns.boxplot(x=df[column])
    plt.title(f"Outliers in {column}")
    plt.show()

# Correlation values (hypothesis checking)

print("\nCorrelation values:")
print(df[numerical_columns].corr())


# Data quality summary

print("\nData Quality Summary")
print("Columns with missing values:", missing_values[missing_values > 0].count())
print("Duplicate rows:", duplicate_rows)
print("Total numerical columns:", len(numerical_columns))

print("\nEDA task completed successfully")
