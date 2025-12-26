
# TASK 3 : DATA VISUALIZATION


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load dataset

df = pd.read_csv("data.csv")

print("Dataset loaded successfully")
print("\nColumns available in dataset:")
print(df.columns)


sns.set_style("whitegrid")


# Identify columns safely

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object"]).columns


# 1. BAR CHART (Categorical)

if len(categorical_cols) > 0:
    cat_col = categorical_cols[0]

    plt.figure()
    sns.countplot(x=df[cat_col])
    plt.title(f"Count Distribution of {cat_col}")
    plt.xlabel(cat_col)
    plt.ylabel("Count")
    plt.show()

    

# 2. HISTOGRAM (Numeric)

if len(numeric_cols) > 0:
    num_col = numeric_cols[0]

    plt.figure()
    plt.hist(df[num_col], bins=10)
    plt.title(f"Distribution of {num_col}")
    plt.xlabel(num_col)
    plt.ylabel("Frequency")
    plt.show()

    

# 3. SCATTER PLOT (Relationship)

if len(numeric_cols) >= 2:
    x_col = numeric_cols[0]
    y_col = numeric_cols[1]

    plt.figure()
    plt.scatter(df[x_col], df[y_col])
    plt.title(f"{x_col} vs {y_col}")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.show()

    

# 4. LINE CHART (Trend)

if len(numeric_cols) > 0:
    plt.figure()
    plt.plot(df[numeric_cols[0]])
    plt.title("Trend Analysis")
    plt.xlabel("Index")
    plt.ylabel(numeric_cols[0])
    plt.show()

    


# 5. BOX PLOT (Outliers)

if len(numeric_cols) > 0:
    plt.figure()
    sns.boxplot(y=df[numeric_cols[0]])
    plt.title(f"Outlier Detection in {numeric_cols[0]}")
    plt.ylabel(numeric_cols[0])
    plt.show()

    
print("\nTASK 3: Data Visualization completed successfully ✅")
