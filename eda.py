# =========================================
# ONLINE SHOPPERS EDA PROJECT
# =========================================

# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 2. LOAD DATA
# ==============================
df_raw = pd.read_csv("online_shoppers.csv")
df = pd.read_csv("processed_online_shoppers.csv")
# ==============================
# CHECK NUMBER OF ROWS
# ==============================

print("\n===== DATASET SIZE =====")

print("Raw dataset shape:", df_raw.shape)
print("Processed dataset shape:", df.shape)

rows_removed = df_raw.shape[0] - df.shape[0]

print("Rows removed after preprocessing:", rows_removed)
# ==============================
# 3. OVERVIEW DATA
# ==============================
print("===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATA INFO =====")
print(df.info())

print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe())

# ==============================
# 4. CHECK MISSING VALUES
# ==============================
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# ==============================
# 5. EDA ANALYSIS
# ==============================

# VisitorType vs Revenue
print("\n===== VisitorType vs Revenue =====")
print(df.groupby('VisitorType')['Revenue'].mean())

# Weekend vs Revenue
print("\n===== Weekend vs Revenue =====")
print(df.groupby('Weekend')['Revenue'].mean())

# Month vs Revenue
print("\n===== Month vs Revenue =====")
print(df.groupby('Month')['Revenue'].mean())

# ExitRates vs Revenue
print("\n===== ExitRates vs Revenue =====")
print(df.groupby('Revenue')['ExitRates'].mean())

# PageValues vs Revenue
print("\n===== PageValues vs Revenue =====")
print(df.groupby('Revenue')['PageValues'].mean())

# TotalTime vs Revenue
print("\n===== TotalTime vs Revenue =====")
print(df.groupby('Revenue')['TotalTime'].mean())

# =========================================
# 6. VISUALIZATION
# =========================================

# -----------------------------------------
# 1. BAR CHART - VisitorType vs Revenue
# -----------------------------------------
plt.figure(figsize=(8,5))
sns.barplot(x='VisitorType', y='Revenue', data=df)
plt.title("Revenue by Visitor Type")
plt.xlabel("Visitor Type")
plt.ylabel("Average Revenue")
plt.show()

# -----------------------------------------
# 2. BAR CHART - Month vs Revenue
# -----------------------------------------
plt.figure(figsize=(10,5))
sns.barplot(x='Month', y='Revenue', data=df)
plt.title("Revenue by Month")
plt.xlabel("Month")
plt.ylabel("Average Revenue")
plt.xticks(rotation=45)
plt.show()

# -----------------------------------------
# 3. BAR CHART - Weekend vs Revenue
# -----------------------------------------
plt.figure(figsize=(6,5))
sns.barplot(x='Weekend', y='Revenue', data=df)
plt.title("Revenue by Weekend")
plt.xlabel("Weekend")
plt.ylabel("Average Revenue")
plt.show()

# -----------------------------------------
# 4. BOXPLOT - ExitRates vs Revenue
# -----------------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x='Revenue', y='ExitRates', data=df)
plt.title("ExitRates vs Revenue")
plt.show()

# -----------------------------------------
# 5. BOXPLOT - PageValues vs Revenue
# -----------------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x='Revenue', y='PageValues', data=df)
plt.title("PageValues vs Revenue")
plt.show()

# -----------------------------------------
# 6. HISTOGRAM - TotalTime
# -----------------------------------------
plt.figure(figsize=(10,5))
sns.histplot(df['TotalTime'], bins=30, kde=True)
plt.title("Distribution of TotalTime")
plt.xlabel("Total Time")
plt.show()

# -----------------------------------------
# 7. SCATTERPLOT - TotalTime vs PageValues
# -----------------------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(
    x='TotalTime',
    y='PageValues',
    hue='Revenue',
    data=df
)
plt.title("TotalTime vs PageValues")
plt.show()

# -----------------------------------------
# 8. HEATMAP CORRELATION
# -----------------------------------------
plt.figure(figsize=(12,8))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()

# =========================================
# 7. INSIGHTS
# =========================================
print("\n===== INSIGHTS =====")

print("""
1. New_Visitor has the highest purchase rate (~24.9%).

2. Users visiting on weekends have a slightly higher chance of purchasing.

3. November has the highest conversion rate (~25.5%),
   possibly due to holiday sales and promotions.

4. Users with lower ExitRates are more likely to purchase.

5. Purchased users have much higher PageValues than non-purchased users.

6. Users spending more time on the website (TotalTime)
   tend to purchase more frequently.

7. TotalTime and PageValues are important indicators
   of customer purchasing intention.
""")