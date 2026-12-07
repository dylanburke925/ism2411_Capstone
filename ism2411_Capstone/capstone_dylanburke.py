import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/capstone_retail.csv")

print(df.head())
print(df.info())

print(df.shape)
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())

# 2. CLEAN

# Changed column names to reduce potential errors
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Removed duplicates to prevent duplicate transactions
df = df.drop_duplicates()

print(df.columns)
print(df.shape)

# Date accuracy for accurate sales tracking
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["order_date"])

# Price conversion for accurate calculations
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",","", regex=False).astype(float)

# Incorrect quantities affect data accuracy
df = df[df["quantity_sold"] != 9999]

# Median is a replacement for missing values
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Preserves existing data
df["region"] = df["region"].fillna("Unknown")

# Ensures consistent data
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Keeps the focus on relevant data
df = df[df["unit_price"] >= 0]

# Makes data ready for analysis
print(df.isnull().sum())
print(df.describe())
print(df.shape)
print(df["product_category"].value_counts())

# Creates information to analyze sales
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# 4. DESCRIPTIVE SUMMARY

# Summarizes the data
print(df.describe())
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# First Business Question: What category has the most revenue?
# Revenue by category
category_revenue = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
print(category_revenue)
category_revenue.plot(kind="bar")
plt.title("Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("charts/category_revenue.png")
plt.close()

# Second Business Question: How does revenue evolve throughout the months?
# Shows revenue trends
monthly_revenue = df.groupby("month")["revenue"].sum()
print(monthly_revenue)
monthly_revenue.plot(kind="line", marker="o")
plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("charts/monthly_revenue.png")
plt.close()

# Third Business Question: How does revenue vary by customer segment?
# Revenue by segment
segment_revenue = df.groupby("customer_segment")["revenue"].sum().sort_values(ascending=False)
print(segment_revenue)
segment_revenue.plot(kind="bar")
plt.title("Revenue by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("charts/segment_revenue.png")
plt.close()

# Export cleaned data
df.to_csv("data/cleaned_retail.csv", index=False)
