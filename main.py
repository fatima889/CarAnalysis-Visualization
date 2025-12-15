# Complete Vehicle Data Analysis & Visualization
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Step 1: Load the dataset
# -------------------------
df = pd.read_csv("car_sales.csv")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# -------------------------
# Step 2: Handle Missing Data
# -------------------------
num_cols = ['Sales_in_thousands', '__year_resale_value', 'Price_in_thousands',
            'Engine_size', 'Horsepower', 'Wheelbase', 'Width', 'Length',
            'Curb_weight', 'Fuel_capacity', 'Fuel_efficiency', 'Power_perf_factor']

# Fill numerical missing values with mean
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())


# Fill categorical missing values with "Unknown"
df['Manufacturer'] = df['Manufacturer'].fillna("Unknown")
df['Vehicle_type'] = df['Vehicle_type'].fillna("Unknown")
df['Model'] = df['Model'].fillna("Unknown")

# -------------------------
# Step 3: Basic Statistics
# -------------------------
print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Vehicle Count by Manufacturer ---")
print(df['Manufacturer'].value_counts())

print("\n--- Vehicle Count by Type ---")
print(df['Vehicle_type'].value_counts())

# -------------------------
# Step 4: Correlation Analysis
# -------------------------
plt.figure(figsize=(12,8))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix of Vehicle Attributes")
plt.show()

# -------------------------
# Step 5: Visualizations
# -------------------------

# 1. Top Manufacturers by Sales
top_sales = df.groupby('Manufacturer')['Sales_in_thousands'].sum().sort_values(ascending=False)
plt.figure(figsize=(12,6))
sns.barplot(x=top_sales.index, y=top_sales.values, palette='viridis')
plt.xticks(rotation=90)
plt.ylabel("Total Sales (thousands)")
plt.title("Total Sales by Manufacturer")
plt.show()

# 2. Price Distribution
plt.figure(figsize=(10,6))
sns.histplot(df['Price_in_thousands'], bins=30, kde=True, color='skyblue')
plt.title("Distribution of Vehicle Prices")
plt.xlabel("Price (thousands)")
plt.show()

# 3. Horsepower vs Power Performance Factor
plt.figure(figsize=(10,6))
sns.scatterplot(data=df, x='Horsepower', y='Power_perf_factor', hue='Manufacturer', s=100)
plt.title("Horsepower vs Power Performance Factor")
plt.show()

# 4. Fuel Efficiency vs Engine Size
plt.figure(figsize=(10,6))
sns.scatterplot(data=df, x='Engine_size', y='Fuel_efficiency', hue='Vehicle_type', s=80)
plt.title("Fuel Efficiency vs Engine Size")
plt.show()

# 5. Vehicle Type Distribution
plt.figure(figsize=(8,6))
sns.countplot(data=df, x='Vehicle_type', palette='Set2')
plt.title("Vehicle Type Count")
plt.show()

# -------------------------
# Step 6: Advanced Insights
# -------------------------

# Top 5 Vehicles by Power Performance Factor
top_perf = df[['Manufacturer','Model','Power_perf_factor']].sort_values(by='Power_perf_factor', ascending=False).head(5)
print("\n--- Top 5 Vehicles by Power Performance Factor ---")
print(top_perf)

# Average Price per Manufacturer
avg_price = df.groupby('Manufacturer')['Price_in_thousands'].mean().sort_values(ascending=False)
print("\n--- Average Price per Manufacturer ---")
print(avg_price)

# Fuel Efficiency vs Price Correlation
fuel_price_corr = df[['Fuel_efficiency', 'Price_in_thousands']].corr().iloc[0,1]
print(f"\nCorrelation between Fuel Efficiency and Price: {fuel_price_corr:.2f}")

# -------------------------
# Step 7: Save cleaned data
# -------------------------
#df.to_csv("vehicles_cleaned.csv", index=False)
#print("\nCleaned dataset saved as 'vehicles_cleaned.csv'")