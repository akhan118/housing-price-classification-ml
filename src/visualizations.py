import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv("Train.csv")

# Create directory for visualizations (if it doesn't exist already)
import os
if not os.path.exists('visualization_plots'):
    os.makedirs('visualization_plots')

# 1. Univariate Visualization
plt.figure(figsize=(8,5))
sns.histplot(data['SalePrice'], bins=30, kde=True)
plt.title("Distribution of House Sale Prices")
plt.xlabel("Sale Price")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("visualization_plots/univariate_saleprice_distribution.png")
plt.show()

# 2. Bivariate Visualization
plt.figure(figsize=(8,5))
sns.scatterplot(x='GrLivArea', y='SalePrice', data=data)
plt.title("Above Grade Living Area vs Sale Price")
plt.xlabel("GrLivArea (Sq. Ft.)")
plt.ylabel("Sale Price")
plt.tight_layout()
plt.savefig("visualization_plots/bivariate_grlivarea_saleprice.png")
plt.show()

# 3. Multivariate Visualization
# Create price category column if it doesn't exist
if 'PriceCategory' not in data.columns:
    # Define price categories based on quartiles
    q1 = data['SalePrice'].quantile(0.33)
    q2 = data['SalePrice'].quantile(0.66)
    
    def categorize_price(price):
        if price <= q1:
            return 'Low'
        elif price <= q2:
            return 'Medium'
        else:
            return 'High'
    
    data['PriceCategory'] = data['SalePrice'].apply(categorize_price)

plt.figure(figsize=(8,5))
sns.boxplot(x='PriceCategory', y='SalePrice', data=data)
plt.title("Sale Price by Price Category")
plt.xlabel("Price Category")
plt.ylabel("Sale Price")
plt.tight_layout()
plt.savefig("visualization_plots/multivariate_saleprice_by_category.png")
plt.show()

print("Visualizations completed and saved in the 'visualization_plots' directory.")
