import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.preprocessing import OneHotEncoder
# Load the dataset
df = pd.read_csv("Train.csv")

# Check shape and preview of the data
print(df.shape)
print(df.head())

# Remove the 'Id' column as it's not a predictive feature
print("\nRemoving 'Id' column as it's not a predictive feature...")
df.drop('Id', axis=1, inplace=True)

# Display initial missing values count (sorted in descending order)
print("Initial missing values in the dataset:")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)


# CATEGORICAL MISSING VALUES
# --------------------------
# Fill with 'None' for categorical features where NA means absence of the feature
# For example, missing value in 'PoolQC' means the house doesn't have a pool
cols_fill_none = [
    'PoolQC',       # Pool quality (NA = No Pool)
    'MiscFeature',  # Miscellaneous feature (NA = None)
    'Alley',        # Alley access (NA = No alley access)
    'Fence',        # Fence quality (NA = No Fence)
    'FireplaceQu',  # Fireplace quality (NA = No Fireplace)
    'GarageType',   # Garage type (NA = No Garage)
    'GarageFinish', # Garage finish (NA = No Garage)
    'GarageQual',   # Garage quality (NA = No Garage)
    'GarageCond',   # Garage condition (NA = No Garage)
    'BsmtQual',     # Basement quality (NA = No Basement)
    'BsmtCond',     # Basement condition (NA = No Basement)
    'BsmtExposure', # Basement exposure (NA = No Basement)
    'BsmtFinType1', # Basement finished area type 1 (NA = No Basement)
    'BsmtFinType2', # Basement finished area type 2 (NA = No Basement)
    'MasVnrType'    # Masonry veneer type (NA = None)
]

# Replace missing values with 'None' to represent absence
for col in cols_fill_none:
    df[col] = df[col].fillna("None")

print("\nMissing values after filling categorical NAs with 'None':")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)


# NUMERICAL MISSING VALUES
# -----------------------

# 1. GarageYrBlt - Year garage was built
# Strategy: Replace with 0 for houses with no garage
# Rationale: Houses without a garage don't have a build year, so 0 indicates absence
# Alternative strategies could include using the house build year or median
print("\nHandling GarageYrBlt missing values...")
print(f"Before: {df['GarageYrBlt'].isnull().sum()} missing values")
df['GarageYrBlt'] = df['GarageYrBlt'].fillna(0)
print(f"After: {df['GarageYrBlt'].isnull().sum()} missing values")

# 2. MasVnrArea - Masonry veneer area in square feet
# Strategy: Replace with 0 for houses with no masonry veneer
# Rationale: Missing value indicates no masonry veneer present
print("\nHandling MasVnrArea missing values...")
print(f"Before: {df['MasVnrArea'].isnull().sum()} missing values")
df['MasVnrArea'] = df['MasVnrArea'].fillna(0)
print(f"After: {df['MasVnrArea'].isnull().sum()} missing values")

# 3. Electrical - Electrical system
# Strategy: Replace with mode (most common value)
# Rationale: Only one missing value, mode is a reasonable assumption
print("\nHandling Electrical missing values...")
print(f"Before: {df['Electrical'].isnull().sum()} missing values")
mode_electrical = df['Electrical'].mode()[0]
print(f"Mode value being used: {mode_electrical}")
df['Electrical'] = df['Electrical'].fillna(mode_electrical)
print(f"After: {df['Electrical'].isnull().sum()} missing values")

# 4. LotFrontage - Linear feet of street connected to property
# Strategy: Replace with median value from the same neighborhood
# Rationale: Houses in the same area likely have similar lot frontage
# This is a more sophisticated imputation than using global mean/median
print("\nHandling LotFrontage missing values...")
print(f"Before: {df['LotFrontage'].isnull().sum()} missing values")
df['LotFrontage'] = df.groupby("Neighborhood")["LotFrontage"].transform(
    lambda x: x.fillna(x.median())
)
print(f"After: {df['LotFrontage'].isnull().sum()} missing values")

# Display final missing value count to confirm all have been handled
print("\nRemaining missing values in the dataset:")
missing_final = df.isnull().sum()
missing_final = missing_final[missing_final > 0]
if len(missing_final) > 0:
    print(missing_final)
else:
    print("None! All missing values have been successfully handled.")

# Check data types and categorical fields that need encoding
print("\n" + "="*50)
print("CATEGORICAL FIELDS THAT NEED ENCODING")
print("="*50)

# Display all object (categorical) columns
cat_columns = df.select_dtypes(include='object')
print(f"\nTotal categorical columns: {len(cat_columns.columns)}")
print("\nCategorical columns:")
print(list(cat_columns.columns))

# Display unique values counts for each categorical variable
print("\nUnique value counts for each categorical variable:")
for col in cat_columns.columns:
    unique_count = df[col].nunique()
    print(f"{col}: {unique_count} unique values")

# # Show sample values from some categorical fields
# print("\nSample values from selected categorical fields:")
# sample_cols = ['MSZoning', 'Street', 'LandContour', 'Neighborhood', 'HouseStyle', 'SaleType']
# for col in sample_cols:
#     print(f"\n{col} unique values:")
#     print(df[col].value_counts().head())


# Store the original SalePrice for regression modeling
print("\nPreserving original SalePrice for regression modeling...")
original_sale_price = df['SalePrice'].copy()

# Create price categories for classification
print("\nCategorizing prices into Low/Medium/High for classification...")
def categorize_price(price):
    if price < 130000:
        return 'Low'
    elif price < 200000:
        return 'Medium'
    else:
        return 'High'

df['PriceCategory'] = df['SalePrice'].apply(categorize_price)
print(df['PriceCategory'].value_counts())

print(f"Shape before encoding: {df.shape}")

# Perform one-hot encoding on all categorical features
df_encoded = pd.get_dummies(df, drop_first=True)

# Check the new shape
print(f"Shape after encoding: {df_encoded.shape}")


# Identify numerical columns
numeric_cols = df_encoded.select_dtypes(include=['int64', 'float64']).columns

# Initialize the scaler
scaler = StandardScaler()

# Scale numeric features only
df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])


# Keep original SalePrice for linear regression
# But keep it out of feature set to prevent data leakage
df_encoded['SalePrice'] = original_sale_price

# Separate features and target for classification
# Drop both the one-hot encoded price categories and SalePrice
X = df_encoded.drop(columns=['PriceCategory_Low', 'PriceCategory_Medium', 'PriceCategory_High', 'SalePrice'], errors='ignore')

# Use the original categorical target from df (not df_encoded)
y = df['PriceCategory']  # Multi-class target (Low, Medium, High)

# Train/test split for multi-class classification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ANOVA F-test for feature selection has already been performed
# No need for Random Forest feature importance here
# =============================================
# FEATURE SELECTION METHODS
# =============================================

# --------- ANOVA F-TEST FEATURE SELECTION ---------
# Make sure SalePrice is not in the feature set (to prevent data leakage)
X_for_selection = X.drop(columns=['SalePrice'], errors='ignore')

# Apply ANOVA F-test to select top features
selector = SelectKBest(score_func=f_classif, k=20)  # Choose top 20 features
X_new = selector.fit_transform(X_for_selection, y)

# Get selected feature names
selected_mask = selector.get_support()
selected_features_anova = X_for_selection.columns[selected_mask].tolist()

# Print top features selected by ANOVA
print("\nTop features selected by ANOVA F-test:")
for feature in selected_features_anova:
    print(feature)

# --------- CHI-SQUARE FEATURE SELECTION ---------
# Drop the encoded target columns and SalePrice to prevent data leakage
X_chi2 = df_encoded.drop(columns=['PriceCategory_Low', 'PriceCategory_Medium', 'PriceCategory_High', 'SalePrice'], errors='ignore')
y_chi2 = df['PriceCategory']

# Chi-Square requires non-negative values, so we use only non-negative features
X_chi2 = X_chi2.loc[:, X_chi2.min() >= 0]

# Select top 20 features using Chi-Square
selector_chi2 = SelectKBest(score_func=chi2, k=20)
selector_chi2.fit(X_chi2, y_chi2)

# Get selected feature names
selected_mask_chi2 = selector_chi2.get_support()
selected_features_chi2 = X_chi2.columns[selected_mask_chi2].tolist()

print("\nTop features selected by Chi-Square:")
for feat in selected_features_chi2:
    print(feat)


# =============================================
# =============================================
# COMPARE FEATURE SELECTION METHODS
# =============================================
# Import the comparison module
from feature_selection_comparison import evaluate_feature_selection_methods

# Create a dictionary of feature selection methods and their selected features
feature_selection_methods = {
    'ANOVA': selected_features_anova,
    'ChiSquare': selected_features_chi2
}

# Use the comparison module to evaluate and compare feature selection methods
results, best_method, selected_features_final = evaluate_feature_selection_methods(
    df_encoded=df_encoded,
    df=df,
    selected_features_dict=feature_selection_methods,
    random_state=42
)

print(f"\nSelected {len(selected_features_final)} features using {best_method} method")

# Final dataset with selected features
X = df_encoded[selected_features_final]
y = df['PriceCategory']
print(f"Final feature matrix shape: {X.shape}")
print(f"Target value counts:\n{y.value_counts()}")

# =============================================
# LOGISTIC REGRESSION MODEL
# =============================================
# Import the Logistic Regression module
from logistic_regression_model import train_evaluate_logistic_regression

# Train and evaluate the logistic regression model
log_reg_results = train_evaluate_logistic_regression(X, y)

print("\nLogistic Regression model training complete.")
print(f"Overall accuracy: {log_reg_results['accuracy']:.4f}")
print("Results saved to logistic_regression_confusion_matrix.png and logistic_regression_roc_curves.png")

# Extract model and encoder for future use
log_reg_model = log_reg_results['model']
log_reg_encoder = log_reg_results['encoder']

# Display feature importance from Logistic Regression
print("\nTop 5 features by Logistic Regression coefficient magnitude:")
print(log_reg_results['feature_importance'].head(5))

# =============================================
# LINEAR REGRESSION MODEL
# =============================================
# Import the Linear Regression module
from linear_regression_model import train_evaluate_linear_regression

# Note: SalePrice is already stored in df_encoded from earlier
# We'll use the same features selected by the best feature selection method for consistency
# But make sure to exclude SalePrice from the feature list if it's somehow included
regression_features = [f for f in selected_features_final if f != 'SalePrice']

# Train and evaluate the linear regression model
linear_reg_results = train_evaluate_linear_regression(
    X=df_encoded[regression_features],
    y=df_encoded['SalePrice'],
    random_state=42
)

print("\nLinear Regression model training complete.")
print(f"R² Score: {linear_reg_results['r2']:.4f}")
print(f"RMSE: {linear_reg_results['rmse']:.2f}")
print("Results saved to linear_regression_predictions.png and linear_regression_residuals.png")

# Extract model for future use
linear_reg_model = linear_reg_results['model']

# Display feature importance from Linear Regression
print("\nTop 5 features by Linear Regression coefficient magnitude:")
print(linear_reg_results['coefficients'].head(5))

# =============================================
# DEEP LEARNING CLASSIFIER MODEL
# =============================================
# Import the Deep Learning module
from deep_learning_classifier import train_evaluate_deep_learning

# Train and evaluate the deep learning classification model
print("\nTraining Deep Learning Classifier...")
deep_learning_results = train_evaluate_deep_learning(
    X=X,  # Use the same features selected for logistic regression
    y=y,  # Use the same target categories
    random_state=42
)

print("\nDeep Learning model training complete.")
print(f"Overall accuracy: {deep_learning_results['accuracy']:.4f}")
print(f"ROC AUC Score: {deep_learning_results['roc_auc']:.4f}")
print("Results saved to deep_learning_confusion_matrix.png")

# Extract model and encoder for future use
deep_learning_model = deep_learning_results['model']
deep_learning_encoder = deep_learning_results['encoder']

# =============================================
# ADVANCED DEEP NEURAL NETWORK MODEL
# =============================================
# Import the Deep Neural Network module
from deep_neural_network import train_evaluate_deep_neural_network

# Train and evaluate the advanced deep neural network model
print("\nTraining Advanced Deep Neural Network Classifier...")
deep_nn_results = train_evaluate_deep_neural_network(
    X=X,  # Use the same features selected for other models
    y=y,  # Use the same target categories
    random_state=42
)

print("\nAdvanced Deep Neural Network model training complete.")
print(f"Overall accuracy: {deep_nn_results['accuracy']:.4f}")
print(f"ROC AUC Score: {deep_nn_results['roc_auc']:.4f}")
print("Results saved to deep_nn_confusion_matrix.png and deep_nn_training_history.png")

# Extract model and encoder for future use
deep_nn_model = deep_nn_results['model']
deep_nn_encoder = deep_nn_results['encoder']

# =============================================
# COMPARE ALL MODELS
# =============================================
print("\n" + "="*80)
print("MODEL PERFORMANCE COMPARISON")
print("="*80)
print(f"Logistic Regression Accuracy: {log_reg_results['accuracy']:.4f}")
print(f"Simple Neural Network Accuracy: {deep_learning_results['accuracy']:.4f}")
print(f"Advanced Deep Neural Network Accuracy: {deep_nn_results['accuracy']:.4f}")
print(f"\nRegression Model R² Score: {linear_reg_results['r2']:.4f}")
print(f"Regression Model RMSE: ${linear_reg_results['rmse']:.2f}")

# Create a model comparison bar chart
plt.figure(figsize=(10, 6))
models = ['Logistic Regression', 'Simple Neural Network', 'Advanced Deep Neural Network']
accuracies = [log_reg_results['accuracy'], deep_learning_results['accuracy'], deep_nn_results['accuracy']]
bar_colors = ['#3498db', '#2ecc71', '#9b59b6']

bars = plt.bar(models, accuracies, color=bar_colors)
plt.ylim([0.5, 1.0])  # Set y-axis to start from 0.5 for better visual comparison
plt.title('Model Accuracy Comparison', fontsize=15)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.annotate(f'{height:.4f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=10)

plt.tight_layout()
plt.savefig('model_comparison.png')
plt.close()

print("\nModel comparison visualization saved to model_comparison.png")
print("\nAnalysis pipeline complete!")

