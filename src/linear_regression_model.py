"""
Linear Regression Model for Housing Price Prediction
---------------------------------------------------
This module implements a Linear Regression model for continuous housing price prediction
using the features from the data processing pipeline.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression


def train_evaluate_linear_regression(X, y, random_state=42):
    """
    Train and evaluate a Linear Regression model for continuous house price prediction.
    
    Parameters:
    -----------
    X : pandas DataFrame
        Feature matrix with selected features
    y : pandas Series
        Target variable (SalePrice)
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    dict
        Dictionary containing model, metrics, and evaluation results
    """
    print("\n" + "="*80)
    print("LINEAR REGRESSION MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    # Verify that inputs are valid
    if X is None or y is None:
        print("Error: Feature matrix X or target variable y is None.")
        return None
    
    if len(X) == 0 or len(y) == 0:
        print("Error: Empty feature matrix X or target variable y.")
        return None
    
    print(f"Using {X.shape[1]} features for linear regression.")
    print(f"Target variable: SalePrice (continuous)")
    print(f"SalePrice range: ${y.min()} to ${y.max()}, mean: ${y.mean():.2f}")
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Train linear regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = lr_model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Print metrics
    print("\nLinear Regression Performance Metrics:")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate feature importance (coefficients)
    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': lr_model.coef_
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    # Print top features
    print("\nTop 10 most influential features by coefficient magnitude:")
    print(coefficients.head(10))
    
    # Plot actual vs predicted prices
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Linear Regression: Actual vs Predicted Housing Prices')
    plt.savefig('linear_regression_predictions.png')
    plt.close()
    
    # Plot residuals
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Linear Regression Residual Plot')
    plt.savefig('linear_regression_residuals.png')
    plt.close()
    
    # Plot histogram of residuals
    plt.figure(figsize=(10, 6))
    plt.hist(residuals, bins=30, alpha=0.7, color='blue')
    plt.axvline(x=0, color='r', linestyle='--')
    plt.xlabel('Residual Value')
    plt.ylabel('Frequency')
    plt.title('Histogram of Residuals')
    plt.savefig('linear_regression_residuals_histogram.png')
    plt.close()
    
    # Store results
    results = {
        'model': lr_model,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'coefficients': coefficients,
        'feature_names': X.columns.tolist()
    }
    
    return results
