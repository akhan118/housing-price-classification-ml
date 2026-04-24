"""
Regression Pipeline for Housing Price Prediction
-----------------------------------------------
This module implements a simple regression pipeline for continuous housing prices.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def train_regression_model(X, y, random_state=42):
    """
    Train a linear regression model for continuous house price prediction.
    
    Parameters:
    -----------
    X : DataFrame
        Features for regression
    y : Series
        Target variable (continuous SalePrice)
    random_state : int
        Random state for reproducibility
    
    Returns:
    --------
    dict
        Dictionary with model, metrics and results
    """
    print("\n" + "="*80)
    print("REGRESSION MODEL: LINEAR REGRESSION")
    print("="*80)
    
    print(f"Using {X.shape[1]} features for regression")
    print(f"Target variable: SalePrice (continuous)")
    print(f"SalePrice range: ${y.min():.2f} to ${y.max():.2f}, mean: ${y.mean():.2f}")
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Train linear regression
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Print metrics
    print("\nLinear Regression Performance:")
    print(f"Mean Squared Error (MSE): ${mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate feature importance (coefficients)
    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    # Print top features
    print("\nTop 5 most influential features by coefficient magnitude:")
    print(coefficients.head(5))
    
    # Plot actual vs predicted prices
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Linear Regression: Actual vs Predicted Housing Prices')
    plt.savefig('regression_prediction_plot.png')
    plt.close()
    
    # Store results
    results = {
        'model': model,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'coefficients': coefficients
    }
    
    return results
