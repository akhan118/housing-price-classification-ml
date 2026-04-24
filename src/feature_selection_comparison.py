"""
Feature Selection Comparison Module
----------------------------------
This module provides functions to compare different feature selection methods
for the housing price classification task.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def evaluate_feature_selection_methods(df_encoded, df, selected_features_dict, random_state=42):
    """
    Evaluate and compare multiple feature selection methods.
    
    Parameters:
    -----------
    df_encoded : pandas DataFrame
        DataFrame with encoded features
    df : pandas DataFrame
        Original DataFrame with target variable
    selected_features_dict : dict
        Dictionary with keys as method names and values as lists of selected features
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    dict
        Results dictionary with metrics for each method
    str
        Name of the best method based on accuracy
    list
        Selected features from the best method
    """
    # Dictionary to store results
    results = {}
    
    # Create a consistent train/test split
    y = df['PriceCategory']
    # Use a dummy X just to create the split indices
    X_dummy = pd.DataFrame(index=range(len(y)))
    X_train_idx, X_test_idx, y_train, y_test = train_test_split(
        X_dummy, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    # Evaluate each feature selection method
    for method_name, features in selected_features_dict.items():
        print(f"\nEvaluating {method_name} features...")
        
        # Create feature matrix using selected features
        X = df_encoded[features]
        X_train = X.loc[X_train_idx.index]
        X_test = X.loc[X_test_idx.index]
        
        # Evaluate the model
        evaluate_model(X_train, X_test, y_train, y_test, method_name, results)
    
    # Compare results
    print("\n" + "="*80)
    print("FEATURE SELECTION METHOD COMPARISON SUMMARY")
    print("="*80)

    for method, result in results.items():
        print(f"{method} accuracy: {result['accuracy']:.4f}")
        print(f"F1 scores by class:")
        for cls in ['High', 'Low', 'Medium']:
            if cls in result['report']:
                print(f"  - {cls}: {result['report'][cls]['f1-score']:.4f}")
        print()

    # Determine best method
    best_method = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    print(f"Best feature selection method: {best_method} with accuracy {results[best_method]['accuracy']:.4f}")
    
    # Return results, best method name, and best features
    return results, best_method, selected_features_dict[best_method]


def evaluate_model(X_train, X_test, y_train, y_test, method_name, results):
    """
    Train and evaluate a model with the given features.
    
    Parameters:
    -----------
    X_train : pandas DataFrame
        Training features
    X_test : pandas DataFrame
        Testing features
    y_train : pandas Series
        Training target
    y_test : pandas Series
        Testing target
    method_name : str
        Name of the feature selection method
    results : dict
        Dictionary to store results
    """
    # Train Random Forest classifier
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Store results
    results[method_name] = {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'model': rf
    }
    
    # Print results
    print(f"\n{'-'*20} {method_name} FEATURE SELECTION RESULTS {'-'*20}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['High', 'Low', 'Medium'],
                yticklabels=['High', 'Low', 'Medium'])
    plt.title(f'Confusion Matrix - {method_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'confusion_matrix_{method_name}.png')
    plt.close()
