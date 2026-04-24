"""
Logistic Regression Model for Housing Price Classification
--------------------------------------------------------
This module implements a Logistic Regression classifier for housing price category classification
using the features selected by the feature selection module.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize


def train_evaluate_logistic_regression(X, y, random_state=42):
    """
    Train and evaluate a Logistic Regression model for housing price classification.
    
    Parameters:
    -----------
    X : pandas DataFrame
        Feature matrix with selected features
    y : pandas Series
        Target variable (price categories as strings: 'Low', 'Medium', 'High')
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    dict
        Dictionary containing model, metrics, and evaluation results
    """
    print("\n" + "="*80)
    print("LOGISTIC REGRESSION MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    # Label encode the target variable
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)  # Converts 'Low', 'Medium', 'High' to 0, 1, 2
    print(f"Encoded target classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=random_state
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Train logistic regression
    log_reg = LogisticRegression(max_iter=1000, random_state=random_state)
    log_reg.fit(X_train, y_train)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': np.mean(np.abs(log_reg.coef_), axis=0)
    }).sort_values(by='Coefficient', ascending=False)
    
    print("\nTop 10 most important features for Logistic Regression:")
    print(feature_importance.head(10))
    
    # Predict and evaluate
    y_pred = log_reg.predict(X_test)
    y_pred_prob = log_reg.predict_proba(X_test)
    
    # Print classification report
    print("\nLogistic Regression Classification Report:")
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Logistic Regression Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('logistic_regression_confusion_matrix.png')
    plt.close()
    
    # ROC AUC requires binarized y labels for multi-class
    y_test_binarized = label_binarize(y_test, classes=np.unique(y_encoded))
    roc_auc = roc_auc_score(y_test_binarized, y_pred_prob, multi_class='ovr')
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    # Plot ROC curves for each class
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green']
    target_names = le.classes_
    
    for i, color, cls in zip(range(len(target_names)), colors, target_names):
        # Compute ROC curve and ROC area for each class
        fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_pred_prob[:, i])
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'ROC curve for {cls} (area = {roc_auc_score(y_test_binarized[:, i], y_pred_prob[:, i]):.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Multi-class Logistic Regression')
    plt.legend(loc="lower right")
    plt.savefig('logistic_regression_roc_curves.png')
    plt.close()
    
    # Store results in a dictionary
    results = {
        'model': log_reg,
        'encoder': le,
        'accuracy': report['accuracy'],
        'report': report,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'feature_importance': feature_importance
    }
    
    return results
