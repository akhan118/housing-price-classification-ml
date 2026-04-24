"""
Classification Pipeline for Housing Price Category Prediction
-----------------------------------------------------------
This module implements a simple classification pipeline for housing price categories.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder

def train_classification_model(X, y, random_state=42):
    """
    Train a logistic regression model for price category classification.
    
    Parameters:
    -----------
    X : DataFrame
        Features for classification
    y : Series
        Target variable (price categories: 'Low', 'Medium', 'High')
    random_state : int
        Random state for reproducibility
    
    Returns:
    --------
    dict
        Dictionary with model, metrics and results
    """
    print("\n" + "="*80)
    print("CLASSIFICATION MODEL: LOGISTIC REGRESSION")
    print("="*80)
    
    # Label encoding for target classes
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    target_classes = {c: i for i, c in enumerate(encoder.classes_)}
    print(f"Encoded target classes: {target_classes}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=random_state, stratify=y
    )
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Train logistic regression model
    model = LogisticRegression(max_iter=1000, multi_class='multinomial', random_state=random_state)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_.mean(axis=0)
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    print("\nTop 10 most important features for Logistic Regression:")
    print(feature_importance.head(10))
    
    # Generate classification report
    report = classification_report(y_test, y_pred, target_names=encoder.classes_, output_dict=False)
    print(f"\nLogistic Regression Classification Report:\n{report}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=encoder.classes_, 
                yticklabels=encoder.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Logistic Regression Confusion Matrix')
    plt.tight_layout()
    plt.savefig('classification_confusion_matrix.png')
    plt.close()
    
    # ROC-AUC for multi-class (one-vs-rest)
    y_prob = model.predict_proba(X_test)
    
    # Calculate ROC AUC Score (macro average)
    roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    return {
        'model': model,
        'encoder': encoder, 
        'accuracy': accuracy,
        'feature_importance': feature_importance,
        'classification_report': report,
        'confusion_matrix': cm
    }
