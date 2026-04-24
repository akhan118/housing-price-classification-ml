"""
Deep Learning Classifier for Housing Price Category Classification
-----------------------------------------------------------------
This module implements a Deep Learning Neural Network classifier for housing price category classification.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


def train_evaluate_deep_learning(X, y, random_state=42):
    """
    Train and evaluate a Deep Learning model for housing price classification.
    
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
    print("DEEP LEARNING CLASSIFIER MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    # Set random seeds for reproducibility
    np.random.seed(random_state)
    tf.random.set_seed(random_state)
    
    # Label encode the target variable
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)  # Convert price categories to integers
    print(f"Encoded target classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # One-hot encode for neural network
    y_onehot = to_categorical(y_encoded)
    
    # Train/test split
    X_train, X_test, y_train_onehot, y_test_onehot = train_test_split(
        X, y_onehot, test_size=0.2, stratify=y_encoded, random_state=random_state
    )
    
    # Convert to float32 to ensure TensorFlow compatibility
    X_train = X_train.astype('float32')
    X_test = X_test.astype('float32')
    y_train_onehot = y_train_onehot.astype('float32')
    y_test_onehot = y_test_onehot.astype('float32')
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Build the neural network model
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(len(le.classes_), activation='softmax'))
    
    # Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Add early stopping to prevent overfitting
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Train the model
    history = model.fit(
        X_train, y_train_onehot,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Evaluate on test data
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_test = np.argmax(y_test_onehot, axis=1)
    
    # Print classification report
    print("\nDeep Learning Classification Report:")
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
    plt.title('Deep Learning Classifier Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('deep_learning_confusion_matrix.png')
    plt.close()
    
    # Calculate ROC AUC
    y_test_binarized = label_binarize(y_test, classes=np.unique(np.argmax(y_onehot, axis=1)))
    roc_auc = roc_auc_score(y_test_binarized, y_pred_probs, multi_class='ovr')
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    # Store results in a dictionary
    results = {
        'model': model,
        'encoder': le,
        'accuracy': report['accuracy'],
        'report': report,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'history': history.history
    }
    
    return results
